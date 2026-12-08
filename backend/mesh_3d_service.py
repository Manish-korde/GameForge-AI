"""
GameForge AI — Part-Based 3D Prop & Walk-Cycle Mesh Service

- Geometry is parametric templates built from 32-segment lathes, beveled boxes,
  diamond-section blades, and curved surfaces in Y-up glTF/Three.js space.
  All parts touch or slightly overlap along their connecting axes.
- Surface textures come from our Texture cDCGAN (256px Lanczos upscaled) plus
  non-GAN color edits baked into the exported albedo PNG.
- Normals are derived from a low-pass Gaussian-filtered height map (default
  bump scale 0.30). Metallic/Roughness uses glTF 2.0 packing (G=roughness, B=metallic).
"""

import base64
from collections import OrderedDict
import io
import os
import re
import tempfile
import uuid
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, sobel
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

import texture_cgan_service

_LOCAL_3D_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "generated_3d"))
try:
    os.makedirs(_LOCAL_3D_DIR, exist_ok=True)
    # Test writability (read-only container filesystems like hostless.cloud)
    _probe = os.path.join(_LOCAL_3D_DIR, ".write_test")
    with open(_probe, "w", encoding="utf-8") as _f:
        _f.write("ok")
    os.remove(_probe)
    OUTPUT_3D_DIR = _LOCAL_3D_DIR
except OSError:
    OUTPUT_3D_DIR = os.path.join(tempfile.gettempdir(), "gameforge_generated_3d")
    os.makedirs(OUTPUT_3D_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Parametric Geometry Primitives (Y-up, 32-segment Lathe, Beveled Box, Diamond Blade)
# ---------------------------------------------------------------------------

def _lathe_profile(ry_points: List[Tuple[float, float]], sections: int = 32) -> trimesh.Trimesh:
    """Revolves a (radius, y) profile around the Y axis with `sections` segments."""
    pts = [(max(float(r), 0.0), float(y)) for r, y in ry_points]
    thetas = np.linspace(0.0, 2.0 * np.pi, sections, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    verts = []
    rings = []
    for r, y in pts:
        if r <= 1e-6:
            idx = len(verts)
            verts.append([0.0, y, 0.0])
            rings.append([idx] * sections)
        else:
            ring = []
            for s in range(sections):
                ring.append(len(verts))
                verts.append([r * float(cos_t[s]), y, r * float(sin_t[s])])
            rings.append(ring)

    faces = []
    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        is_pt0 = len(set(r0)) == 1
        is_pt1 = len(set(r1)) == 1
        if is_pt0 and is_pt1:
            continue
        for s in range(sections):
            sn = (s + 1) % sections
            if is_pt0:
                faces.append([r0[0], r1[sn], r1[s]])
            elif is_pt1:
                faces.append([r0[s], r0[sn], r1[0]])
            else:
                faces.append([r0[s], r0[sn], r1[sn]])
                faces.append([r0[s], r1[sn], r1[s]])

    mesh = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float32), faces=np.array(faces, dtype=np.int64), process=True)
    mesh.fix_normals()
    return mesh


def _beveled_box(extents: List[float], bevel: float = 0.015) -> trimesh.Trimesh:
    """Creates a clean watertight chamfered/beveled box via convex hull of inset corner points."""
    hx, hy, hz = [float(e) * 0.5 for e in extents]
    b = min(float(bevel), min(hx, hy, hz) * 0.35)
    pts = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                pts.append([sx * (hx - b), sy * hy, sz * (hz - b)])
                pts.append([sx * hx, sy * (hy - b), sz * (hz - b)])
                pts.append([sx * (hx - b), sy * (hy - b), sz * hz])
    mesh = trimesh.Trimesh(vertices=np.array(pts, dtype=np.float32), process=False).convex_hull
    mesh.fix_normals()
    return mesh


def _diamond_blade(
    y_start: float,
    y_end: float,
    base_w: float,
    tip_w: float,
    thick: float,
    fuller_end_frac: float = 0.65,
) -> trimesh.Trimesh:
    """
    Tapered diamond cross-section blade along +Y with a subtle central fuller ridge.
    Cross-section at each Y slice: 6 vertices (left edge, front-left fuller, front-right fuller,
    right edge, back-right fuller, back-left fuller) converging to a sharp tip point.
    """
    n_slices = 10
    ys = np.linspace(y_start, y_end, n_slices)
    verts = []
    rings = []
    for idx, y in enumerate(ys):
        t = idx / (n_slices - 1)
        if idx == n_slices - 1:
            tip_idx = len(verts)
            verts.append([0.0, float(y), 0.0])
            rings.append([tip_idx] * 6)
            continue
        w = base_w * (1.0 - t) + tip_w * t
        th = thick * (1.0 - 0.72 * t)
        # Subtle fuller indentation in the middle of the blade
        fuller_in = 0.78 if t < fuller_end_frac else 1.0
        fw = w * 0.22
        fz = (th * 0.5) * fuller_in
        ring_pts = [
            [-w * 0.5, float(y), 0.0],
            [-fw, float(y), fz],
            [fw, float(y), fz],
            [w * 0.5, float(y), 0.0],
            [fw, float(y), -fz],
            [-fw, float(y), -fz],
        ]
        ring = []
        for p in ring_pts:
            ring.append(len(verts))
            verts.append(p)
        rings.append(ring)

    # Bottom cap
    bot_c = len(verts)
    verts.append([0.0, float(y_start), 0.0])
    faces = []
    for s in range(6):
        sn = (s + 1) % 6
        faces.append([bot_c, rings[0][sn], rings[0][s]])

    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        is_tip = len(set(r1)) == 1
        for s in range(6):
            sn = (s + 1) % 6
            if is_tip:
                faces.append([r0[s], r0[sn], r1[0]])
            else:
                faces.append([r0[s], r0[sn], r1[sn]])
                faces.append([r0[s], r1[sn], r1[s]])

    mesh = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float32), faces=np.array(faces, dtype=np.int64), process=True)
    mesh.fix_normals()
    return mesh


def _curved_crossguard(width: float = 0.42, height: float = 0.055, depth: float = 0.085, curve_y: float = 0.04) -> trimesh.Trimesh:
    """Curved beveled crossguard along X centered at origin."""
    seg_x = 12
    xs = np.linspace(-width * 0.5, width * 0.5, seg_x)
    parts = []
    for i in range(seg_x - 1):
        x0, x1 = xs[i], xs[i + 1]
        xm = 0.5 * (x0 + x1)
        u0 = (x0 / (width * 0.5)) ** 2
        u1 = (x1 / (width * 0.5)) ** 2
        um = 0.5 * (u0 + u1)
        seg = _beveled_box([(x1 - x0) * 1.15, height * (1.0 - 0.15 * um), depth * (1.0 - 0.25 * um)], bevel=0.009)
        seg.apply_translation([xm, curve_y * um, 0.0])
        parts.append(seg)
    return trimesh.util.concatenate(parts)


def _extrude_2d_profile(pts_2d: List[Tuple[float, float]], depth: float) -> trimesh.Trimesh:
    """Extrudes a 2D (x, y) polygon along Z by `depth`."""
    pts = np.asarray(pts_2d, dtype=np.float32)
    n = len(pts)
    cx, cy = pts.mean(axis=0)
    hz = depth / 2.0
    verts = []
    for x, y in pts:
        verts.append([x, y, hz])
    for x, y in pts:
        verts.append([x, y, -hz])
    c_front = len(verts)
    verts.append([cx, cy, hz])
    c_back = len(verts)
    verts.append([cx, cy, -hz])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([c_front, i, j])
        faces.append([c_back, n + j, n + i])
        faces.append([i, n + i, n + j])
        faces.append([i, n + j, j])
    mesh = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float32), faces=np.array(faces, dtype=np.int64), process=True)
    mesh.fix_normals()
    return mesh


# ---------------------------------------------------------------------------
# Connected Y-Up Prop Builders
# ---------------------------------------------------------------------------

def _part_sword_blade() -> trimesh.Trimesh:
    blade = _diamond_blade(y_start=-0.02, y_end=1.18, base_w=0.145, tip_w=0.014, thick=0.042)
    ricasso = _beveled_box([0.115, 0.14, 0.048], bevel=0.008)
    ricasso.apply_translation([0.0, 0.05, 0.0])
    return trimesh.util.concatenate([blade, ricasso])


def _part_sword_guard() -> trimesh.Trimesh:
    guard = _curved_crossguard(width=0.50, height=0.052, depth=0.088, curve_y=0.058)
    cap_l = _beveled_box([0.045, 0.072, 0.095], bevel=0.010)
    cap_l.apply_translation([-0.25, 0.055, 0.0])
    cap_r = cap_l.copy()
    cap_r.apply_translation([0.50, 0.0, 0.0])
    return trimesh.util.concatenate([guard, cap_l, cap_r])


def _part_sword_grip() -> trimesh.Trimesh:
    return _lathe_profile([
        (0.0, -0.015), (0.038, -0.015), (0.033, -0.07), (0.027, -0.17), (0.031, -0.27), (0.037, -0.34), (0.0, -0.34)
    ], sections=32)


def _part_sword_pommel() -> trimesh.Trimesh:
    return _lathe_profile([
        (0.0, -0.325), (0.045, -0.34), (0.076, -0.395), (0.070, -0.43), (0.035, -0.46), (0.0, -0.475)
    ], sections=32)


def _part_dagger_blade() -> trimesh.Trimesh:
    """Broad straight diamond-ridge fantasy dagger blade with crisp central bevel spine."""
    n_slices = 10
    ys = np.linspace(-0.02, 0.56, n_slices)
    base_w, thick = 0.172, 0.048
    verts, rings = [], []
    for idx, y in enumerate(ys):
        t = idx / (n_slices - 1)
        if idx == n_slices - 1:
            tip_idx = len(verts)
            verts.append([0.0, float(y), 0.0])
            rings.append([tip_idx] * 4)
            continue
        # Slightly broad ogive taper near shoulder -> razor sharp point
        taper = (1.0 - t) ** 0.85
        hw = 0.5 * base_w * taper
        hz = 0.5 * thick * (1.0 - 0.78 * t)
        pts = [
            [-hw, float(y), 0.0],
            [0.0, float(y), hz],
            [hw, float(y), 0.0],
            [0.0, float(y), -hz],
        ]
        ring = []
        for p in pts:
            ring.append(len(verts))
            verts.append(p)
        rings.append(ring)

    bot_c = len(verts)
    verts.append([0.0, -0.02, 0.0])
    faces = []
    for s in range(4):
        sn = (s + 1) % 4
        faces.append([bot_c, rings[0][sn], rings[0][s]])

    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        is_tip = len(set(r1)) == 1
        for s in range(4):
            sn = (s + 1) % 4
            if is_tip:
                faces.append([r0[s], r0[sn], r1[0]])
            else:
                faces.append([r0[s], r0[sn], r1[sn]])
                faces.append([r0[s], r1[sn], r1[s]])

    mesh = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64), process=True)
    mesh.fix_normals()
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def _part_dagger_guard() -> trimesh.Trimesh:
    """Fantasy dragon-dagger U-cupping crossguard wrapping around the broad blade shoulder."""
    bar = _beveled_box([0.21, 0.052, 0.072], bevel=0.010)
    bar.apply_translation([0.0, -0.005, 0.0])
    wing_l = _beveled_box([0.052, 0.095, 0.068], bevel=0.010)
    wing_l.apply_transform(trimesh.transformations.rotation_matrix(np.radians(24.0), [0, 0, 1]))
    wing_l.apply_translation([-0.105, 0.024, 0.0])
    wing_r = _beveled_box([0.052, 0.095, 0.068], bevel=0.010)
    wing_r.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-24.0), [0, 0, 1]))
    wing_r.apply_translation([0.105, 0.024, 0.0])
    return trimesh.util.concatenate([bar, wing_l, wing_r])


def _part_dagger_grip() -> trimesh.Trimesh:
    """Chunky ringed/ribbed fantasy dagger handle."""
    profile = [(0.0, -0.015), (0.042, -0.015)]
    y_ribs = np.linspace(-0.032, -0.218, 5)
    for yr in y_ribs:
        profile.extend([
            (0.034, float(yr + 0.012)),
            (0.043, float(yr)),
            (0.034, float(yr - 0.012)),
        ])
    profile.extend([(0.038, -0.235), (0.0, -0.235)])
    m = _lathe_profile(profile, sections=32)
    if m.volume < 0:
        m.invert()
    return m


def _part_dagger_pommel() -> trimesh.Trimesh:
    """Thick circular coin/medallion disc pommel facing +Z/-Z like reference fantasy dagger."""
    neck = _lathe_profile([
        (0.0, -0.220), (0.038, -0.220), (0.044, -0.245), (0.0, -0.245)
    ], sections=28)
    if neck.volume < 0:
        neck.invert()

    # Outer beveled rim ring rotated to face +Z
    n_ang = 36
    r_in, r_out, hz = 0.046, 0.072, 0.034
    verts = []
    for ia in range(n_ang):
        ang = 2.0 * np.pi * ia / n_ang
        c, s = float(np.cos(ang)), float(np.sin(ang))
        verts.extend([
            [r_in * c, -0.292 + r_in * s, hz],
            [r_out * c, -0.292 + r_out * s, hz * 0.72],
            [r_out * c, -0.292 + r_out * s, -hz * 0.72],
            [r_in * c, -0.292 + r_in * s, -hz],
        ])
    faces = []
    for ia in range(n_ang):
        ian = (ia + 1) % n_ang
        a, b = ia * 4, ian * 4
        for j in range(4):
            jn = (j + 1) % 4
            faces.append([a + j, b + j, b + jn])
            faces.append([a + j, b + jn, a + jn])
    ring = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64), process=True)
    ring.fix_normals()
    if ring.volume < 0:
        ring.invert()

    medallion = _lathe_profile([
        (0.0, -0.022), (0.050, -0.022), (0.050, 0.022), (0.0, 0.022)
    ], sections=32)
    medallion.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [1, 0, 0]))
    if medallion.volume < 0:
        medallion.invert()
    medallion.apply_translation([0.0, -0.292, 0.0])

    return trimesh.util.concatenate([neck, ring, medallion])


def _part_axe_head() -> trimesh.Trimesh:
    """Real battle-axe head with curved crescent cutting edge, sharp wedge bevel, and rear poll."""
    n_u, n_v = 8, 13
    u_vals = np.linspace(0.0, 1.0, n_u)
    v_vals = np.linspace(-1.0, 1.0, n_v)
    verts = []

    for side in (1.0, -1.0):
        for u in u_vals:
            half_h = 0.085 + 0.215 * (u ** 1.45)
            y_drop = -0.022 * (u ** 1.4)
            # Thick cheek at socket, hollowed mid-cheek, razor sharp cutting edge at u=1
            if u < 0.70:
                hz = 0.036 - 0.015 * (u / 0.70)
            else:
                hz = 0.021 * (1.0 - (u - 0.70) / 0.30) + 0.002 * ((u - 0.70) / 0.30)
            for v in v_vals:
                x_back = -0.040
                x_edge = 0.425 - 0.115 * (v * v)  # convex curved axe blade edge
                xx = x_back * (1.0 - u) + x_edge * u
                yy = 0.32 + v * half_h + y_drop
                verts.append([float(xx), float(yy), float(side * hz)])

    stride = n_u * n_v
    faces = []
    for iu in range(n_u - 1):
        for iv in range(n_v - 1):
            a = iu * n_v + iv
            b = (iu + 1) * n_v + iv
            c = (iu + 1) * n_v + (iv + 1)
            d = iu * n_v + (iv + 1)
            faces.append([a, b, c]); faces.append([a, c, d])
            ba, bb, bc, bd = a + stride, b + stride, c + stride, d + stride
            faces.append([ba, bc, bb]); faces.append([ba, bd, bc])

    # Perimeter stitching
    perim = (
        [0 * n_v + iv for iv in range(n_v)]
        + [iu * n_v + (n_v - 1) for iu in range(1, n_u)]
        + [(n_u - 1) * n_v + iv for iv in range(n_v - 2, -1, -1)]
        + [iu * n_v + 0 for iu in range(n_u - 2, 0, -1)]
    )
    for i in range(len(perim)):
        p0 = perim[i]
        p1 = perim[(i + 1) % len(perim)]
        faces.append([p0, p0 + stride, p1 + stride])
        faces.append([p0, p1 + stride, p1])

    blade = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64), process=True)
    blade.fix_normals()
    if blade.volume < 0:
        blade.invert()

    # Forged socket collar / rear poll gripping the haft
    poll = _beveled_box([0.115, 0.175, 0.092], bevel=0.012)
    poll.apply_translation([-0.015, 0.32, 0.0])
    return trimesh.util.concatenate([blade, poll])


def _part_axe_handle() -> trimesh.Trimesh:
    return _lathe_profile([
        (0.0, -0.60), (0.034, -0.60), (0.032, -0.20), (0.035, 0.25), (0.038, 0.50), (0.0, 0.52)
    ], sections=32)


def _part_axe_binding() -> trimesh.Trimesh:
    m = _lathe_profile([
        (0.0, 0.20), (0.046, 0.21), (0.050, 0.32), (0.046, 0.43), (0.0, 0.44)
    ], sections=32)
    if m.volume < 0:
        m.invert()
    return m


def _circular_shield_disc(radius: float = 0.50, thick: float = 0.044, curve_z: float = 0.11, n_rad: int = 8, n_ang: int = 40) -> trimesh.Trimesh:
    """Watertight spherically domed circular shield board facing +Z."""
    verts = [
        [0.0, 0.0, curve_z + thick * 0.5],
        [0.0, 0.0, curve_z - thick * 0.5],
    ]
    ring_start = []
    for ir in range(1, n_rad + 1):
        frac = ir / n_rad
        r = radius * frac
        z_curve = curve_z * (1.0 - frac * frac)
        front_idx = len(verts)
        for ia in range(n_ang):
            ang = 2.0 * np.pi * ia / n_ang
            verts.append([r * float(np.cos(ang)), r * float(np.sin(ang)), z_curve + thick * 0.5])
        back_idx = len(verts)
        for ia in range(n_ang):
            ang = 2.0 * np.pi * ia / n_ang
            verts.append([r * float(np.cos(ang)), r * float(np.sin(ang)), z_curve - thick * 0.5])
        ring_start.append((front_idx, back_idx))

    faces = []
    f0, b0 = ring_start[0]
    for ia in range(n_ang):
        ian = (ia + 1) % n_ang
        faces.append([0, f0 + ia, f0 + ian])
        faces.append([1, b0 + ian, b0 + ia])

    for k in range(len(ring_start) - 1):
        fi, bi = ring_start[k]
        fo, bo = ring_start[k + 1]
        for ia in range(n_ang):
            ian = (ia + 1) % n_ang
            faces.append([fi + ia, fo + ia, fo + ian])
            faces.append([fi + ia, fo + ian, fi + ian])
            faces.append([bi + ia, bo + ian, bo + ia])
            faces.append([bi + ia, bi + ian, bo + ian])

    fl, bl = ring_start[-1]
    for ia in range(n_ang):
        ian = (ia + 1) % n_ang
        faces.append([fl + ia, bl + ia, bl + ian])
        faces.append([fl + ia, bl + ian, fl + ian])

    mesh = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def _part_shield_board() -> trimesh.Trimesh:
    return _circular_shield_disc(radius=0.50, thick=0.044, curve_z=0.11, n_rad=8, n_ang=40)


def _part_shield_rim() -> trimesh.Trimesh:
    """Elden Ring style circular beveled iron rim band with 12 radial rivets."""
    r_in, r_out = 0.455, 0.530
    z_f, z_b = 0.050, -0.036
    n_ang = 48
    verts = []
    for ia in range(n_ang):
        ang = 2.0 * np.pi * ia / n_ang
        c, s = float(np.cos(ang)), float(np.sin(ang))
        verts.extend([
            [r_in * c, r_in * s, z_f],
            [r_out * c, r_out * s, z_f * 0.72],
            [r_out * c, r_out * s, z_b * 0.72],
            [r_in * c, r_in * s, z_b],
        ])

    faces = []
    for ia in range(n_ang):
        ian = (ia + 1) % n_ang
        a, b = ia * 4, ian * 4
        for j in range(4):
            jn = (j + 1) % 4
            faces.append([a + j, b + j, b + jn])
            faces.append([a + j, b + jn, a + jn])

    ring_mesh = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(ring_mesh)

    parts = [ring_mesh]
    r_rivet = 0.492
    for i in range(12):
        ang = 2.0 * np.pi * i / 12
        riv = trimesh.creation.icosphere(subdivisions=1, radius=0.017)
        riv.apply_translation([r_rivet * float(np.cos(ang)), r_rivet * float(np.sin(ang)), 0.048])
        parts.append(riv)
    return trimesh.util.concatenate(parts)


def _part_shield_boss() -> trimesh.Trimesh:
    """Elden Ring style domed central shield umbo (closed outward-normal manifold) + 4 radial iron straps."""
    umbo = _lathe_profile([
        (0.0, 0.0), (0.175, 0.0), (0.175, 0.024), (0.138, 0.036), (0.125, 0.075),
        (0.088, 0.118), (0.045, 0.145), (0.018, 0.178), (0.0, 0.205),
    ], sections=36)
    umbo.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [1, 0, 0]))
    if umbo.volume < 0:
        umbo.invert()
    umbo.apply_translation([0.0, 0.0, 0.110])

    parts = [umbo]
    for ang_deg in (0.0, 90.0, 180.0, 270.0):
        strap = _beveled_box([0.34, 0.044, 0.028], bevel=0.006)
        strap.apply_transform(trimesh.transformations.rotation_matrix(np.radians(14.5), [0, 1, 0]))
        strap.apply_translation([0.305, 0.0, 0.090])
        strap.apply_transform(trimesh.transformations.rotation_matrix(np.radians(ang_deg), [0, 0, 1]))
        parts.append(strap)
    return trimesh.util.concatenate(parts)


def _part_pistol_slide() -> trimesh.Trimesh:
    """Merged upper pistol assembly: chamfered slide, sights, and protruding barrel."""
    slide = _beveled_box([0.068, 0.088, 0.48], bevel=0.012)
    slide.apply_translation([0.0, 0.165, 0.03])

    top_ridge = _beveled_box([0.046, 0.022, 0.45], bevel=0.006)
    top_ridge.apply_translation([0.0, 0.208, 0.03])

    barrel = _lathe_profile([(0.020, 0.0), (0.020, 0.12), (0.022, 0.135), (0.0, 0.135)], sections=24)
    barrel.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [1, 0, 0]))
    barrel.apply_translation([0.0, 0.165, 0.23])

    front_sight = _beveled_box([0.012, 0.024, 0.024], bevel=0.003)
    front_sight.apply_translation([0.0, 0.225, 0.235])

    rear_l = _beveled_box([0.014, 0.022, 0.022], bevel=0.003)
    rear_l.apply_translation([-0.016, 0.224, -0.175])
    rear_r = _beveled_box([0.014, 0.022, 0.022], bevel=0.003)
    rear_r.apply_translation([0.016, 0.224, -0.175])

    return trimesh.util.concatenate([slide, top_ridge, barrel, front_sight, rear_l, rear_r])


def _part_pistol_frame() -> trimesh.Trimesh:
    """Merged lower pistol frame: dust cover rail, beavertail, angled grip, mag base, and trigger guard."""
    lower = _beveled_box([0.064, 0.056, 0.45], bevel=0.010)
    lower.apply_translation([0.0, 0.105, 0.03])

    beavertail = _beveled_box([0.050, 0.030, 0.08], bevel=0.008)
    beavertail.apply_translation([0.0, 0.115, -0.21])

    grip = _beveled_box([0.064, 0.27, 0.115], bevel=0.012)
    grip.apply_transform(trimesh.transformations.rotation_matrix(0.26, [1, 0, 0]))
    grip.apply_translation([0.0, -0.02, -0.145])

    mag_plate = _beveled_box([0.070, 0.026, 0.125], bevel=0.006)
    mag_plate.apply_transform(trimesh.transformations.rotation_matrix(0.26, [1, 0, 0]))
    mag_plate.apply_translation([0.0, -0.155, -0.180])

    guard_bot = _beveled_box([0.026, 0.018, 0.14], bevel=0.004)
    guard_bot.apply_translation([0.0, 0.015, -0.02])
    guard_front = _beveled_box([0.026, 0.075, 0.020], bevel=0.004)
    guard_front.apply_translation([0.0, 0.052, 0.045])
    trigger = _beveled_box([0.014, 0.045, 0.016], bevel=0.003)
    trigger.apply_transform(trimesh.transformations.rotation_matrix(-0.25, [1, 0, 0]))
    trigger.apply_translation([0.0, 0.060, -0.025])

    return trimesh.util.concatenate([lower, beavertail, grip, mag_plate, guard_bot, guard_front, trigger])


def _part_rifle_body() -> trimesh.Trimesh:
    """Merged AK-47 metal body: stamped receiver, dust cover, sights, gas tube, barrel, muzzle brake, trigger, & banana mag."""
    receiver = _beveled_box([0.088, 0.115, 0.50], bevel=0.012)
    receiver.apply_translation([0.0, 0.115, -0.02])

    dust_cover = _beveled_box([0.078, 0.050, 0.46], bevel=0.014)
    dust_cover.apply_translation([0.0, 0.182, -0.03])

    rear_sight = _beveled_box([0.044, 0.035, 0.08], bevel=0.005)
    rear_sight.apply_translation([0.0, 0.215, 0.16])

    bolt_handle = _beveled_box([0.045, 0.020, 0.026], bevel=0.005)
    bolt_handle.apply_translation([0.058, 0.155, 0.08])

    barrel = _lathe_profile([(0.022, 0.0), (0.020, 0.56), (0.017, 0.64), (0.0, 0.64)], sections=24)
    barrel.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [1, 0, 0]))
    barrel.apply_translation([0.0, 0.135, 0.22])

    muzzle = _lathe_profile([(0.024, 0.0), (0.026, 0.06), (0.018, 0.07), (0.0, 0.07)], sections=24)
    muzzle.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [1, 0, 0]))
    muzzle.apply_translation([0.0, 0.135, 0.84])

    gas_tube = _lathe_profile([(0.019, 0.0), (0.019, 0.38), (0.0, 0.38)], sections=20)
    gas_tube.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [1, 0, 0]))
    gas_tube.apply_translation([0.0, 0.190, 0.22])

    gas_block = _beveled_box([0.044, 0.085, 0.055], bevel=0.006)
    gas_block.apply_translation([0.0, 0.162, 0.585])

    front_tower = _beveled_box([0.034, 0.095, 0.042], bevel=0.004)
    front_tower.apply_translation([0.0, 0.175, 0.78])
    hood_l = _beveled_box([0.008, 0.042, 0.028], bevel=0.002)
    hood_l.apply_translation([-0.014, 0.225, 0.78])
    hood_r = _beveled_box([0.008, 0.042, 0.028], bevel=0.002)
    hood_r.apply_translation([0.014, 0.225, 0.78])

    clean_rod = _lathe_profile([(0.007, 0.0), (0.007, 0.56), (0.0, 0.56)], sections=12)
    clean_rod.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [1, 0, 0]))
    clean_rod.apply_translation([0.0, 0.105, 0.22])

    guard_bot = _beveled_box([0.026, 0.014, 0.12], bevel=0.003)
    guard_bot.apply_translation([0.0, 0.018, -0.07])
    guard_front = _beveled_box([0.026, 0.055, 0.016], bevel=0.003)
    guard_front.apply_translation([0.0, 0.045, -0.015])
    trigger = _beveled_box([0.012, 0.040, 0.014], bevel=0.002)
    trigger.apply_transform(trimesh.transformations.rotation_matrix(-0.25, [1, 0, 0]))
    trigger.apply_translation([0.0, 0.048, -0.07])

    parts = [
        receiver, dust_cover, rear_sight, bolt_handle,
        barrel, muzzle, gas_tube, gas_block,
        front_tower, hood_l, hood_r, clean_rod,
        guard_bot, guard_front, trigger,
    ]
    # Iconic curved AK-47 banana magazine
    for dy, dz, ang in [(0.02, 0.08, -0.18), (-0.06, 0.105, -0.32), (-0.14, 0.140, -0.46), (-0.215, 0.185, -0.58)]:
        seg = _beveled_box([0.056, 0.105, 0.105], bevel=0.009)
        seg.apply_transform(trimesh.transformations.rotation_matrix(ang, [1, 0, 0]))
        seg.apply_translation([0.0, dy, dz])
        parts.append(seg)

    return trimesh.util.concatenate(parts)


def _part_rifle_furniture() -> trimesh.Trimesh:
    """Merged AK-47 wooden furniture: sloped buttstock, upper/lower handguards, and pistol grip."""
    stock_neck = _beveled_box([0.072, 0.105, 0.16], bevel=0.012)
    stock_neck.apply_transform(trimesh.transformations.rotation_matrix(-0.10, [1, 0, 0]))
    stock_neck.apply_translation([0.0, 0.105, -0.30])

    stock_mid = _beveled_box([0.068, 0.135, 0.20], bevel=0.012)
    stock_mid.apply_transform(trimesh.transformations.rotation_matrix(-0.12, [1, 0, 0]))
    stock_mid.apply_translation([0.0, 0.078, -0.46])

    stock_butt = _beveled_box([0.064, 0.165, 0.16], bevel=0.012)
    stock_butt.apply_transform(trimesh.transformations.rotation_matrix(-0.08, [1, 0, 0]))
    stock_butt.apply_translation([0.0, 0.052, -0.61])

    hg_low = _beveled_box([0.084, 0.068, 0.28], bevel=0.015)
    hg_low.apply_translation([0.0, 0.125, 0.36])

    hg_up = _beveled_box([0.068, 0.044, 0.26], bevel=0.012)
    hg_up.apply_translation([0.0, 0.188, 0.36])

    grip = _beveled_box([0.064, 0.22, 0.085], bevel=0.012)
    grip.apply_transform(trimesh.transformations.rotation_matrix(0.32, [1, 0, 0]))
    grip.apply_translation([0.0, -0.035, -0.19])

    return trimesh.util.concatenate([stock_neck, stock_mid, stock_butt, hg_low, hg_up, grip])


def _part_chest_body() -> trimesh.Trimesh:
    """Realistic framed treasure chest lower body with stepped plinth skirt & top lip."""
    core = _beveled_box([0.98, 0.44, 0.58], bevel=0.018)
    core.apply_translation([0.0, -0.14, 0.0])

    skirt = _beveled_box([1.05, 0.08, 0.64], bevel=0.014)
    skirt.apply_translation([0.0, -0.34, 0.0])

    lip = _beveled_box([1.05, 0.065, 0.64], bevel=0.012)
    lip.apply_translation([0.0, 0.075, 0.0])

    parts = [core, skirt, lip]
    for sx in (-0.45, 0.45):
        for sz in (-0.26, 0.26):
            post = _beveled_box([0.105, 0.46, 0.10], bevel=0.012)
            post.apply_translation([sx, -0.13, sz])
            parts.append(post)
    return trimesh.util.concatenate(parts)


def _part_chest_lid() -> trimesh.Trimesh:
    """Vaulted barrel chest lid with raised wooden end-caps."""
    angles = np.linspace(0.0, np.pi, 19)
    profile = [(0.305 * float(np.cos(a)), 0.305 * float(np.sin(a))) for a in angles]
    barrel = _extrude_2d_profile(profile, depth=1.00)
    barrel.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [0, 1, 0]))
    barrel.apply_translation([0.0, 0.095, 0.0])

    cap_prof = [(0.325 * float(np.cos(a)), 0.325 * float(np.sin(a))) for a in angles]
    cap_l = _extrude_2d_profile(cap_prof, depth=0.075)
    cap_l.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [0, 1, 0]))
    cap_l.apply_translation([-0.48, 0.095, 0.0])
    cap_r = cap_l.copy()
    cap_r.apply_translation([0.96, 0.0, 0.0])
    return trimesh.util.concatenate([barrel, cap_l, cap_r])


def _part_chest_hardware() -> trimesh.Trimesh:
    """Unified iron hardware: bold curved lid+body straps, front lock plate + clasp, and side handles."""
    parts = []
    angles = np.linspace(0.0, np.pi, 19)
    outer_r, inner_r = 0.352, 0.295
    arch_prof = (
        [(outer_r * float(np.cos(a)), outer_r * float(np.sin(a))) for a in angles]
        + [(inner_r * float(np.cos(a)), inner_r * float(np.sin(a))) for a in reversed(angles)]
    )
    for sx in (-0.28, 0.28):
        arch = _extrude_2d_profile(arch_prof, depth=0.082)
        arch.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [0, 1, 0]))
        arch.apply_translation([sx, 0.095, 0.0])
        parts.append(arch)

        vert_f = _beveled_box([0.082, 0.50, 0.055], bevel=0.008)
        vert_f.apply_translation([sx, -0.14, 0.325])
        vert_b = vert_f.copy()
        vert_b.apply_translation([0.0, 0.0, -0.650])
        parts.extend([vert_f, vert_b])

    lock_plate = _beveled_box([0.18, 0.22, 0.055], bevel=0.010)
    lock_plate.apply_translation([0.0, 0.04, 0.340])
    hasp = _beveled_box([0.08, 0.14, 0.055], bevel=0.008)
    hasp.apply_translation([0.0, 0.12, 0.365])
    parts.extend([lock_plate, hasp])

    for sx in (-0.525, 0.525):
        plate = _beveled_box([0.055, 0.14, 0.17], bevel=0.008)
        plate.apply_translation([sx, -0.10, 0.0])
        bar = _beveled_box([0.065, 0.042, 0.15], bevel=0.008)
        bar.apply_translation([sx + (0.032 if sx > 0 else -0.032), -0.15, 0.0])
        parts.extend([plate, bar])

    return trimesh.util.concatenate(parts)


def _part_barrel_staves() -> trimesh.Trimesh:
    return _lathe_profile([
        (0.0, -0.48), (0.33, -0.48), (0.39, -0.20), (0.40, 0.0), (0.39, 0.20), (0.33, 0.48), (0.0, 0.48)
    ], sections=32)


def _part_barrel_hoops() -> trimesh.Trimesh:
    # Closed solid rectangular-ring cross-section so normals face outward and protrude clearly outside staves
    h1 = _lathe_profile([(0.35, 0.22), (0.415, 0.22), (0.422, 0.26), (0.415, 0.30), (0.35, 0.30), (0.35, 0.22)], sections=32)
    h2 = _lathe_profile([(0.35, -0.30), (0.415, -0.30), (0.422, -0.26), (0.415, -0.22), (0.35, -0.22), (0.35, -0.30)], sections=32)
    return trimesh.util.concatenate([h1, h2])


def _part_barrel_lid() -> trimesh.Trimesh:
    return _lathe_profile([(0.0, 0.46), (0.34, 0.46), (0.34, 0.50), (0.0, 0.50)], sections=32)


def _part_crate_panels() -> trimesh.Trimesh:
    """Recessed inner wooden crate body with distinct plank slats on all 6 faces."""
    core = _beveled_box([0.75, 0.75, 0.75], bevel=0.018)
    parts = [core]
    plank_offsets = (-0.26, -0.088, 0.088, 0.26)
    for dy in plank_offsets:
        pf = _beveled_box([0.74, 0.155, 0.032], bevel=0.006)
        pf.apply_translation([0.0, dy, 0.382])
        pb = pf.copy()
        pb.apply_translation([0.0, 0.0, -0.764])
        pl = _beveled_box([0.032, 0.155, 0.74], bevel=0.006)
        pl.apply_translation([-0.382, dy, 0.0])
        pr = pl.copy()
        pr.apply_translation([0.764, 0.0, 0.0])
        parts.extend([pf, pb, pl, pr])
    for dz in plank_offsets:
        pt = _beveled_box([0.74, 0.032, 0.155], bevel=0.006)
        pt.apply_translation([0.0, 0.382, dz])
        pbot = pt.copy()
        pbot.apply_translation([0.0, -0.764, 0.0])
        parts.extend([pt, pbot])
    return trimesh.util.concatenate(parts)


def _part_crate_frame() -> trimesh.Trimesh:
    """Heavy outer timber frame beams along all 12 cube edges plus diagonal side cross-battens."""
    parts = []
    e = 0.415
    t = 0.095
    span = 0.91
    for sx in (-e, e):
        for sz in (-e, e):
            p = _beveled_box([t, span, t], bevel=0.012)
            p.apply_translation([sx, 0.0, sz])
            parts.append(p)
    for sy in (-e, e):
        for sz in (-e, e):
            p = _beveled_box([span, t, t], bevel=0.012)
            p.apply_translation([0.0, sy, sz])
            parts.append(p)
    for sy in (-e, e):
        for sx in (-e, e):
            p = _beveled_box([t, t, span], bevel=0.012)
            p.apply_translation([sx, sy, 0.0])
            parts.append(p)
    diag_len = 0.96
    for sz in (-0.412, 0.412):
        d = _beveled_box([diag_len, 0.082, 0.042], bevel=0.008)
        d.apply_transform(trimesh.transformations.rotation_matrix(np.radians(45.0 if sz > 0 else -45.0), [0, 0, 1]))
        d.apply_translation([0.0, 0.0, sz])
        parts.append(d)
    for sx in (-0.412, 0.412):
        d = _beveled_box([0.042, 0.082, diag_len], bevel=0.008)
        d.apply_transform(trimesh.transformations.rotation_matrix(np.radians(45.0 if sx > 0 else -45.0), [1, 0, 0]))
        d.apply_translation([sx, 0.0, 0.0])
        parts.append(d)
    return trimesh.util.concatenate(parts)


def _part_crate_brackets() -> trimesh.Trimesh:
    """8 stamped steel 3-way corner L-brackets reinforcing the crate corners."""
    parts = []
    c = 0.445
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                px = _beveled_box([0.16, 0.075, 0.075], bevel=0.006)
                px.apply_translation([sx * (c - 0.055), sy * c, sz * c])
                py = _beveled_box([0.075, 0.16, 0.075], bevel=0.006)
                py.apply_translation([sx * c, sy * (c - 0.055), sz * c])
                pz = _beveled_box([0.075, 0.075, 0.16], bevel=0.006)
                pz.apply_translation([sx * c, sy * c, sz * (c - 0.055)])
                parts.extend([px, py, pz])
    return trimesh.util.concatenate(parts)


def _part_pillar_base() -> trimesh.Trimesh:
    """Classical stepped Attic column base: double square plinth + torus/scotia molding."""
    plinth1 = _beveled_box([0.84, 0.14, 0.84], bevel=0.020)
    plinth1.apply_translation([0.0, -1.08, 0.0])
    plinth2 = _beveled_box([0.72, 0.09, 0.72], bevel=0.016)
    plinth2.apply_translation([0.0, -0.97, 0.0])
    molding = _lathe_profile([
        (0.0, -0.94), (0.33, -0.94), (0.35, -0.90), (0.31, -0.87),
        (0.26, -0.85), (0.30, -0.82), (0.25, -0.79), (0.0, -0.79),
    ], sections=36)
    return trimesh.util.concatenate([plinth1, plinth2, molding])


def _part_pillar_shaft() -> trimesh.Trimesh:
    """Tall classical 16-flute column shaft with graceful entasis taper."""
    y_r = [
        (-0.81, 0.250, 0.0),
        (-0.75, 0.240, 0.0),
        (-0.70, 0.236, 1.0),
        (-0.35, 0.232, 1.0),
        (0.05, 0.222, 1.0),
        (0.45, 0.208, 1.0),
        (0.71, 0.194, 1.0),
        (0.76, 0.198, 0.0),
        (0.82, 0.212, 0.0),
    ]
    n_sec = 64
    n_flutes = 16
    verts = []
    ring_idx = []
    for y, r_base, flute_amp in y_r:
        r_start = len(verts)
        for s in range(n_sec):
            ang = 2.0 * np.pi * s / n_sec
            groove = max(0.0, float(np.cos(n_flutes * ang)))
            r = r_base * (1.0 - 0.065 * flute_amp * groove)
            verts.append([r * float(np.cos(ang)), y, r * float(np.sin(ang))])
        ring_idx.append(r_start)

    faces = []
    for i in range(len(y_r) - 1):
        r0, r1 = ring_idx[i], ring_idx[i + 1]
        for s in range(n_sec):
            sn = (s + 1) % n_sec
            faces.append([r0 + s, r0 + sn, r1 + sn])
            faces.append([r0 + s, r1 + sn, r1 + s])

    bot_c = len(verts)
    verts.append([0.0, y_r[0][0], 0.0])
    for s in range(n_sec):
        sn = (s + 1) % n_sec
        faces.append([bot_c, ring_idx[0] + sn, ring_idx[0] + s])

    top_c = len(verts)
    verts.append([0.0, y_r[-1][0], 0.0])
    top_r = ring_idx[-1]
    for s in range(n_sec):
        sn = (s + 1) % n_sec
        faces.append([top_c, top_r + s, top_r + sn])

    mesh = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def _part_pillar_capital() -> trimesh.Trimesh:
    """Classical column capital: astragal neck ring, flared curved echinus, stepped abacus."""
    echinus = _lathe_profile([
        (0.0, 0.79), (0.215, 0.79), (0.245, 0.82), (0.215, 0.85),
        (0.245, 0.88), (0.315, 0.93), (0.355, 0.97), (0.0, 0.97),
    ], sections=36)
    abacus1 = _beveled_box([0.74, 0.09, 0.74], bevel=0.016)
    abacus1.apply_translation([0.0, 0.99, 0.0])
    abacus2 = _beveled_box([0.86, 0.13, 0.86], bevel=0.020)
    abacus2.apply_translation([0.0, 1.09, 0.0])
    return trimesh.util.concatenate([echinus, abacus1, abacus2])


def _part_floor_tile() -> trimesh.Trimesh:
    # Lies FLAT in X-Z (Y-up!) with beveled edges
    slab = _beveled_box([1.20, 0.14, 1.20], bevel=0.024)
    top = _beveled_box([1.10, 0.06, 1.10], bevel=0.018)
    top.apply_translation([0.0, 0.08, 0.0])
    return trimesh.util.concatenate([slab, top])


# ---------------------------------------------------------------------------
# Template Registry
# ---------------------------------------------------------------------------

PROP_TEMPLATES: Dict[str, Dict] = {
    "sword": {
        "name": "Fantasy Sword",
        "description": "Diamond-section blade with fuller, curved guard, 32-seg lathe grip & pommel",
        "parts": {
            "blade": {"builder": _part_sword_blade, "default_material": "steel", "uv_world_size": 0.45},
            "guard": {"builder": _part_sword_guard, "default_material": "steel", "uv_world_size": 0.45},
            "grip": {"builder": _part_sword_grip, "default_material": "leather", "uv_world_size": 0.35},
            "pommel": {"builder": _part_sword_pommel, "default_material": "steel", "uv_world_size": 0.35},
        },
    },
    "dagger": {
        "name": "Fantasy Dragon Dagger",
        "description": "Broad diamond-ridge blade, U-cupping crossguard, ringed grip & medallion pommel",
        "parts": {
            "blade": {"builder": _part_dagger_blade, "default_material": "steel", "uv_world_size": 0.35},
            "guard": {"builder": _part_dagger_guard, "default_material": "steel", "uv_world_size": 0.35},
            "grip": {"builder": _part_dagger_grip, "default_material": "leather", "uv_world_size": 0.30},
            "pommel": {"builder": _part_dagger_pommel, "default_material": "steel", "uv_world_size": 0.30},
        },
    },
    "axe": {
        "name": "Battle Axe",
        "description": "Extruded axe head, 32-seg lathe handle, and leather binding",
        "parts": {
            "head": {"builder": _part_axe_head, "default_material": "steel", "uv_world_size": 0.45},
            "handle": {"builder": _part_axe_handle, "default_material": "wood", "uv_world_size": 0.55},
            "binding": {"builder": _part_axe_binding, "default_material": "leather", "uv_world_size": 0.35},
        },
    },
    "shield": {
        "name": "Circular Iron Shield",
        "description": "Elden Ring style domed circular board, riveted iron rim & spiked boss",
        "parts": {
            "board": {"builder": _part_shield_board, "default_material": "wood", "uv_world_size": 0.65},
            "rim": {"builder": _part_shield_rim, "default_material": "steel", "uv_world_size": 0.45},
            "boss": {"builder": _part_shield_boss, "default_material": "steel", "uv_world_size": 0.35},
        },
    },
    "pistol": {
        "name": "Tactical Pistol",
        "description": "Merged steel slide & barrel with contoured polymer frame & grip",
        "parts": {
            "slide": {"builder": _part_pistol_slide, "default_material": "steel", "uv_world_size": 0.45},
            "frame": {"builder": _part_pistol_frame, "default_material": "plastic_rubber", "uv_world_size": 0.35},
        },
    },
    "rifle": {
        "name": "AK-47 Assault Rifle",
        "description": "Merged AK-47 stamped metal body & banana mag with wooden stock & handguard",
        "parts": {
            "body": {"builder": _part_rifle_body, "default_material": "steel", "uv_world_size": 0.55},
            "furniture": {"builder": _part_rifle_furniture, "default_material": "wood", "uv_world_size": 0.50},
        },
    },
    "chest": {
        "name": "Treasure Chest",
        "description": "Framed chest body, vaulted barrel lid, and unified iron straps/lock/rings",
        "parts": {
            "body": {"builder": _part_chest_body, "default_material": "wood", "uv_world_size": 0.65},
            "lid": {"builder": _part_chest_lid, "default_material": "wood", "uv_world_size": 0.65},
            "hardware": {"builder": _part_chest_hardware, "default_material": "steel", "uv_world_size": 0.45},
        },
    },
    "barrel": {
        "name": "Storage Barrel",
        "description": "32-seg curved wooden staves, metal hoops, and top lid",
        "parts": {
            "staves": {"builder": _part_barrel_staves, "default_material": "wood", "uv_world_size": 0.65},
            "hoops": {"builder": _part_barrel_hoops, "default_material": "steel", "uv_world_size": 0.45},
            "lid": {"builder": _part_barrel_lid, "default_material": "wood", "uv_world_size": 0.55},
        },
    },
    "crate": {
        "name": "Supply Crate",
        "description": "Plank-slatted crate core, cross-braced timber frame, and steel corner brackets",
        "parts": {
            "panels": {"builder": _part_crate_panels, "default_material": "wood", "uv_world_size": 0.65},
            "frame": {"builder": _part_crate_frame, "default_material": "wood", "uv_world_size": 0.60},
            "brackets": {"builder": _part_crate_brackets, "default_material": "steel", "uv_world_size": 0.45},
        },
    },
    "pillar": {
        "name": "Classical Fluted Pillar",
        "description": "Stepped Attic pedestal base, 16-flute entasis shaft, and sculpted capital",
        "parts": {
            "base": {"builder": _part_pillar_base, "default_material": "stone", "uv_world_size": 0.85},
            "shaft": {"builder": _part_pillar_shaft, "default_material": "marble", "uv_world_size": 0.90},
            "capital": {"builder": _part_pillar_capital, "default_material": "stone", "uv_world_size": 0.85},
        },
    },
    "tile": {
        "name": "Floor Tile",
        "description": "Flat beveled modular dungeon floor block",
        "parts": {
            "tile": {"builder": _part_floor_tile, "default_material": "stone", "uv_world_size": 0.95},
        },
    },
}

# LRU Asset Cache (max 64 built scenes)
MAX_CACHE_ASSETS = 64
_ASSET_CACHE: "OrderedDict[str, Dict]" = OrderedDict()


def _cache_put(asset_id: str, record: Dict):
    _ASSET_CACHE[asset_id] = record
    _ASSET_CACHE.move_to_end(asset_id)
    while len(_ASSET_CACHE) > MAX_CACHE_ASSETS:
        _ASSET_CACHE.popitem(last=False)


def _cache_get(asset_id: str) -> Optional[Dict]:
    rec = _ASSET_CACHE.get(asset_id)
    if rec is not None:
        _ASSET_CACHE.move_to_end(asset_id)
    return rec


def derive_normal_and_roughness(
    albedo_img: Image.Image,
    base_roughness: float = 0.65,
    strength: float = 0.30,
    metallic: float = 0.0,
) -> Tuple[Image.Image, Image.Image]:
    """
    Derives a smooth tangent-space Normal Map (from low-pass Gaussian-filtered height)
    and a glTF 2.0 packed MetallicRoughness texture (R=255, G=roughness, B=metallic).
    """
    gray = np.asarray(albedo_img.convert("L"), dtype=np.float32) / 255.0
    height = gaussian_filter(gray, sigma=1.8, mode="wrap")
    dx = sobel(height, axis=1, mode="wrap") * float(strength)
    dy = sobel(height, axis=0, mode="wrap") * float(strength)
    dz = np.ones_like(height)
    norm = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-8
    normal_rgb = np.stack([(-dx / norm) * 0.5 + 0.5, (-dy / norm) * 0.5 + 0.5, (dz / norm) * 0.5 + 0.5], axis=-1)
    normal_img = Image.fromarray(np.clip(normal_rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    rough_arr = np.clip(base_roughness + (0.5 - height) * 0.12, 0.08, 0.98)
    g_chan = (rough_arr * 255.0).astype(np.uint8)
    b_chan = np.full_like(g_chan, int(np.clip(metallic, 0.0, 1.0) * 255.0))
    r_chan = np.full_like(g_chan, 255)
    mr_img = Image.fromarray(np.stack([r_chan, g_chan, b_chan], axis=-1), mode="RGB")
    return normal_img, mr_img


def _world_box_uvs(mesh: trimesh.Trimesh, tile_world_size_m: float) -> np.ndarray:
    """World-scale box projection per face after unmerging vertices for uniform texel density."""
    verts = mesh.vertices
    if len(verts) == 3 * len(mesh.faces):
        norms = np.repeat(mesh.face_normals, 3, axis=0)
    else:
        norms = mesh.vertex_normals
    uv = np.zeros((len(verts), 2), dtype=np.float32)
    dom = np.argmax(np.abs(norms), axis=1)
    x_m, y_m, z_m = dom == 0, dom == 1, dom == 2
    uv[x_m, 0], uv[x_m, 1] = verts[x_m, 2], verts[x_m, 1]
    uv[y_m, 0], uv[y_m, 1] = verts[y_m, 0], verts[y_m, 2]
    uv[z_m, 0], uv[z_m, 1] = verts[z_m, 0], verts[z_m, 1]
    scale = max(float(tile_world_size_m), 0.1)
    return uv / scale


def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def _export_scene_files(asset_id: str, scene: trimesh.Scene, part_albedos: Dict[str, Image.Image]):
    glb_path = os.path.join(OUTPUT_3D_DIR, f"{asset_id}.glb")
    scene.export(glb_path, file_type="glb")

    obj_zip_path = os.path.join(OUTPUT_3D_DIR, f"{asset_id}_obj.zip")
    with zipfile.ZipFile(obj_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        mtl_lines = [f"# GameForge AI Material Library ({asset_id})\n"]
        obj_lines = [f"mtllib {asset_id}.mtl\n"]
        v_offset = 1
        vt_offset = 1
        for part_name, geom in scene.geometry.items():
            tex_name = f"{part_name}_albedo.png"
            buf = io.BytesIO()
            part_albedos[part_name].save(buf, format="PNG")
            zf.writestr(tex_name, buf.getvalue())
            mtl_lines.append(f"newmtl mat_{part_name}\nKd 1.0 1.0 1.0\nmap_Kd {tex_name}\n\n")
            obj_lines.append(f"o {part_name}\nusemtl mat_{part_name}\n")
            for v in geom.vertices:
                obj_lines.append(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
            uvs = getattr(geom.visual, "uv", None)
            if uvs is not None:
                for uv in uvs:
                    obj_lines.append(f"vt {uv[0]:.5f} {uv[1]:.5f}\n")
            for f in geom.faces:
                if uvs is not None:
                    a, b, c = f[0] + v_offset, f[1] + v_offset, f[2] + v_offset
                    ta, tb, tc = f[0] + vt_offset, f[1] + vt_offset, f[2] + vt_offset
                    obj_lines.append(f"f {a}/{ta} {b}/{tb} {c}/{tc}\n")
                else:
                    obj_lines.append(f"f {f[0]+v_offset} {f[1]+v_offset} {f[2]+v_offset}\n")
            v_offset += len(geom.vertices)
            if uvs is not None:
                vt_offset += len(uvs)
        zf.writestr(f"{asset_id}.mtl", "".join(mtl_lines))
        zf.writestr(f"{asset_id}.obj", "".join(obj_lines))


def build_part_prop_3d(
    template: str = "sword",
    assignments: Optional[Dict[str, str]] = None,
    seed: int = 1337,
    anti_repeat_blend: bool = False,
    color_edit: Optional[Dict] = None,
) -> Dict:
    """Builds a multi-part trimesh.Scene with per-part PBRMaterials and named nodes."""
    if template not in PROP_TEMPLATES:
        raise ValueError(f"Unknown template '{template}'. Valid templates: {list(PROP_TEMPLATES.keys())}")

    classes, catalog = texture_cgan_service.load_texture_config()
    tpl = PROP_TEMPLATES[template]
    tpl_parts = tpl["parts"]

    final_assignments: Dict[str, str] = {}
    for p_name, p_meta in tpl_parts.items():
        mat = (assignments or {}).get(p_name) or p_meta["default_material"]
        if mat not in classes:
            raise ValueError(f"Unknown material '{mat}' for part '{p_name}'. Valid materials: {classes}")
        final_assignments[p_name] = mat

    scene = trimesh.Scene()
    part_records = {}
    part_albedos = {}
    weights_modes = set()

    for idx, (p_name, p_meta) in enumerate(tpl_parts.items()):
        mat_name = final_assignments[p_name]
        mat_cfg = catalog.get(mat_name, {})
        part_seed = int(seed) + idx * 101

        use_anti_repeat = bool(anti_repeat_blend) or (float(p_meta["uv_world_size"]) >= 0.85)
        albedo_img, tex_meta = texture_cgan_service.generate_material_texture_with_meta(
            mat_name, seed=part_seed, anti_repeat_blend=use_anti_repeat, color_edit=color_edit, upscale_to=256
        )
        w_mode = tex_meta["weights"]
        weights_modes.add(w_mode)
        roughness = float(mat_cfg.get("default_roughness", 0.7))
        metallic = float(mat_cfg.get("metallic", 0))
        bump_scale = 0.30
        normal_img, mr_img = derive_normal_and_roughness(
            albedo_img, base_roughness=roughness, strength=bump_scale, metallic=metallic
        )

        mesh = p_meta["builder"]()
        mesh.unmerge_vertices()
        tile_m = max(float(mat_cfg.get("tile_world_size_m", 0.5)), float(p_meta["uv_world_size"]))
        uv = _world_box_uvs(mesh, tile_m)

        pbr = PBRMaterial(
            name=f"{p_name}_{mat_name}",
            baseColorTexture=albedo_img,
            normalTexture=normal_img,
            metallicRoughnessTexture=mr_img,
            roughnessFactor=1.0,
            metallicFactor=1.0,
        )
        mesh.visual = TextureVisuals(uv=uv, material=pbr)
        scene.add_geometry(mesh, node_name=p_name, geom_name=p_name)

        part_albedos[p_name] = albedo_img
        part_records[p_name] = {
            "part": p_name,
            "material": mat_name,
            "seed": part_seed,
            "seed_used": tex_meta["seed_used"],
            "candidate_score": tex_meta["candidate_score"],
            "gate_fallback": tex_meta["gate_fallback"],
            "anti_repeat_blend": tex_meta["anti_repeat_blend"],
            "color_edit": color_edit,
            "bump_scale": bump_scale,
            "tile_world_size_m": round(tile_m, 3),
            "metallic": metallic,
            "roughness": roughness,
            "vertex_count": int(len(mesh.vertices)),
            "face_count": int(len(mesh.faces)),
            "albedo_b64": _img_to_b64(albedo_img),
            "normal_b64": _img_to_b64(normal_img),
            "mr_b64": _img_to_b64(mr_img),
        }

    asset_id = f"prop_{template}_{uuid.uuid4().hex[:10]}"
    _export_scene_files(asset_id, scene, part_albedos)
    overall_weights = "trained" if weights_modes == {"trained"} else "fallback"

    _cache_put(asset_id, {
        "template": template,
        "scene": scene,
        "part_albedos": part_albedos,
        "part_records": part_records,
        "weights": overall_weights,
    })

    return {
        "asset_id": asset_id,
        "template": template,
        "template_name": tpl["name"],
        "weights": overall_weights,
        "glb_url": f"/api/3d/download/{asset_id}?fmt=glb",
        "obj_url": f"/api/3d/download/{asset_id}?fmt=obj",
        "parts": list(part_records.values()),
    }


def retexture_prop_part(
    asset_id: str,
    part: str,
    material: str,
    seed: Optional[int] = None,
    anti_repeat_blend: bool = False,
    tint_hex: Optional[str] = None,
    color_edit: Optional[Dict] = None,
    roughness: Optional[float] = None,
    metallic: Optional[float] = None,
    bump_scale: Optional[float] = None,
) -> Dict:
    """Regenerates texture for ONE part only, baking color edits into albedo PNG."""
    rec = _cache_get(asset_id)
    if rec is None:
        raise FileNotFoundError(f"3D asset '{asset_id}' not found or expired from cache.")

    template = rec["template"]
    tpl_parts = PROP_TEMPLATES[template]["parts"]
    if part not in tpl_parts:
        raise ValueError(f"Unknown part '{part}' for template '{template}'. Valid parts: {list(tpl_parts.keys())}")

    classes, catalog = texture_cgan_service.load_texture_config()
    if material not in classes:
        raise ValueError(f"Unknown material '{material}'. Valid materials: {classes}")

    merged_edit = dict(color_edit) if color_edit else {}
    if tint_hex and not merged_edit.get("tint_hex"):
        merged_edit["tint_hex"] = tint_hex
        merged_edit.setdefault("tint_strength", 0.5)

    scene: trimesh.Scene = rec["scene"]
    use_seed = int(seed) if seed is not None else int(rec["part_records"][part]["seed"]) + 1
    albedo_img, tex_meta = texture_cgan_service.generate_material_texture_with_meta(
        material,
        seed=use_seed,
        anti_repeat_blend=anti_repeat_blend,
        color_edit=merged_edit or None,
        upscale_to=256,
    )
    w_mode = tex_meta["weights"]

    mat_cfg = catalog.get(material, {})
    use_rough = float(roughness) if roughness is not None else float(mat_cfg.get("default_roughness", 0.7))
    use_metal = float(metallic) if metallic is not None else float(mat_cfg.get("metallic", 0))
    use_bump = float(bump_scale) if bump_scale is not None else 0.30
    normal_img, mr_img = derive_normal_and_roughness(
        albedo_img, base_roughness=use_rough, strength=use_bump, metallic=use_metal
    )

    geom = scene.geometry[part]
    tile_m = max(float(mat_cfg.get("tile_world_size_m", 0.5)), float(tpl_parts[part]["uv_world_size"]))
    uv = _world_box_uvs(geom, tile_m)
    pbr = PBRMaterial(
        name=f"{part}_{material}",
        baseColorTexture=albedo_img,
        normalTexture=normal_img,
        metallicRoughnessTexture=mr_img,
        roughnessFactor=1.0,
        metallicFactor=1.0,
    )
    geom.visual = TextureVisuals(uv=uv, material=pbr)

    rec["part_albedos"][part] = albedo_img
    rec["part_records"][part] = {
        "part": part,
        "material": material,
        "seed": use_seed,
        "seed_used": tex_meta["seed_used"],
        "candidate_score": tex_meta["candidate_score"],
        "gate_fallback": tex_meta["gate_fallback"],
        "anti_repeat_blend": tex_meta["anti_repeat_blend"],
        "color_edit": merged_edit or None,
        "bump_scale": use_bump,
        "tile_world_size_m": round(tile_m, 3),
        "metallic": use_metal,
        "roughness": use_rough,
        "vertex_count": int(len(geom.vertices)),
        "face_count": int(len(geom.faces)),
        "albedo_b64": _img_to_b64(albedo_img),
        "normal_b64": _img_to_b64(normal_img),
        "mr_b64": _img_to_b64(mr_img),
    }
    rec["weights"] = w_mode
    _export_scene_files(asset_id, scene, rec["part_albedos"])

    return {
        "asset_id": asset_id,
        "template": template,
        "updated_part": rec["part_records"][part],
        "weights": w_mode,
        "glb_url": f"/api/3d/download/{asset_id}?fmt=glb",
        "obj_url": f"/api/3d/download/{asset_id}?fmt=obj",
        "parts": list(rec["part_records"].values()),
    }


# ---------------------------------------------------------------------------
# Phase 6 / P4: Rule-Based Prompt-to-Part, Material & Color Lexicon
# ---------------------------------------------------------------------------

MATERIAL_SYNONYMS = {
    "rusted": "rusted_metal", "rusty": "rusted_metal", "corroded": "rusted_metal", "oxidized": "rusted_metal",
    "steel": "steel", "iron": "steel", "metal": "steel", "metallic": "steel", "chrome": "steel",
    "wood": "wood", "wooden": "wood", "oak": "wood", "pine": "wood", "plank": "wood",
    "leather": "leather", "hide": "leather", "suede": "leather",
    "fabric": "fabric", "cloth": "fabric", "linen": "fabric", "wool": "fabric", "silk": "fabric",
    "rubber": "plastic_rubber", "plastic": "plastic_rubber", "polymer": "plastic_rubber", "polymeric": "plastic_rubber",
    "marble": "marble", "onyx": "marble", "travertine": "marble",
    "concrete": "concrete", "cement": "concrete", "asphalt": "concrete", "plaster": "concrete",
    "brick": "brick", "bricks": "brick",
    "stone": "stone", "rock": "stone", "granite": "stone", "cobble": "stone",
    "dirt": "dirt", "mud": "dirt", "soil": "dirt", "sand": "dirt", "gravel": "dirt",
    "grass": "grass", "moss": "grass", "turf": "grass",
}

TEMPLATE_SYNONYMS = {
    "wall": "tile", "floor": "tile", "slab": "tile", "block": "tile",
    "column": "pillar", "pedestal": "pillar",
    "box": "crate",
    "blade": "sword", "longsword": "sword",
    "knife": "dagger",
    "gun": "pistol", "handgun": "pistol", "ak": "rifle", "ak47": "rifle", "assault": "rifle",
}

PART_SYNONYMS = {
    "edge": "blade", "blade": "blade",
    "hilt": ("grip", "frame", "furniture", "handle"),
    "handle": ("handle", "grip", "frame", "furniture"),
    "grip": ("grip", "frame", "furniture", "handle"),
    "crossguard": "guard", "guard": "guard",
    "pommel": "pommel",
    "head": "head", "binding": "binding", "wrap": "binding",
    "board": "board", "face": "board", "rim": "rim", "trim": "rim", "boss": "boss",
    "body": "body", "slide": "slide", "frame": "frame",
    "barrel": ("slide", "body"),
    "trigger": "frame",
    "receiver": "body", "mag": "body", "magazine": "body", "muzzle": "body",
    "stock": "furniture", "handguard": "furniture", "furniture": "furniture",
    "lid": "lid", "top": "lid", "bands": "hardware", "straps": "hardware", "lock": "hardware", "clasp": "hardware", "hardware": "hardware",
    "staves": "staves", "hoops": "hoops", "panels": "panels", "braces": "frame", "brackets": "brackets", "corners": "brackets",
    "base": "base", "shaft": "shaft", "column": "shaft", "capital": "capital", "tile": "tile", "floor": "tile", "wall": "tile",
}

COLOR_SYNONYMS = {
    "pink": "pink", "rose": "rose", "magenta": "pink",
    "gold": "gold", "golden": "gold", "brass": "brass", "platinum": "platinum",
    "silver": "silver", "chrome": "silver",
    "bronze": "bronze", "copper": "copper", "gunmetal": "gunmetal",
    "black": "black", "dark": "black", "white": "white", "ivory": "white",
    "red": "red", "crimson": "crimson", "blue": "blue", "cobalt": "cobalt",
    "green": "green", "emerald": "emerald", "teal": "teal", "cyan": "cyan",
    "purple": "purple", "violet": "purple", "orange": "orange", "amber": "orange",
    "yellow": "yellow",
}


def parse_prompt_to_part_assignments(prompt: str, template: str = "auto", transformer_service=None) -> Dict:
    """
    Extracts template (including unknown nouns like 'wall'->'tile'), material overrides,
    and colour words into color_edit automatically.
    """
    lower = (prompt or "").lower()
    tokens = re.findall(r"[a-z]+", lower)
    transformer_spec = {}
    chosen_tpl = template if template in PROP_TEMPLATES else None
    if chosen_tpl is None:
        for tok in tokens:
            if tok in PROP_TEMPLATES:
                chosen_tpl = tok
                break
            if tok in TEMPLATE_SYNONYMS:
                chosen_tpl = TEMPLATE_SYNONYMS[tok]
                break
        if chosen_tpl is None and transformer_service is not None:
            try:
                transformer_spec = transformer_service.generate_concept_spec(prompt or "") or {}
            except Exception:
                transformer_spec = {}
            t_str = str(transformer_spec).lower()
            for k in PROP_TEMPLATES:
                if k in t_str:
                    chosen_tpl = k
                    break
        chosen_tpl = chosen_tpl or "sword"

    valid_parts = PROP_TEMPLATES[chosen_tpl]["parts"]
    classes, _ = texture_cgan_service.load_texture_config()
    assignments = {p: meta["default_material"] for p, meta in valid_parts.items()}

    # 1. Extract all material mentions (part-specific first, then general fallback)
    general_materials = []
    explicit_parts = set()
    for idx, tok in enumerate(tokens):
        mat = MATERIAL_SYNONYMS.get(tok)
        if mat and mat in classes:
            assigned = False
            for offset in (1, 2):
                if idx + offset < len(tokens):
                    p_raw = PART_SYNONYMS.get(tokens[idx + offset])
                    cands = p_raw if isinstance(p_raw, tuple) else ((p_raw,) if p_raw else ())
                    p_cand = next((c for c in cands if c in valid_parts), None)
                    if p_cand:
                        assignments[p_cand] = mat
                        explicit_parts.add(p_cand)
                        assigned = True
                        break
            if not assigned:
                general_materials.append(mat)

    # General material overrides template defaults (e.g. "pink coloured steel wall" -> tile: steel)
    if general_materials:
        primary_mat = general_materials[0]
        for p_name in valid_parts:
            if p_name not in explicit_parts:
                assignments[p_name] = primary_mat
    else:
        primary_part = next(iter(valid_parts.keys()))
        primary_mat = assignments[primary_part]

    # 2. Extract colour words -> auto-fill color_edit
    color_name = None
    color_edit = None
    for tok in tokens:
        if tok in COLOR_SYNONYMS:
            color_name = tok
            spec = COLOR_SYNONYMS[tok]
            if isinstance(spec, str):
                color_edit = dict(texture_cgan_service.COLOR_EDIT_PRESETS[spec])
            else:
                color_edit = dict(spec)
            break

    return {
        "template": chosen_tpl,
        "primary_material": primary_mat,
        "color_name": color_name,
        "color_edit": color_edit,
        "assignments": assignments,
        "transformer_spec": transformer_spec,
        "parser_mode": "lexicon_rule_based",
    }


# ---------------------------------------------------------------------------
# Experimental Diffusion 3D Walk Cycle (Preserved)
# ---------------------------------------------------------------------------

def sprite_to_relief_mesh(sprite_img: Image.Image, max_depth: float = 0.24) -> trimesh.Trimesh:
    rgba = sprite_img.convert("RGBA")
    arr = np.asarray(rgba)
    alpha = arr[:, :, 3] >= 128
    h, w = alpha.shape
    ys, xs = np.where(alpha)
    if len(ys) == 0:
        raise ValueError("Sprite frame is completely transparent; cannot build 3D mesh.")

    dist = distance_transform_edt(alpha)
    max_d = float(dist.max()) if dist.max() > 0 else 1.0
    depth_map = np.clip(0.06 + (dist / max_d) * max_depth, 0.06, max_depth)

    scale = 1.6 / max(h, w)
    half_w, half_h = w / 2.0, h / 2.0
    n = len(ys)
    unit_v = np.array([
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
        [-0.5, -0.5,  0.5], [0.5, -0.5,  0.5], [0.5, 0.5,  0.5], [-0.5, 0.5,  0.5],
    ], dtype=np.float32)
    unit_f = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ], dtype=np.int64)

    depths = depth_map[ys, xs]
    cx = (xs - half_w + 0.5) * scale
    cy = (half_h - ys - 0.5) * scale
    scales = np.column_stack([np.full(n, scale * 1.02, np.float32), np.full(n, scale * 1.02, np.float32), depths.astype(np.float32)])
    centers = np.column_stack([cx.astype(np.float32), cy.astype(np.float32), np.zeros(n, np.float32)])

    all_verts = (unit_v[None, :, :] * scales[:, None, :] + centers[:, None, :]).reshape(-1, 3)
    offsets = (np.arange(n, dtype=np.int64) * 8)[:, None, None]
    all_faces = (unit_f[None, :, :] + offsets).reshape(-1, 3)
    rgba_pixels = np.column_stack([arr[ys, xs, :3], np.full(n, 255, dtype=np.uint8)])
    mesh = trimesh.Trimesh(vertices=all_verts, faces=all_faces, process=False)
    mesh.visual.face_colors = np.repeat(rgba_pixels, 12, axis=0)
    return mesh


def build_walk_cycle_3d(frames_b64: List[str]) -> Dict:
    if not frames_b64:
        raise ValueError("No walk-cycle frames provided.")
    pack_id = f"walk3d_{uuid.uuid4().hex[:10]}"
    frame_results = []
    for idx, item in enumerate(frames_b64):
        b64_str = (item.get("image_b64") or item.get("image") or "") if isinstance(item, dict) else str(item)
        payload = b64_str.split(",", 1)[1] if "," in b64_str else b64_str
        img = Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGBA")
        mesh = sprite_to_relief_mesh(img)
        frame_asset_id = f"{pack_id}_f{idx + 1}"
        mesh.export(os.path.join(OUTPUT_3D_DIR, f"{frame_asset_id}.glb"), file_type="glb")
        frame_results.append({
            "frame": idx + 1,
            "asset_id": frame_asset_id,
            "glb_url": f"/api/3d/download/{frame_asset_id}?fmt=glb",
            "vertex_count": int(len(mesh.vertices)),
            "face_count": int(len(mesh.faces)),
        })
    return {"pack_id": pack_id, "frame_count": len(frame_results), "fps": 8, "frames": frame_results}


def get_3d_asset_path(asset_id: str, fmt: str = "glb") -> str:
    safe_id = os.path.basename(asset_id)
    if fmt.lower() == "obj":
        zip_path = os.path.join(OUTPUT_3D_DIR, f"{safe_id}_obj.zip")
        if os.path.exists(zip_path):
            return zip_path
        obj_path = os.path.join(OUTPUT_3D_DIR, f"{safe_id}.obj")
        if os.path.exists(obj_path):
            return obj_path
    else:
        glb_path = os.path.join(OUTPUT_3D_DIR, f"{safe_id}.glb")
        if os.path.exists(glb_path):
            return glb_path
    raise FileNotFoundError(f"3D asset '{asset_id}' ({fmt}) not found.")
