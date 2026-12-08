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
    return _diamond_blade(y_start=-0.02, y_end=0.90, base_w=0.115, tip_w=0.014, thick=0.036)


def _part_sword_guard() -> trimesh.Trimesh:
    return _curved_crossguard(width=0.40, height=0.055, depth=0.085, curve_y=0.038)


def _part_sword_grip() -> trimesh.Trimesh:
    # Overlaps guard at y=-0.015 and pommel at y=-0.275
    return _lathe_profile([
        (0.036, -0.015), (0.032, -0.06), (0.028, -0.145), (0.032, -0.23), (0.036, -0.275)
    ], sections=32)


def _part_sword_pommel() -> trimesh.Trimesh:
    return _lathe_profile([
        (0.0, -0.265), (0.048, -0.28), (0.068, -0.325), (0.048, -0.37), (0.0, -0.385)
    ], sections=32)


def _part_dagger_blade() -> trimesh.Trimesh:
    # Starts at y=-0.02 so it embeds cleanly into guard (no floating gap!)
    return _diamond_blade(y_start=-0.02, y_end=0.52, base_w=0.085, tip_w=0.010, thick=0.028)


def _part_dagger_guard() -> trimesh.Trimesh:
    return _curved_crossguard(width=0.25, height=0.046, depth=0.068, curve_y=0.028)


def _part_dagger_grip() -> trimesh.Trimesh:
    return _lathe_profile([
        (0.030, -0.015), (0.026, -0.06), (0.024, -0.12), (0.027, -0.18), (0.031, -0.225)
    ], sections=32)


def _part_dagger_pommel() -> trimesh.Trimesh:
    return _lathe_profile([
        (0.0, -0.215), (0.040, -0.23), (0.054, -0.265), (0.036, -0.30), (0.0, -0.315)
    ], sections=32)


def _part_axe_head() -> trimesh.Trimesh:
    """Flared battle-axe head tapering smoothly from socket collar to sharp curved blade edge."""
    # Vertices: socket back (x=-0.03), mid bevel (x=0.22), sharp cutting edge (x=0.35)
    # 3 rows (bottom, middle, top) across Z (+z, -z) for clean wedge bevel
    ys_back = [0.22, 0.32, 0.42]
    ys_mid = [0.14, 0.32, 0.50]
    ys_edge = [0.09, 0.32, 0.55]
    xs = [-0.03, 0.21, 0.35]
    zs = [0.028, 0.018, 0.004]
    y_grid = [ys_back, ys_mid, ys_edge]

    verts = []
    # Front (+Z) 3x3 grid: indices 0..8; Back (-Z) 3x3 grid: indices 9..17
    for side in (1.0, -1.0):
        for col in range(3):
            for row in range(3):
                verts.append([xs[col], y_grid[col][row], side * zs[col]])

    faces = []
    for col in range(2):
        for row in range(2):
            a = col * 3 + row
            b = (col + 1) * 3 + row
            c = (col + 1) * 3 + (row + 1)
            d = col * 3 + (row + 1)
            faces.append([a, b, c]); faces.append([a, c, d])
            ba, bb, bc, bd = a + 9, b + 9, c + 9, d + 9
            faces.append([ba, bc, bb]); faces.append([ba, bd, bc])

    # Perimeter stitching (CCW outward)
    perim = [0, 3, 6, 7, 8, 5, 2, 1]
    for i in range(len(perim)):
        u = perim[i]
        v = perim[(i + 1) % len(perim)]
        faces.append([u, u + 9, v + 9]); faces.append([u, v + 9, v])

    mesh = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float32), faces=np.array(faces, dtype=np.int64), process=True)
    mesh.fix_normals()
    return mesh


def _part_axe_handle() -> trimesh.Trimesh:
    return _lathe_profile([
        (0.034, -0.60), (0.032, -0.20), (0.035, 0.25), (0.038, 0.50), (0.0, 0.52)
    ], sections=32)


def _part_axe_binding() -> trimesh.Trimesh:
    return _lathe_profile([
        (0.046, 0.21), (0.050, 0.32), (0.046, 0.43)
    ], sections=32)


def _curved_shield_grid(w: float = 0.74, h: float = 0.94, thick: float = 0.04, curve_z: float = 0.14) -> trimesh.Trimesh:
    """Heater-shield face curved smoothly in Z along X."""
    nx, ny = 14, 14
    xs = np.linspace(-w * 0.5, w * 0.5, nx)
    ys = np.linspace(-h * 0.5, h * 0.5, ny)
    verts, faces = [], []

    def _x_scale(y):
        # Taper bottom half into a classic heater-shield point
        if y >= 0.08:
            return 1.0
        t = (0.08 - y) / (h * 0.5 + 0.08)
        return max(0.18, 1.0 - 0.82 * (t ** 1.4))

    for side in (0.5 * thick, -0.5 * thick):
        for y in ys:
            sx = _x_scale(y)
            for x in xs:
                xx = x * sx
                zz = -curve_z * (xx / (w * 0.5)) ** 2 + side
                verts.append([xx, float(y), float(zz)])

    stride = nx * ny
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            faces.append([a, b, d]); faces.append([a, d, c])
            faces.append([stride + a, stride + d, stride + b]); faces.append([stride + a, stride + c, stride + d])
    # Stitch outer boundary
    for i in range(nx - 1):
        faces.append([i, stride + i, stride + i + 1]); faces.append([i, stride + i + 1, i + 1])
        top = (ny - 1) * nx + i
        faces.append([top, top + 1, stride + top + 1]); faces.append([top, stride + top + 1, stride + top])
    for j in range(ny - 1):
        l0, l1 = j * nx, (j + 1) * nx
        faces.append([l0, l1, stride + l1]); faces.append([l0, stride + l1, stride + l0])
        r0, r1 = l0 + nx - 1, l1 + nx - 1
        faces.append([r0, stride + r1, r1]); faces.append([r0, stride + r0, stride + r1])

    mesh = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float32), faces=np.array(faces, dtype=np.int64), process=True)
    mesh.fix_normals()
    return mesh


def _part_shield_board() -> trimesh.Trimesh:
    return _curved_shield_grid(w=0.72, h=0.92, thick=0.042, curve_z=0.14)


def _part_shield_rim() -> trimesh.Trimesh:
    """Hollow curved heater-shield border frame so both front & back of wooden board stay visible."""
    # Heater-shield outer perimeter (CCW in X-Y)
    outer_pts = [
        (-0.38, 0.48), (-0.19, 0.48), (0.0, 0.48), (0.19, 0.48), (0.38, 0.48),
        (0.38, 0.28), (0.38, 0.08), (0.33, -0.12), (0.23, -0.29), (0.11, -0.41),
        (0.0, -0.49),
        (-0.11, -0.41), (-0.23, -0.29), (-0.33, -0.12), (-0.38, 0.08), (-0.38, 0.28),
    ]
    n = len(outer_pts)
    hz = 0.030  # slightly thicker than board (0.042 -> +/-0.021) so rim frames both sides
    verts, faces = [], []
    for ox, oy in outer_pts:
        ix, iy = ox * 0.87, oy * 0.89
        zo = -0.14 * (ox / 0.39) ** 2
        zi = -0.14 * (ix / 0.39) ** 2
        verts.extend([
            [ix, iy, zi + hz],  # 0 front-inner
            [ox, oy, zo + hz],  # 1 front-outer
            [ox, oy, zo - hz],  # 2 back-outer
            [ix, iy, zi - hz],  # 3 back-inner
        ])
    for i in range(n):
        j = (i + 1) % n
        a, b = i * 4, j * 4
        for k in range(4):
            kn = (k + 1) % 4
            faces.append([a + k, a + kn, b + kn])
            faces.append([a + k, b + kn, b + k])
    mesh = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float32), faces=np.array(faces, dtype=np.int64), process=True)
    mesh.fix_normals()
    return mesh


def _part_shield_boss() -> trimesh.Trimesh:
    m = _lathe_profile([
        (0.145, 0.0), (0.135, 0.025), (0.105, 0.065), (0.055, 0.095), (0.0, 0.105)
    ], sections=32)
    # Rotate from +Y axis to +Z axis and seat into curved board
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [1, 0, 0]))
    m.apply_translation([0.0, 0.02, 0.01])
    return m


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
    m = _beveled_box([1.04, 0.48, 0.64], bevel=0.025)
    m.apply_translation([0.0, -0.14, 0.0])
    return m


def _part_chest_lid() -> trimesh.Trimesh:
    # 32-segment half-cylinder arch extruded along X, sitting cleanly on y=0.095
    angles = np.linspace(0.0, np.pi, 17)
    profile = [(0.315 * float(np.cos(a)), 0.315 * float(np.sin(a))) for a in angles]
    m = _extrude_2d_profile(profile, depth=1.02)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [0, 1, 0]))
    m.apply_translation([0.0, 0.095, 0.0])
    return m


def _part_chest_bands() -> trimesh.Trimesh:
    b1 = _beveled_box([0.09, 0.52, 0.67], bevel=0.012)
    b1.apply_translation([-0.35, -0.12, 0.0])
    b2 = b1.copy()
    b2.apply_translation([0.70, 0.0, 0.0])
    return trimesh.util.concatenate([b1, b2])


def _part_chest_lock() -> trimesh.Trimesh:
    m = _beveled_box([0.14, 0.18, 0.07], bevel=0.014)
    m.apply_translation([0.0, 0.08, 0.33])
    return m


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
    return _beveled_box([0.86, 0.86, 0.86], bevel=0.025)


def _part_crate_braces() -> trimesh.Trimesh:
    parts = []
    for sx in (-0.41, 0.41):
        for sz in (-0.41, 0.41):
            p = _beveled_box([0.09, 0.90, 0.09], bevel=0.012)
            p.apply_translation([sx, 0.0, sz])
            parts.append(p)
    return trimesh.util.concatenate(parts)


def _part_pillar_base() -> trimesh.Trimesh:
    m = _beveled_box([0.78, 0.22, 0.78], bevel=0.028)
    m.apply_translation([0.0, -0.68, 0.0])
    return m


def _part_pillar_shaft() -> trimesh.Trimesh:
    # 32-segment classical entasis column overlapping base (-0.58) & capital (+0.58)
    return _lathe_profile([
        (0.0, -0.58), (0.30, -0.58), (0.28, -0.50), (0.26, -0.10), (0.25, 0.25), (0.23, 0.50), (0.27, 0.58), (0.0, 0.58)
    ], sections=32)


def _part_pillar_capital() -> trimesh.Trimesh:
    m = _beveled_box([0.78, 0.22, 0.78], bevel=0.028)
    m.apply_translation([0.0, 0.68, 0.0])
    return m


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
        "name": "Combat Dagger",
        "description": "Connected diamond blade, curved guard, 32-seg lathe grip & pommel",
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
        "name": "Heraldic Shield",
        "description": "Curved heater shield board, beveled rim, and 32-seg domed boss",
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
        "description": "Beveled chest body, arched lid, metal bands, and lock clasp",
        "parts": {
            "body": {"builder": _part_chest_body, "default_material": "wood", "uv_world_size": 0.65},
            "lid": {"builder": _part_chest_lid, "default_material": "wood", "uv_world_size": 0.65},
            "bands": {"builder": _part_chest_bands, "default_material": "steel", "uv_world_size": 0.45},
            "lock": {"builder": _part_chest_lock, "default_material": "steel", "uv_world_size": 0.35},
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
        "description": "Beveled crate panels and reinforced corner braces",
        "parts": {
            "panels": {"builder": _part_crate_panels, "default_material": "wood", "uv_world_size": 0.65},
            "braces": {"builder": _part_crate_braces, "default_material": "steel", "uv_world_size": 0.50},
        },
    },
    "pillar": {
        "name": "Dungeon Pillar",
        "description": "Beveled pedestal base, 32-seg entasis shaft, and capital",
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
    "lid": "lid", "top": "lid", "bands": "bands", "straps": "bands", "lock": "lock", "clasp": "lock",
    "staves": "staves", "hoops": "hoops", "panels": "panels", "braces": "braces",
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
