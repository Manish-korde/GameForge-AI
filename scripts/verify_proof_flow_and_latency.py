"""
Proof flow verification, .glb per-part material check, latency benchmark,
and software-rasterized 3D preview screenshots for sword, shield, and chest.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import texture_cgan_service as tcs
import mesh_3d_service as m3d

OUT_DIR = Path(r"C:\Users\manis\.gemini\antigravity\brain\12386f99-ed1e-4943-964f-40147924629f")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def render_glb_preview(glb_path: Path, out_png: Path, size: int = 384):
    """Lightweight CPU software z-buffer rasterizer for trimesh Scene (.glb) with UV textures."""
    scene = trimesh.load(str(glb_path))
    # Rotate for a clean 3/4 view
    rx = trimesh.transformations.rotation_matrix(np.radians(-22), [1, 0, 0])
    ry = trimesh.transformations.rotation_matrix(np.radians(32), [0, 1, 0])
    rot = rx @ ry

    # Collect world bounds across geometries
    all_v = []
    for geom in scene.geometry.values():
        v = trimesh.transform_points(geom.vertices, rot)
        all_v.append(v)
    cat_v = np.vstack(all_v)
    vmin, vmax = cat_v.min(axis=0), cat_v.max(axis=0)
    center = 0.5 * (vmin + vmax)
    scale = 0.78 * size / max(float((vmax - vmin).max()), 1e-4)

    img = np.full((size, size, 3), 24, dtype=np.uint8)
    zbuf = np.full((size, size), -1e9, dtype=np.float32)
    light = np.array([0.4, 0.5, 0.76], dtype=np.float32)
    light /= np.linalg.norm(light)

    for geom in scene.geometry.values():
        v = (trimesh.transform_points(geom.vertices, rot) - center) * scale
        px = v[:, 0] + size * 0.5
        py = -v[:, 2] + size * 0.5
        pz = v[:, 1]

        uvs = getattr(geom.visual, "uv", None)
        mat = getattr(geom.visual, "material", None)
        tex = getattr(mat, "baseColorTexture", None) if mat is not None else None
        tex_arr = np.asarray(tex.convert("RGB"), dtype=np.float32) if tex is not None else None
        factor = getattr(mat, "baseColorFactor", None) if mat is not None else None
        if factor is not None:
            f_rgb = np.array(factor[:3], dtype=np.float32)
            if f_rgb.max() > 1.5:
                f_rgb = f_rgb / 255.0
        else:
            f_rgb = np.ones(3, dtype=np.float32)

        for face in geom.faces:
            i0, i1, i2 = face
            p0, p1, p2 = np.array([px[i0], py[i0], pz[i0]]), np.array([px[i1], py[i1], pz[i1]]), np.array([px[i2], py[i2], pz[i2]])
            nrm = np.cross(v[i1] - v[i0], v[i2] - v[i0])
            nl = np.linalg.norm(nrm)
            if nl < 1e-6:
                continue
            nrm /= nl
            shade = 0.35 + 0.65 * max(0.0, float(np.dot(nrm, light)))

            minx = max(0, int(np.floor(min(p0[0], p1[0], p2[0]))))
            maxx = min(size - 1, int(np.ceil(max(p0[0], p1[0], p2[0]))))
            miny = max(0, int(np.floor(min(p0[1], p1[1], p2[1]))))
            maxy = min(size - 1, int(np.ceil(max(p0[1], p1[1], p2[1]))))
            if minx > maxx or miny > maxy:
                continue

            denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
            if abs(denom) < 1e-6:
                continue

            xs = np.arange(minx, maxx + 1, dtype=np.float32)[None, :]
            ys = np.arange(miny, maxy + 1, dtype=np.float32)[:, None]
            w0 = ((p1[1] - p2[1]) * (xs - p2[0]) + (p2[0] - p1[0]) * (ys - p2[1])) / denom
            w1 = ((p2[1] - p0[1]) * (xs - p2[0]) + (p0[0] - p2[0]) * (ys - p2[1])) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
            if not np.any(inside):
                continue

            zs = w0 * p0[2] + w1 * p1[2] + w2 * p2[2]
            sub_z = zbuf[miny:maxy + 1, minx:maxx + 1]
            mask = inside & (zs > sub_z)
            if not np.any(mask):
                continue
            sub_z[mask] = zs[mask]

            if tex_arr is not None and uvs is not None:
                th, tw = tex_arr.shape[:2]
                uu = (w0 * uvs[i0, 0] + w1 * uvs[i1, 0] + w2 * uvs[i2, 0]) % 1.0
                vv = (1.0 - (w0 * uvs[i0, 1] + w1 * uvs[i1, 1] + w2 * uvs[i2, 1])) % 1.0
                tx = np.clip((uu[mask] * (tw - 1)).astype(np.int32), 0, tw - 1)
                ty = np.clip((vv[mask] * (th - 1)).astype(np.int32), 0, th - 1)
                cols = tex_arr[ty, tx] * f_rgb[None, :] * shade
            else:
                cols = np.full((int(mask.sum()), 3), 180.0 * shade, dtype=np.float32) * f_rgb[None, :]
            sub_img = img[miny:maxy + 1, minx:maxx + 1]
            sub_img[mask] = np.clip(cols, 0, 255).astype(np.uint8)

    Image.fromarray(img, mode="RGB").save(out_png)


def main():
    presets = tcs.load_texture_presets()

    # 1. Cold-start latency (generator & gate clf unloaded)
    tcs._generator = None
    tcs._gate_clf = None
    t0 = time.perf_counter()
    _, cold_meta = tcs.generate_material_texture_with_meta("steel", seed=presets["steel"][0])
    cold_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Proof Flow: Sword (blade steel, grip leather, guard steel, pommel steel)
    sword = m3d.build_part_prop_3d("sword", seed=1337)
    aid = sword["asset_id"]
    before_b64 = {p["part"]: p["albedo_b64"] for p in sword["parts"]}

    t1 = time.perf_counter()
    sword = m3d.retexture_prop_part(aid, "blade", "steel", seed=presets["steel"][0])
    preset_ms = (time.perf_counter() - t1) * 1000.0

    after_blade = {p["part"]: p["albedo_b64"] for p in sword["parts"]}
    unchanged_after_blade = [k for k in before_b64 if k != "blade" and before_b64[k] == after_blade[k]]
    assert len(unchanged_after_blade) == 3, "Other parts mutated when retexturing blade!"

    t2 = time.perf_counter()
    sword = m3d.retexture_prop_part(aid, "grip", "leather", seed=98765)
    gated_random_ms = (time.perf_counter() - t2) * 1000.0

    sword = m3d.retexture_prop_part(aid, "guard", "steel", seed=presets["steel"][1])
    sword = m3d.retexture_prop_part(aid, "pommel", "steel", seed=presets["steel"][2])

    sword_glb = ROOT / "backend" / "generated_3d" / f"{aid}.glb"
    s_scene = trimesh.load(str(sword_glb))
    sword_mats = {k: getattr(g.visual.material, "name", None) for k, g in s_scene.geometry.items()}
    render_glb_preview(sword_glb, OUT_DIR / "proof_sword.png")

    # 3. Proof Flow: Shield (rim steel + board wood)
    shield = m3d.build_part_prop_3d("shield", seed=2025)
    sh_id = shield["asset_id"]
    shield = m3d.retexture_prop_part(sh_id, "rim", "steel", seed=presets["steel"][0])
    shield = m3d.retexture_prop_part(sh_id, "board", "wood", seed=presets["wood"][0])
    shield_glb = ROOT / "backend" / "generated_3d" / f"{sh_id}.glb"
    sh_scene = trimesh.load(str(shield_glb))
    shield_mats = {k: getattr(g.visual.material, "name", None) for k, g in sh_scene.geometry.items()}
    render_glb_preview(shield_glb, OUT_DIR / "proof_shield.png")

    # 4. Proof Flow: Chest (bands steel, body/lid wood)
    chest = m3d.build_part_prop_3d("chest", seed=3035)
    ch_id = chest["asset_id"]
    chest = m3d.retexture_prop_part(ch_id, "bands", "steel", seed=presets["steel"][0])
    chest_glb = ROOT / "backend" / "generated_3d" / f"{ch_id}.glb"
    ch_scene = trimesh.load(str(chest_glb))
    chest_mats = {k: getattr(g.visual.material, "name", None) for k, g in ch_scene.geometry.items()}
    render_glb_preview(chest_glb, OUT_DIR / "proof_chest.png")

    print("=== LATENCY ===")
    print(f"Cold start (first gated texture): {cold_ms:.1f} ms")
    print(f"texture_part (curated preset):    {preset_ms:.1f} ms")
    print(f"texture_part (gated random):      {gated_random_ms:.1f} ms")
    print("\n=== PROOF FLOW GLB MATERIALS ===")
    print("Sword unchanged non-selected parts:", unchanged_after_blade)
    print("Sword GLB geometry->material:", sword_mats)
    print("Shield GLB geometry->material:", shield_mats)
    print("Chest GLB geometry->material:", chest_mats)


if __name__ == "__main__":
    main()
