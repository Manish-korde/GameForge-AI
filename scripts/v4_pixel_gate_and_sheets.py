"""
1. Same-seed v3 vs v4 comparison sheet + v4 3x3 tiling (2 seeds/class).
2. Pixel-fraction gate calibration from REAL clean v4 patches (steel, dirt, plastic_rubber).
3. 128-candidate contact sheets with seed labels for steel, dirt, plastic_rubber.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
import texture_cgan_service as tcs

DATA_ROOT = ROOT / "texture_dataset_v3"
V4_DIR = ROOT / "models" / "6_Texture_cDCGAN_v1"
V3_DIR = ROOT / "models" / "6_Texture_cDCGAN_v1_v3_backup"
OUT_DIR = Path(r"C:\Users\manis\.gemini\antigravity\brain\12386f99-ed1e-4943-964f-40147924629f")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDE_PREFIXES_BY_CLASS = {
    "grass": ("ph_patterned_concrete_pavers_03", "ph_thatch_roof_angled", "ph_rock_tile_floor_02", "ph_grass_concrete_pavement"),
    "wood": ("Bark", "Wallpaper", "Wicker"),
    "brick": ("PaintedPlaster",),
    "steel": ("PaintedMetal", "Fence", "Chainmail"),
}


def pixel_fraction_stats(arr_uint8: np.ndarray) -> dict:
    rgb = arr_uint8.astype(np.float32) / 255.0
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    hsv = np.asarray(Image.fromarray(arr_uint8, mode="RGB").convert("HSV"), dtype=np.float32)
    h_deg = (hsv[..., 0] / 255.0) * 360.0
    sat = hsv[..., 1] / 255.0

    frac_white = float((luma > 0.75).mean())
    frac_black = float((luma < 0.12).mean())
    frac_orange = float(((h_deg >= 0.0) & (h_deg <= 45.0) & (sat > 0.20)).mean())
    frac_navy = float(((h_deg >= 195.0) & (h_deg <= 255.0) & (sat > 0.18)).mean())

    # Local 8x8 contrast variance across the 64x64 patch
    blocks = luma.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64)
    local_var = float(blocks.std(axis=1).var())
    return {
        "frac_white": frac_white,
        "frac_black": frac_black,
        "frac_orange": frac_orange,
        "frac_navy": frac_navy,
        "local_contrast_var": local_var,
    }


def load_gen(weights_path: Path, num_classes: int):
    g = tcs.TextureGenerator(num_classes=num_classes)
    g.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    g.eval()
    return g


def gen_one(gen, ci: int, seed: int, sigma: float = 0.85) -> Image.Image:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn((1, tcs.LATENT_DIM), generator=rng) * sigma
    y = torch.tensor([ci], dtype=torch.long)
    with torch.no_grad():
        out = gen(z, y)[0]
    arr = ((out.permute(1, 2, 0).numpy() * 0.5 + 0.5).clip(0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def main():
    cfg = json.loads((V4_DIR / "texture_config.json").read_text(encoding="utf-8"))
    classes = cfg["classes"]
    g_v4 = load_gen(V4_DIR / "texture_cgenerator_ema.pt", len(classes))
    g_v3 = load_gen(V3_DIR / "texture_cgenerator_ema.pt", len(classes))

    # 1. Same-seed v3 vs v4 comparison (12 rows x 6 cols: 3 v3 | 3 v4)
    comp = Image.new("RGB", (6 * 66 + 14, len(classes) * 66 + 4), (18, 18, 18))
    draw_c = ImageDraw.Draw(comp)
    for ci, c in enumerate(classes):
        for k in range(3):
            s = 200 + ci * 10 + k
            comp.paste(gen_one(g_v3, ci, s), (4 + k * 66, 4 + ci * 66))
            comp.paste(gen_one(g_v4, ci, s), (14 + (k + 3) * 66, 4 + ci * 66))
    draw_c.line([(4 + 3 * 66 + 3, 0), (4 + 3 * 66 + 3, comp.height)], fill=(250, 204, 21), width=2)
    comp.save(OUT_DIR / "v3_vs_v4_comparison.png")

    # 2. v4 3x3 tiling (2 seeds per class -> 12 rows x 2 cols of 192x192)
    tile_canvas = Image.new("RGB", (2 * 196 + 8, len(classes) * 196 + 4), (18, 18, 18))
    for ci, c in enumerate(classes):
        for k in range(2):
            im = gen_one(g_v4, ci, 300 + ci * 10 + k)
            arr = np.asarray(im)
            tiled = Image.fromarray(np.tile(arr, (3, 3, 1)), mode="RGB")
            tile_canvas.paste(tiled, (4 + k * 198, 4 + ci * 196))
    tile_canvas.save(OUT_DIR / "v4_tiling_3x3_2seeds.png")
    print("Saved v3_vs_v4_comparison.png and v4_tiling_3x3_2seeds.png")

    # 3. Compute pixel-fraction percentiles from REAL clean v4 training patches
    manifest = json.loads((DATA_ROOT / "manifest.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(42)
    real_px = {"steel": [], "dirt": [], "plastic_rubber": []}
    for entry in manifest["assets"]:
        c = entry["class"]
        if entry["split"] != "train" or c not in real_px:
            continue
        aid = entry["assetId"]
        if any(aid.startswith(p) for p in EXCLUDE_PREFIXES_BY_CLASS.get(c, ())):
            continue
        pil = Image.open(DATA_ROOT / entry["rel_path"]).convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
        if c == "steel":
            hsv = np.asarray(pil.convert("HSV").resize((64, 64)), dtype=np.float32)
            if (hsv[..., 1].mean() / 255.0) > 0.22:
                continue
        arr = np.asarray(pil, dtype=np.uint8)
        for _ in range(20):
            top = int(rng.integers(0, 65))
            left = int(rng.integers(0, 65))
            real_px[c].append(pixel_fraction_stats(arr[top:top + 64, left:left + 64]))

    sg = cfg["sanity_gates"]
    # Steel pixel-fraction gate
    st_w = [s["frac_white"] for s in real_px["steel"]]
    st_o = [s["frac_orange"] for s in real_px["steel"]]
    st_v = [s["local_contrast_var"] for s in real_px["steel"]]
    sg["steel"].update({
        "max_frac_white": round(float(np.percentile(st_w, 95)), 4),
        "max_frac_orange": round(float(np.percentile(st_o, 95)), 4),
        "local_var_min": round(float(np.percentile(st_v, 5)), 6),
        "local_var_max": round(float(np.percentile(st_v, 95)), 6),
    })
    # Dirt pixel-fraction gate
    dt_b = [s["frac_black"] for s in real_px["dirt"]]
    sg["dirt"].update({
        "max_frac_black": round(float(np.percentile(dt_b, 95)), 4),
    })
    # Plastic/rubber pixel-fraction gate
    pr_n = [s["frac_navy"] for s in real_px["plastic_rubber"]]
    sg["plastic_rubber"].update({
        "max_frac_navy": round(min(float(np.percentile(pr_n, 95)), 0.15), 4),
    })

    (V4_DIR / "texture_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tcs._raw_cfg_cache = None
    print("Updated pixel-fraction gates:")
    for k in ("steel", "dirt", "plastic_rubber"):
        print(f"  {k:<15}", {kk: vv for kk, vv in sg[k].items() if "frac" in kk or "local_var" in kk})

    # 4. Generate 128 candidates for steel, dirt, plastic_rubber with seed labels
    presets = json.loads((V4_DIR / "texture_presets.json").read_text(encoding="utf-8"))
    for target_cls in ("steel", "dirt", "plastic_rubber"):
        ci = classes.index(target_cls)
        gate = sg[target_cls]
        cols, rows = 16, 8
        tile_w, tile_h = 64, 78
        sheet = Image.new("RGB", (cols * (tile_w + 4) + 4, rows * (tile_h + 4) + 4), (18, 18, 18))
        draw = ImageDraw.Draw(sheet)
        passing_vecs = []
        passed_cnt = 0
        for k in range(128):
            seed = 4000 + ci * 200 + k
            im = gen_one(g_v4, ci, seed, sigma=0.85)
            arr = np.asarray(im, dtype=np.uint8)
            px = pixel_fraction_stats(arr)
            st = tcs._patch_sanity_stats(arr)
            ok = tcs._passes_sanity_gate(st, gate)
            if ok and "max_frac_white" in gate and px["frac_white"] > gate["max_frac_white"]:
                ok = False
            if ok and "max_frac_orange" in gate and px["frac_orange"] > gate["max_frac_orange"]:
                ok = False
            if ok and "local_var_min" in gate and not (gate["local_var_min"] <= px["local_contrast_var"] <= gate["local_var_max"]):
                ok = False
            if ok and "max_frac_black" in gate and px["frac_black"] > gate["max_frac_black"]:
                ok = False
            if ok and "max_frac_navy" in gate and px["frac_navy"] > gate["max_frac_navy"]:
                ok = False
            if ok:
                passed_cnt += 1
                passing_vecs.append((seed, arr.astype(np.float32).reshape(-1) / 255.0))

            r, c = divmod(k, cols)
            x = 4 + c * (tile_w + 4)
            y = 4 + r * (tile_h + 4)
            sheet.paste(im, (x, y))
            border = (40, 210, 90) if ok else (225, 60, 60)
            draw.rectangle([x - 1, y - 1, x + 64, y + 64], outline=border, width=2)
            draw.text((x + 2, y + 65), str(seed), fill=(220, 220, 220) if ok else (180, 90, 90))

        sheet.save(OUT_DIR / f"{target_cls}_128_seeds.png")
        print(f"  {target_cls:<15} passed={passed_cnt}/128 -> saved {target_cls}_128_seeds.png")
        if len(passing_vecs) >= 6:
            chosen = [0]
            while len(chosen) < 6:
                bi = max((i for i in range(len(passing_vecs)) if i not in chosen),
                         key=lambda i: min(float(np.linalg.norm(passing_vecs[i][1] - passing_vecs[j][1])) for j in chosen))
                chosen.append(bi)
            presets[target_cls] = [passing_vecs[i][0] for i in chosen]

    (V4_DIR / "texture_presets.json").write_text(json.dumps(presets, indent=2), encoding="utf-8")
    print("Updated texture_presets.json for steel, dirt, plastic_rubber!")


if __name__ == "__main__":
    main()
