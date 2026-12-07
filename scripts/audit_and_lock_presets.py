"""
1. Report-only audit of steel, dirt, plastic_rubber training assets.
2. Tighten pixel-fraction gates (steel, dirt, plastic_rubber, fabric) + tile_world_size_m.
3. Re-run 128-seed sheets for steel, dirt, plastic_rubber.
4. Lock user-chosen presets (checking each) + regenerate other 9 classes.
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
MODEL_DIR = ROOT / "models" / "6_Texture_cDCGAN_v1"
OUT_DIR = Path(r"C:\Users\manis\.gemini\antigravity\brain\12386f99-ed1e-4943-964f-40147924629f")
PHOTO_DIR = ROOT / "outputs" / "v4_proof_photos"
PHOTO_DIR.mkdir(parents=True, exist_ok=True)


def gen_raw(gen, ci: int, seed: int, sigma: float = 0.85) -> Image.Image:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn((1, tcs.LATENT_DIM), generator=rng) * sigma
    y = torch.tensor([ci], dtype=torch.long)
    with torch.no_grad():
        out = gen(z, y)[0]
    arr = ((out.permute(1, 2, 0).numpy() * 0.5 + 0.5).clip(0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def main():
    manifest = json.loads((DATA_ROOT / "manifest.json").read_text(encoding="utf-8"))
    cfg = json.loads((MODEL_DIR / "texture_config.json").read_text(encoding="utf-8"))
    classes = cfg["classes"]

    # 1. Report-only asset audit for steel, dirt, plastic_rubber
    print("=== 1. REPORT-ONLY ASSET AUDIT (steel, dirt, plastic_rubber) ===")
    rng = np.random.default_rng(42)
    for target in ("steel", "dirt", "plastic_rubber"):
        flagged = []
        total_assets = 0
        for e in manifest["assets"]:
            if e["split"] != "train" or e["class"] != target:
                continue
            total_assets += 1
            pil = Image.open(DATA_ROOT / e["rel_path"]).convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
            arr = np.asarray(pil, dtype=np.uint8)
            high_w, high_o, high_b, high_n = 0, 0, 0, 0
            for _ in range(16):
                top, left = int(rng.integers(0, 65)), int(rng.integers(0, 65))
                st = tcs._patch_sanity_stats(arr[top:top + 64, left:left + 64])
                if st["frac_white"] > 0.50:
                    high_w += 1
                if st["frac_orange"] > 0.50:
                    high_o += 1
                if st["frac_black"] > 0.50:
                    high_b += 1
                if st["frac_navy"] > 0.30:
                    high_n += 1
            if target == "steel" and (high_w > 0 or high_o > 0):
                flagged.append((e["assetId"], f"white>50%:{high_w}/16, orange>50%:{high_o}/16"))
            elif target == "dirt" and high_b > 0:
                flagged.append((e["assetId"], f"black>50%:{high_b}/16"))
            elif target == "plastic_rubber" and high_n > 0:
                flagged.append((e["assetId"], f"navy>30%:{high_n}/16"))
        print(f"\n[{target}] flagged {len(flagged)}/{total_assets} train assets:")
        for aid, reason in flagged:
            print(f"  - {aid:<30} ({reason})")

    # 2. Tighten gates + raise tile_world_size_m for repetitive classes
    sg = cfg["sanity_gates"]
    sg["steel"].update({
        "max_frac_white": 0.05,
        "max_frac_orange": 0.02,
        "luma_min": 0.22,
        "luma_max": 0.72,
        "sat_max": 0.14,
    })
    sg["dirt"].update({
        "max_frac_black": 0.25,
        "luma_min": 0.18,
    })
    sg["plastic_rubber"].update({
        "max_frac_navy": 0.08,
        "luma_min": 0.10,
    })
    sg["fabric"].update({
        "luma_max": 0.65,
        "max_frac_white": 0.10,
        "sat_min": 0.16,
    })
    for c_big, new_tile in (("brick", 1.1), ("concrete", 1.2), ("dirt", 1.2), ("stone", 1.1), ("rusted_metal", 1.0), ("wood", 1.1)):
        if c_big in cfg.get("catalog", {}):
            cfg["catalog"][c_big]["tile_world_size_m"] = new_tile

    (MODEL_DIR / "texture_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tcs._raw_cfg_cache = None

    # 3. Re-run 128-seed sheets with tightened gates
    gen = tcs._load_generator()
    print("\n=== 2. TIGHTENED 128-SEED PASS COUNTS ===")
    for target in ("steel", "dirt", "plastic_rubber"):
        ci = classes.index(target)
        gate = sg[target]
        cols, rows, tile_w, tile_h = 16, 8, 64, 78
        sheet = Image.new("RGB", (cols * (tile_w + 4) + 4, rows * (tile_h + 4) + 4), (18, 18, 18))
        draw = ImageDraw.Draw(sheet)
        passed = 0
        for k in range(128):
            seed = 4000 + ci * 200 + k
            im = gen_raw(gen, ci, seed, sigma=0.85)
            st = tcs._patch_sanity_stats(np.asarray(im, dtype=np.uint8))
            ok = tcs._passes_sanity_gate(st, gate)
            if ok:
                passed += 1
            r, c = divmod(k, cols)
            x, y = 4 + c * (tile_w + 4), 4 + r * (tile_h + 4)
            sheet.paste(im, (x, y))
            draw.rectangle([x - 1, y - 1, x + 64, y + 64], outline=(40, 210, 90) if ok else (225, 60, 60), width=2)
            draw.text((x + 2, y + 65), str(seed), fill=(220, 220, 220) if ok else (180, 90, 90))
        sheet.save(OUT_DIR / f"{target}_128_seeds_tight.png")
        sheet.save(PHOTO_DIR / f"{target}_128_seeds_tight.png")
        print(f"  {target:<15} passed={passed}/128")

    # 4. Lock user presets (check each!) + regenerate other 9 classes
    locked = {
        "steel": [5806, 5809, 5826, 5834, 5871, 5866],
        "dirt": [4402, 4413, 4426, 4439, 4420, 4405],
        "plastic_rubber": [5401, 5403, 5405, 5408, 5436, 5442],
    }
    print("\n=== 3. LOCKED PRESET CHECKS & OTHER 9 CLASSES ===")
    presets = {}
    canvas = Image.new("RGB", (6 * 66 + 4, len(classes) * 66 + 4), (18, 18, 18))
    for ci, c in enumerate(classes):
        if c in locked:
            chosen_seeds = []
            for s in locked[c]:
                im = gen_raw(gen, ci, s, sigma=0.85)
                st = tcs._patch_sanity_stats(np.asarray(im, dtype=np.uint8))
                ok = tcs._passes_sanity_gate(st, sg[c])
                chosen_seeds.append((s, im, ok))
                if not ok:
                    print(f"  [WARN] locked {c} seed {s} failed tightened gate: {st}")
            presets[c] = [x[0] for x in chosen_seeds]
            for vi, (_, im, _) in enumerate(chosen_seeds):
                canvas.paste(im, (4 + vi * 66, 4 + ci * 66))
            print(f"  {c:<15} LOCKED={presets[c]}")
        else:
            pool = []
            for s in range(1000 + ci * 200, 1000 + ci * 200 + 120):
                im, meta = tcs.generate_material_texture_with_meta(c, seed=s)
                if not meta["gate_fallback"]:
                    pool.append((meta["candidate_score"], s, im, np.asarray(im, dtype=np.float32).reshape(-1) / 255.0))
            if len(pool) < 6:
                for s in range(6000 + ci * 200, 6000 + ci * 200 + 80):
                    im, meta = tcs.generate_material_texture_with_meta(c, seed=s)
                    pool.append((meta["candidate_score"], s, im, np.asarray(im, dtype=np.float32).reshape(-1) / 255.0))
                    if len(pool) >= 12:
                        break
            pool.sort(key=lambda x: x[0], reverse=True)
            pool = pool[:24]
            chosen = [0]
            while len(chosen) < 6 and len(chosen) < len(pool):
                bi = max((i for i in range(len(pool)) if i not in chosen),
                         key=lambda i: min(float(np.linalg.norm(pool[i][3] - pool[j][3])) for j in chosen))
                chosen.append(bi)
            presets[c] = [pool[i][1] for i in chosen]
            for vi, idx in enumerate(chosen):
                canvas.paste(pool[idx][2], (4 + vi * 66, 4 + ci * 66))
            print(f"  {c:<15} REGEN ={presets[c]}")

    (MODEL_DIR / "texture_presets.json").write_text(json.dumps(presets, indent=2), encoding="utf-8")
    canvas.save(OUT_DIR / "curated_12x6_final.png")
    canvas.save(PHOTO_DIR / "curated_12x6_final.png")
    print("\nSaved curated_12x6_final.png and updated texture_presets.json!")


if __name__ == "__main__":
    main()
