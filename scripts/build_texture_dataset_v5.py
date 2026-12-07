"""
Build texture_dataset_v5.zip for P5 (03d_Texture_cDCGAN_v5_Smooth.ipynb):
- Reads texture_dataset_v3 locally (no re-download).
- Removes audited off-class & outlier assets (steel: plain grey metal only,
  dropping noisiest/most saturated 25%; brick: real brick with mortar only;
  color outlier removal by saturation/luma).
- Applies 256x256 Lanczos + light Gaussian + edge-preserving bilateral filter
  to eliminate micro-noise / crumpled-foil chatter.
- Saves manifest.json, material_catalog.json, contact_sheets/*.png, and
  texture_dataset_v5.zip.
"""
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import laplace

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "texture_dataset_v3"
DST_DIR = ROOT / "texture_dataset_v5"
ZIP_PATH = ROOT / "texture_dataset_v5.zip"

EXCLUDE_PREFIXES_BY_CLASS = {
    "grass": ("ph_patterned_concrete_pavers_03", "ph_thatch_roof_angled", "ph_rock_tile_floor_02", "ph_grass_concrete_pavement"),
    "wood": ("Bark", "Wallpaper", "Wicker"),
    "brick": ("PaintedPlaster", "PaintedBricks"),
    "dirt": ("Smear", "Fingerprints", "SurfaceImperfections"),
    "steel": ("PaintedMetal", "Fence", "Chainmail"),
}


def bilateral_filter_np(img_f: np.ndarray, radius: int = 2, sigma_s: float = 2.0, sigma_r: float = 0.08) -> np.ndarray:
    """Fast vectorized edge-preserving bilateral filter on [0, 1] float32 HxWx3."""
    pad = radius
    padded = np.pad(img_f, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    h, w, _ = img_f.shape
    num = np.zeros_like(img_f)
    den = np.zeros((h, w, 1), dtype=np.float32)
    inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s)
    inv_2r2 = 1.0 / (2.0 * sigma_r * sigma_r)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ws = np.exp(-(dx * dx + dy * dy) * inv_2s2)
            nbr = padded[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
            diff = nbr - img_f
            wr = np.exp(-(diff * diff).sum(axis=2, keepdims=True) * inv_2r2)
            w_tot = ws * wr
            num += nbr * w_tot
            den += w_tot
    return np.clip(num / np.maximum(den, 1e-6), 0.0, 1.0)


def smooth_albedo(pil_img: Image.Image) -> Image.Image:
    im = pil_img.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    im = im.filter(ImageFilter.GaussianBlur(radius=0.6))
    arr = np.asarray(im, dtype=np.float32) / 255.0
    sm = bilateral_filter_np(arr, radius=2, sigma_s=2.0, sigma_r=0.08)
    return Image.fromarray((sm * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")


def image_metrics(pil_img: Image.Image) -> dict:
    rgb = np.asarray(pil_img, dtype=np.float32) / 255.0
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    hsv = np.asarray(pil_img.convert("HSV"), dtype=np.float32)
    sat = hsv[..., 1] / 255.0
    h_deg = (hsv[..., 0] / 255.0) * 360.0
    lap_var = float(laplace(luma).var())
    return {
        "luma": float(luma.mean()),
        "sat": float(sat.mean()),
        "frac_white": float((luma > 0.78).mean()),
        "frac_black": float((luma < 0.10).mean()),
        "frac_orange": float(((h_deg >= 0) & (h_deg <= 45) & (sat > 0.20)).mean()),
        "frac_navy": float(((h_deg >= 195) & (h_deg <= 255) & (sat > 0.18)).mean()),
        "lap_var": lap_var,
    }


def main():
    manifest = json.loads((SRC_DIR / "manifest.json").read_text(encoding="utf-8"))
    catalog = json.loads((SRC_DIR / "material_catalog.json").read_text(encoding="utf-8"))

    by_class = defaultdict(list)
    for entry in manifest["assets"]:
        c = entry["class"]
        aid = entry["assetId"]
        if any(aid.startswith(p) for p in EXCLUDE_PREFIXES_BY_CLASS.get(c, ())):
            continue
        src_path = SRC_DIR / entry["rel_path"]
        if not src_path.exists():
            continue
        pil = Image.open(src_path).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
        m = image_metrics(pil)
        # Hard per-class quality filters
        if c == "steel" and (m["sat"] > 0.14 or m["frac_white"] > 0.35 or m["frac_orange"] > 0.08):
            continue
        if c == "brick" and m["frac_white"] > 0.35:
            continue
        if c == "dirt" and m["frac_black"] > 0.45:
            continue
        if c == "plastic_rubber" and m["frac_navy"] > 0.25:
            continue
        by_class[c].append((entry, pil, m))

    # Drop noisiest/most saturated top 25% of steel, and 5-95% sat outliers per class
    clean_entries = []
    if DST_DIR.exists():
        import shutil
        shutil.rmtree(DST_DIR)
    (DST_DIR / "images").mkdir(parents=True, exist_ok=True)
    (DST_DIR / "contact_sheets").mkdir(parents=True, exist_ok=True)

    counts = {}
    print("=== v5 CLEAN + SMOOTH DATASET COUNTS ===")
    for c in sorted(by_class.keys()):
        items = by_class[c]
        if c == "steel" and len(items) > 12:
            # Score by sat + lap_var rank, drop top 25% noisiest/most saturated
            lap_max = max(x[2]["lap_var"] for x in items) + 1e-8
            sat_max = max(x[2]["sat"] for x in items) + 1e-8
            items.sort(key=lambda x: (x[2]["sat"] / sat_max) + (x[2]["lap_var"] / lap_max))
            keep_n = max(12, int(len(items) * 0.75))
            items = items[:keep_n]
        elif len(items) >= 16:
            sats = [x[2]["sat"] for x in items]
            lo, hi = np.percentile(sats, 3), np.percentile(sats, 95)
            filtered = [x for x in items if lo <= x[2]["sat"] <= hi]
            if len(filtered) >= 12:
                items = filtered

        cls_dir = DST_DIR / "images" / c
        cls_dir.mkdir(parents=True, exist_ok=True)
        tr_n, va_n = 0, 0
        lap_vars = []
        sheet_imgs = []
        for entry, pil, _ in items:
            sm = smooth_albedo(pil)
            lap_vars.append(image_metrics(sm)["lap_var"])
            out_rel = f"images/{c}/{entry['assetId']}.jpg"
            sm.save(DST_DIR / out_rel, quality=95)
            new_e = dict(entry)
            new_e["rel_path"] = out_rel
            clean_entries.append(new_e)
            if entry["split"] == "train":
                tr_n += 1
            else:
                va_n += 1
            if len(sheet_imgs) < 24:
                sheet_imgs.append(sm.resize((96, 96), Image.Resampling.LANCZOS))

        # Ensure at least 2 val assets if filtering removed val
        if va_n == 0 and tr_n > 4:
            for e in reversed(clean_entries):
                if e["class"] == c and e["split"] == "train":
                    e["split"] = "val"
                    tr_n -= 1
                    va_n += 1
                    if va_n >= 2:
                        break

        counts[c] = {"total": tr_n + va_n, "train": tr_n, "val": va_n, "mean_lap_var": round(float(np.mean(lap_vars)), 6)}
        print(f"  {c:<15} total={tr_n+va_n:2d} (train={tr_n:2d}, val={va_n:2d}) | smooth_lap_var={counts[c]['mean_lap_var']:.6f}")

        # Save contact sheet
        cols, rows = 6, max(1, (len(sheet_imgs) + 5) // 6)
        sheet = Image.new("RGB", (cols * 100 + 4, rows * 100 + 4), (20, 20, 20))
        for idx, im in enumerate(sheet_imgs):
            r, col = divmod(idx, cols)
            sheet.paste(im, (4 + col * 100, 4 + r * 100))
        sheet.save(DST_DIR / "contact_sheets" / f"{c}.png")

    (DST_DIR / "manifest.json").write_text(json.dumps({"counts": counts, "assets": clean_entries}, indent=2), encoding="utf-8")
    (DST_DIR / "material_catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    if (SRC_DIR / "CREDITS.md").exists():
        (DST_DIR / "CREDITS.md").write_text((SRC_DIR / "CREDITS.md").read_text(encoding="utf-8"), encoding="utf-8")

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in DST_DIR.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(DST_DIR))
    print(f"\nSaved {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
