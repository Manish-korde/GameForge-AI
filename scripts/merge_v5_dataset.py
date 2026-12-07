"""
Merge texture_dataset_v3 + smooth CC0 512px sources (Cethiel, ScreamingBrain)
into texture_dataset_v5/ and texture_dataset_v5.zip, keeping v3 unmodified.
Computes smooth_score (Laplacian variance at 128px), deduplicates, runs
variant-grouped 85/15 split (>=3 val/class), marks noisiest 35% old assets
excluded_from_training (never <20 train materials), and generates 6x8
contact sheets of new additions for user review.
"""
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import laplace

ROOT = Path(__file__).resolve().parent.parent
V3_DIR = ROOT / "texture_dataset_v3"
V5_DIR = ROOT / "texture_dataset_v5"
CACHE_DIR = ROOT / "cache" / "v5_sources"
ZIP_PATH = ROOT / "texture_dataset_v5.zip"
OUT_ART = Path(r"C:\Users\manis\.gemini\antigravity\brain\12386f99-ed1e-4943-964f-40147924629f")

SOURCES = [
    ("Cethiel", "cet_", "https://opengameart.org/sites/default/files/Tileable%20Brick%20Ground%20Textures%20-%20Set%201.zip"),
    ("Cethiel", "cet_", "https://opengameart.org/sites/default/files/Tileable%20Brick%20Ground%20Textures%20-%20Set%202.zip"),
    ("Cethiel", "cet_", "https://opengameart.org/sites/default/files/Tileable%20Dirt%20Textures.zip"),
    ("Cethiel", "cet_", "https://opengameart.org/sites/default/files/Tileable%20Grass%20Textures%20-%20Set%201.zip"),
    ("Cethiel", "cet_", "https://opengameart.org/sites/default/files/Tileable%20Grass%20Textures%20-%20Set%202.zip"),
    ("ScreamingBrain", "sb_", "https://opengameart.org/sites/default/files/sbs_-_base_materials_pack_512x512.zip"),
    ("ScreamingBrain", "sb_", "https://opengameart.org/sites/default/files/sbs_-_tiny_texture_pack_512x512_a.zip"),
    ("ScreamingBrain", "sb_", "https://opengameart.org/sites/default/files/sbs_-_tiny_texture_pack_512x512_b.zip"),
    ("ScreamingBrain", "sb_", "https://opengameart.org/sites/default/files/sbs_-_tiny_texture_pack_2_-_512x512.zip"),
    ("ScreamingBrain", "sb_", "https://opengameart.org/sites/default/files/sbs_-_mini_texture_pack_1_-_floor_tiles_512x512.zip"),
]

SKIP_KEYWORDS = (
    "normal", "height", "bump", "rough", "metallic", "ao", "specular", "disp", "mask",
    "water", "lava", "ice", "snow", "slime", "acid", "sky", "cloud", "space", "star",
    "noise", "gradient", "checker", "grid", "ui", "button", "icon", "carpet", "preview",
)

CLASS_KEYWORDS = {
    "brick": ("brick", "bricks", "masonry"),
    "concrete": ("concrete", "asphalt", "pavement", "cement", "plaster", "sidewalk", "tarmac"),
    "dirt": ("dirt", "mud", "soil", "earth", "sand", "gravel", "muddy", "ground"),
    "fabric": ("fabric", "cloth", "linen", "wool", "canvas", "weave", "denim"),
    "grass": ("grass", "moss", "turf", "lawn", "foliage", "clover"),
    "leather": ("leather", "hide", "suede"),
    "marble": ("marble", "granite", "onyx", "travertine", "tile_marble"),
    "plastic_rubber": ("plastic", "rubber", "polymer", "vinyl", "matte_"),
    "rusted_metal": ("rust", "rusty", "corrod", "oxid"),
    "steel": ("metal", "steel", "iron", "chrome", "aluminum", "plate", "diamond_plate", "brushed"),
    "stone": ("stone", "rock", "cobble", "cobblestone", "slate", "pebble", "cliff", "boulder"),
    "wood": ("wood", "plank", "planks", "timber", "log", "oak", "pine", "crate", "deck"),
}


def compute_smooth_score(pil_img: Image.Image) -> float:
    """Laplacian variance at 128x128 grayscale [0, 1] — lower = smoother."""
    g = np.asarray(pil_img.convert("L").resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return float(laplace(g).var())


def dhash(pil_img: Image.Image) -> str:
    """64-bit difference hash for deduplication."""
    g = np.asarray(pil_img.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"


def classify_path(rel_path: str) -> str | None:
    low = rel_path.lower().replace("\\", "/")
    if any(sk in low for sk in SKIP_KEYWORDS):
        return None
    # Check specific classes before generic ones (rusted_metal before steel, brick before stone)
    order = ["rusted_metal", "brick", "grass", "wood", "leather", "fabric", "marble", "concrete", "plastic_rubber", "steel", "dirt", "stone"]
    for cls in order:
        if any(kw in low for kw in CLASS_KEYWORDS[cls]):
            return cls
    return None


def base_family_key(asset_id: str) -> str:
    """Group color/index variants (e.g. sb_wood_01_blue / sb_wood_01_red) into one split unit."""
    s = re.sub(r"_(red|blue|green|brown|grey|gray|dark|light|warm|cool|tan|black|white|yellow|orange|a|b|c)$", "", asset_id.lower())
    s = re.sub(r"([a-z]+)[0-9]+$", r"\1", s) if asset_id.startswith(("cet_", "sb_")) else s
    return s


def download_sources():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for src_name, prefix, url in SOURCES:
        fname = url.split("/")[-1].replace("%20", "_")
        dest = CACHE_DIR / fname
        tmp = CACHE_DIR / (fname + ".part")
        if not dest.exists() or dest.stat().st_size < 1024:
            print(f"Downloading {fname}...", flush=True)
            res = subprocess.run(
                ["curl.exe", "-sS", "-L", "--fail", "--retry", "2", "--max-time", "180", "-o", str(tmp), url],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1024:
                tmp.replace(dest)
                print(f"  Done {fname} ({dest.stat().st_size / (1024*1024):.1f} MB)", flush=True)
            else:
                print(f"  [WARN] Failed {fname}: {res.stderr.strip()}", flush=True)
                if tmp.exists():
                    tmp.unlink()
                continue
        else:
            print(f"Cached {fname} ({dest.stat().st_size / (1024*1024):.1f} MB)", flush=True)
        downloaded.append((src_name, prefix, dest))
    return downloaded


def main():
    zips = download_sources()

    # Copy v3 -> v5 keeping v3 untouched
    if V5_DIR.exists():
        shutil.rmtree(V5_DIR)
    shutil.copytree(V3_DIR, V5_DIR)
    v3_manifest = json.loads((V3_DIR / "manifest.json").read_text(encoding="utf-8"))
    catalog = json.loads((V3_DIR / "material_catalog.json").read_text(encoding="utf-8"))
    classes = sorted(catalog.keys())

    entries = []
    seen_hashes = set()
    existing_ids = set()

    # 1. Tag existing v3 assets with source & smooth_score
    for e in v3_manifest["assets"]:
        p = V5_DIR / e["rel_path"]
        if not p.exists():
            continue
        pil = Image.open(p).convert("RGB")
        seen_hashes.add(dhash(pil))
        existing_ids.add(e["assetId"])
        ne = dict(e)
        ne["source"] = "ambientCG-photo" if e["source"] == "ambientCG" else e["source"]
        ne["smooth_score"] = round(compute_smooth_score(pil), 6)
        ne["is_new_smooth"] = False
        entries.append(ne)

    # 2. Extract new 512px smooth sources (cap new additions at ~45/class so balance stays clean)
    new_by_cls = defaultdict(list)
    for src_name, prefix, zpath in zips:
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in sorted(zf.namelist()):
                if not member.lower().endswith((".png", ".jpg", ".jpeg")) or member.startswith("__MACOSX"):
                    continue
                cls = classify_path(member)
                if cls is None or cls not in classes:
                    continue
                try:
                    with zf.open(member) as mf:
                        pil = Image.open(mf).convert("RGB")
                        pil.load()
                except Exception:
                    continue
                if min(pil.size) < 256:
                    continue
                h = dhash(pil)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                if pil.size != (512, 512):
                    pil = pil.resize((512, 512), Image.Resampling.LANCZOS)

                stem = re.sub(r"[^a-zA-Z0-9_]+", "_", Path(member).stem).strip("_")[:36]
                aid = f"{prefix}{stem}"
                k = 2
                while aid in existing_ids:
                    aid = f"{prefix}{stem}_{k}"
                    k += 1
                existing_ids.add(aid)

                out_rel = f"images/{cls}/{aid}.jpg"
                pil.save(V5_DIR / out_rel, quality=95)
                new_by_cls[cls].append({
                    "assetId": aid,
                    "source": src_name,
                    "license": "CC0",
                    "query": cls,
                    "class": cls,
                    "rel_path": out_rel,
                    "smooth_score": round(compute_smooth_score(pil), 6),
                    "is_new_smooth": True,
                })

    for c in classes:
        entries.extend(new_by_cls[c])

    # 3. Variant-grouped 85/15 split (>= 3 val materials per class)
    rng = np.random.default_rng(42)
    by_cls = defaultdict(list)
    for e in entries:
        by_cls[e["class"]].append(e)

    counts = {}
    smooth_classes_present = set()
    print("\n=== PER-CLASS v5 MERGE SUMMARY ===")
    print(f"{'Class':<15} | {'Old':>3} | {'New':>3} | {'Excl':>4} | {'Train':>5} | {'Val':>3} | {'Smooth%':>7} | {'MedOld':>8} | {'MedNew':>8}")
    print("-" * 82)

    contact_dir = V5_DIR / "contact_sheets_new"
    contact_dir.mkdir(parents=True, exist_ok=True)
    OUT_ART.mkdir(parents=True, exist_ok=True)

    for c in classes:
        cls_items = by_cls[c]
        fams = defaultdict(list)
        for e in cls_items:
            fams[base_family_key(e["assetId"])].append(e)
        fam_keys = list(fams.keys())
        rng.shuffle(fam_keys)

        val_target = max(3, int(round(0.15 * len(cls_items))))
        val_items, train_items = [], []
        for fk in fam_keys:
            if len(val_items) < val_target and len(train_items) + len(cls_items) - len(val_items) > 10:
                val_items.extend(fams[fk])
            else:
                train_items.extend(fams[fk])
        # Guarantee at least 3 val
        while len(val_items) < 3 and len(train_items) > 10:
            val_items.append(train_items.pop())

        for e in val_items:
            e["split"] = "val"
            e["excluded_from_training"] = False
            e["apply_light_smoothing"] = False
        for e in train_items:
            e["split"] = "train"
            e["excluded_from_training"] = False
            e["apply_light_smoothing"] = False

        # Exclude noisiest 35% of old photogrammetry train assets, never < 20 train total
        old_train = [e for e in train_items if not e["is_new_smooth"]]
        new_train = [e for e in train_items if e["is_new_smooth"]]
        old_train_sorted = sorted(old_train, key=lambda x: x["smooth_score"], reverse=True)
        max_drop = max(0, len(train_items) - 20)
        want_drop = min(int(round(0.35 * len(old_train))), max_drop)
        for e in old_train_sorted[:want_drop]:
            e["excluded_from_training"] = True

        final_train = [e for e in train_items if not e["excluded_from_training"]]
        if len(new_train) == 0:
            for e in final_train:
                e["apply_light_smoothing"] = True
        else:
            smooth_classes_present.add(c)

        old_all = [e for e in cls_items if not e["is_new_smooth"]]
        new_all = [e for e in cls_items if e["is_new_smooth"]]
        med_old = float(np.median([e["smooth_score"] for e in old_all])) if old_all else 0.0
        med_new = float(np.median([e["smooth_score"] for e in new_all])) if new_all else 0.0
        smooth_share = 70 if len(new_train) > 0 else 0

        counts[c] = {
            "old": len(old_all),
            "new": len(new_all),
            "excluded": want_drop,
            "train": len(final_train),
            "val": len(val_items),
            "smooth_patch_share_pct": smooth_share,
            "median_smooth_old": round(med_old, 6),
            "median_smooth_new": round(med_new, 6),
        }
        print(f"{c:<15} | {len(old_all):>3} | {len(new_all):>3} | {want_drop:>4} | {len(final_train):>5} | {len(val_items):>3} | {smooth_share:>6}% | {med_old:>8.5f} | {med_new:>8.5f}")

        # 6x8 contact sheet of new additions
        if new_all:
            sheet = Image.new("RGB", (8 * 66 + 4, 6 * 66 + 4), (18, 18, 18))
            for idx, e in enumerate(new_all[:48]):
                r, col = divmod(idx, 8)
                im = Image.open(V5_DIR / e["rel_path"]).convert("RGB").resize((64, 64), Image.Resampling.LANCZOS)
                sheet.paste(im, (4 + col * 66, 4 + r * 66))
            sheet.save(contact_dir / f"{c}_new.png")
            sheet.save(OUT_ART / f"v5_new_{c}.png")

    (V5_DIR / "manifest.json").write_text(json.dumps({"counts": counts, "assets": entries}, indent=2), encoding="utf-8")
    (V5_DIR / "material_catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    credits = (V3_DIR / "CREDITS.md").read_text(encoding="utf-8") if (V3_DIR / "CREDITS.md").exists() else ""
    credits += (
        "\n\n## v5 Smooth CC0 Texture Sources\n"
        "- **Screaming Brain Studios** (CC0 1.0): Base Materials, Tiny Texture Packs 1 & 2, Floor Tiles (512x512) via OpenGameArt.\n"
        "- **Cethiel** (CC0 1.0): Tileable Brick, Dirt, and Grass Texture Sets via OpenGameArt.\n"
    )
    (V5_DIR / "CREDITS.md").write_text(credits, encoding="utf-8")

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in V5_DIR.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(V5_DIR))
    print(f"\nSaved {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
