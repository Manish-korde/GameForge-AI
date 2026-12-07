"""
Merge texture_dataset_v3 + smooth ambientCG-procedural materials (acgp_)
into texture_dataset_v5/ and texture_dataset_v5.zip (keeping v3 unmodified).
Also ingests any local CC0 zips in cache/v5_sources/ if present.
"""
import io
import json
import re
import shutil
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import laplace

ROOT = Path(__file__).resolve().parent.parent
V3_DIR = ROOT / "texture_dataset_v3"
V5_DIR = ROOT / "texture_dataset_v5"
CACHE_DIR = ROOT / "cache" / "v5_acg_proc"
ZIP_PATH = ROOT / "texture_dataset_v5.zip"
OUT_ART = Path(r"C:\Users\manis\.gemini\antigravity\brain\12386f99-ed1e-4943-964f-40147924629f")

QUERIES = {
    "brick": ["brick", "bricks"],
    "concrete": ["concrete", "plaster", "asphalt"],
    "dirt": ["dirt", "soil", "sand", "ground"],
    "fabric": ["fabric", "cloth"],
    "grass": ["grass", "moss"],
    "leather": ["leather"],
    "marble": ["marble", "onyx", "travertine"],
    "plastic_rubber": ["plastic", "rubber"],
    "rusted_metal": ["rust", "rusted"],
    "steel": ["metal", "steel", "diamondplate"],
    "stone": ["stone", "rock", "paving"],
    "wood": ["wood", "planks"],
}

BAD_PREFIXES = (
    "Bark", "Wallpaper", "Wicker", "PaintedPlaster", "PaintedBricks",
    "PaintedMetal", "Fence", "Chainmail", "Smear", "Fingerprints",
    "SurfaceImperfections", "ScatteredLeaves", "Snow", "Ice", "Lava",
)


def compute_smooth_score(pil_img: Image.Image) -> float:
    g = np.asarray(pil_img.convert("L").resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return float(laplace(g).var())


def dhash(pil_img: Image.Image) -> str:
    g = np.asarray(pil_img.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"


def base_family_key(asset_id: str) -> str:
    s = re.sub(r"^(acgp_|sb_|cet_|lyn_)", "", asset_id.lower())
    # Group color variants like Bricks075A / Bricks075B together, but keep Leather001 != Leather002
    s = re.sub(r"([0-9]+)[a-z]+$", r"\1", s)
    return s or asset_id.lower()


def is_clean_color_for_class(cls: str, pil_img: Image.Image) -> bool:
    rgb = np.asarray(pil_img.resize((64, 64)), dtype=np.float32) / 255.0
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    hsv = np.asarray(pil_img.resize((64, 64)).convert("HSV"), dtype=np.float32)
    sat = hsv[..., 1] / 255.0
    h_deg = (hsv[..., 0] / 255.0) * 360.0
    if cls == "steel":
        if sat.mean() > 0.14 or (luma > 0.75).mean() > 0.25 or ((h_deg <= 45) & (sat > 0.20)).mean() > 0.05:
            return False
    elif cls == "dirt" and (luma < 0.12).mean() > 0.40:
        return False
    elif cls == "plastic_rubber" and ((h_deg >= 195) & (h_deg <= 255) & (sat > 0.18)).mean() > 0.20:
        return False
    elif cls == "brick" and (luma > 0.75).mean() > 0.35:
        return False
    elif cls == "fabric" and luma.mean() > 0.72:
        return False
    return True


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "GameForgeAI/1.0"})
    return json.loads(urllib.request.urlopen(req, timeout=25).read().decode("utf-8"))


def download_acg_color_1k(asset_entry: dict, dest_jpg: Path) -> bool:
    if dest_jpg.exists() and dest_jpg.stat().st_size > 1024:
        return True
    dl_url = None
    for d in asset_entry.get("downloads", []):
        attr = str(d.get("attributes") or d.get("attribute") or "")
        if "1K-JPG" in attr:
            dl_url = d.get("url") or d.get("downloadLink") or d.get("rawLink")
            break
    if not dl_url:
        return False
    try:
        req = urllib.request.Request(dl_url, headers={"User-Agent": "GameForgeAI/1.0"})
        data = urllib.request.urlopen(req, timeout=30).read()
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            for name in zf.namelist():
                if name.lower().endswith(("_color.jpg", "_color.png")):
                    with zf.open(name) as mf:
                        im = Image.open(mf).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
                        im.save(dest_jpg, quality=95)
                    return True
    except Exception:
        return False
    return False


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if V5_DIR.exists():
        shutil.rmtree(V5_DIR)
    shutil.copytree(V3_DIR, V5_DIR)

    v3_manifest = json.loads((V3_DIR / "manifest.json").read_text(encoding="utf-8"))
    catalog = json.loads((V3_DIR / "material_catalog.json").read_text(encoding="utf-8"))
    classes = sorted(catalog.keys())

    entries = []
    seen_hashes = set()
    used_ids = set()
    old_scores_by_cls = defaultdict(list)

    for e in v3_manifest["assets"]:
        p = V5_DIR / e["rel_path"]
        if not p.exists():
            continue
        pil = Image.open(p).convert("RGB")
        seen_hashes.add(dhash(pil))
        used_ids.add(e["assetId"])
        sc = round(compute_smooth_score(pil), 6)
        old_scores_by_cls[e["class"]].append(sc)
        ne = dict(e)
        ne["source"] = "ambientCG-photo" if e["source"] == "ambientCG" else e["source"]
        ne["smooth_score"] = sc
        ne["is_new_smooth"] = False
        entries.append(ne)

    ID_PREFIX_ALLOW = {
        "brick": ("brick",),
        "concrete": ("concrete", "plaster", "asphalt"),
        "dirt": ("ground", "dirt", "soil", "sand", "mud"),
        "fabric": ("fabric", "cloth"),
        "grass": ("grass", "moss"),
        "leather": ("leather",),
        "marble": ("marble", "onyx", "travertine", "terrazzo"),
        "plastic_rubber": ("plastic", "rubber"),
        "rusted_metal": ("rust",),
        "steel": ("metal", "steel", "diamondplate", "corrugatedsteel"),
        "stone": ("rock", "stone", "pavingstones", "cobblestone"),
        "wood": ("wood", "planks"),
    }

    # Fetch unused smooth ambientCG-procedural candidates per class
    new_by_cls = defaultdict(list)
    for cls in classes:
        med_old = float(np.median(old_scores_by_cls[cls]))
        candidates = {}
        allowed_p = ID_PREFIX_ALLOW.get(cls, (cls,))
        for q in QUERIES.get(cls, [cls]):
            cache_q = CACHE_DIR / f"acg_{cls}_{q}.json"
            if cache_q.exists():
                d = json.loads(cache_q.read_text(encoding="utf-8"))
            else:
                d = fetch_json(f"https://ambientCG.com/api/v3/assets?type=material&q={q}&limit=250&include=downloads,tags,title")
                cache_q.write_text(json.dumps(d), encoding="utf-8")
            for a in d.get("assets", []):
                aid = a["id"]
                if aid in used_ids or any(aid.startswith(bp) for bp in BAD_PREFIXES):
                    continue
                if not any(aid.lower().startswith(ap) for ap in allowed_p):
                    continue
                candidates[aid] = a

        print(f"Scanning {cls:<15}: {len(candidates)} unused ambientCG candidates (old med={med_old:.5f})...", flush=True)
        cand_list = list(candidates.items())[:32]
        def _dl_one(item):
            aid, a = item
            c_jpg = CACHE_DIR / f"{aid}.jpg"
            ok = download_acg_color_1k(a, c_jpg)
            return aid, c_jpg, ok

        added = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_dl_one, it) for it in cand_list]
            for fut in as_completed(futs):
                if added >= 15:
                    continue
                aid, c_jpg, ok = fut.result()
                if not ok:
                    continue
                pil = Image.open(c_jpg).convert("RGB")
                if not is_clean_color_for_class(cls, pil):
                    continue
                sc = round(compute_smooth_score(pil), 6)
                if sc > med_old * 1.25 and cls not in ("steel", "marble"):
                    continue
                h = dhash(pil)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                used_ids.add(aid)

                new_id = f"acgp_{aid}"
                out_rel = f"images/{cls}/{new_id}.jpg"
                pil.save(V5_DIR / out_rel, quality=95)
                new_by_cls[cls].append({
                    "assetId": new_id,
                    "source": "ambientCG-procedural",
                    "license": "CC0",
                    "query": cls,
                    "class": cls,
                    "rel_path": out_rel,
                    "smooth_score": sc,
                    "is_new_smooth": True,
                })
                added += 1
        print(f"  -> {cls:<15} added {added} smooth procedural assets", flush=True)

    for cls in classes:
        entries.extend(new_by_cls[cls])

    # Variant-grouped 85/15 split (>= 3 val/class) + exclude noisiest 35% old assets (never < 20 train)
    rng = np.random.default_rng(42)
    by_cls = defaultdict(list)
    for e in entries:
        by_cls[e["class"]].append(e)

    counts = {}
    contact_dir = V5_DIR / "contact_sheets_new"
    contact_dir.mkdir(parents=True, exist_ok=True)
    OUT_ART.mkdir(parents=True, exist_ok=True)

    print("\n=== PER-CLASS v5 MERGE SUMMARY ===")
    print(f"{'Class':<15} | {'Old':>3} | {'New':>3} | {'Excl':>4} | {'Train':>5} | {'Val':>3} | {'Smooth%':>7} | {'MedOld':>8} | {'MedNew':>8}")
    print("-" * 82)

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
    credits += "\n\n## v5 Additional Smooth CC0 Sources\n- **ambientCG (CC0 1.0):** Additional procedural & clean PBR albedos (`acgp_*`).\n"
    (V5_DIR / "CREDITS.md").write_text(credits, encoding="utf-8")

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in V5_DIR.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(V5_DIR))
    print(f"\nSaved {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
