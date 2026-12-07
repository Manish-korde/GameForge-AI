"""
GameForge AI — Phase 1 Resumable Texture Dataset Builder
Downloads CC0 1K-JPG Color/Albedo maps from ambientCG v3 (with Poly Haven CC0
supplements strictly for grass and rusted_metal), enforces global assetId deduplication,
generates 6x8 contact sheets, 85/15 asset-level train/val splits, material_catalog.json,
manifest.json, CREDITS.md, and texture_dataset_v3.zip for Kaggle upload.
"""

import io
import json
import math
import os
import random
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import requests
from PIL import Image, ImageDraw

SEED = 42
CAP_PER_CLASS = 60
TARGET_PATCHES_PER_CLASS = 15000
HEADERS = {"User-Agent": "GameForgeAI-Research/1.0"}

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "texture_dataset_v3"
CACHE_DIR = OUT_DIR / "cache"
IMG_DIR = OUT_DIR / "images"
SHEET_DIR = OUT_DIR / "contact_sheets"
ZIP_PATH = ROOT / "texture_dataset_v3.zip"

for d in (OUT_DIR, CACHE_DIR, IMG_DIR, SHEET_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Material catalog metadata per class
CATALOG_META = {
    "wood": {"metallic": 0, "default_roughness": 0.78, "tile_world_size_m": 0.6, "allowed_parts_hint": ["grip", "handle", "stock", "board", "body", "lid", "staves", "panels", "braces"]},
    "stone": {"metallic": 0, "default_roughness": 0.88, "tile_world_size_m": 0.8, "allowed_parts_hint": ["head", "base", "shaft", "capital", "tile"]},
    "brick": {"metallic": 0, "default_roughness": 0.86, "tile_world_size_m": 0.8, "allowed_parts_hint": ["base", "shaft", "tile"]},
    "concrete": {"metallic": 0, "default_roughness": 0.85, "tile_world_size_m": 0.9, "allowed_parts_hint": ["base", "shaft", "capital", "tile"]},
    "marble": {"metallic": 0, "default_roughness": 0.25, "tile_world_size_m": 0.7, "allowed_parts_hint": ["base", "shaft", "capital", "tile", "pommel"]},
    "dirt": {"metallic": 0, "default_roughness": 0.94, "tile_world_size_m": 1.0, "allowed_parts_hint": ["tile"]},
    "grass": {"metallic": 0, "default_roughness": 0.90, "tile_world_size_m": 1.0, "allowed_parts_hint": ["tile"]},
    "steel": {"metallic": 1, "default_roughness": 0.28, "tile_world_size_m": 0.4, "allowed_parts_hint": ["blade", "guard", "pommel", "head", "rim", "boss", "body", "barrel", "receiver", "magazine", "trigger_guard", "bands", "lock", "hoops"]},
    "rusted_metal": {"metallic": 1, "default_roughness": 0.72, "tile_world_size_m": 0.5, "allowed_parts_hint": ["blade", "guard", "head", "rim", "boss", "barrel", "bands", "hoops"]},
    "leather": {"metallic": 0, "default_roughness": 0.68, "tile_world_size_m": 0.3, "allowed_parts_hint": ["grip", "handle", "binding", "board", "stock"]},
    "fabric": {"metallic": 0, "default_roughness": 0.88, "tile_world_size_m": 0.4, "allowed_parts_hint": ["grip", "binding", "board"]},
    "snow": {"metallic": 0, "default_roughness": 0.82, "tile_world_size_m": 1.0, "allowed_parts_hint": ["tile"]},
    "plastic_rubber": {"metallic": 0, "default_roughness": 0.52, "tile_world_size_m": 0.3, "allowed_parts_hint": ["grip", "stock", "magazine", "trigger_guard", "panels"]},
}

# Ordered class rules: (class_name, sub_keyword_groups, min_required)
# Using sub_keyword_groups allows stratified sampling across subcategories (e.g. Rock vs PavingStones)
CLASS_RULES: List[Tuple[str, List[List[str]], int]] = [
    ("wood", [["wood"], ["plank"], ["bark", "log"]], 25),
    ("stone", [["rock", "granite"], ["paving", "cobble", "stone"]], 25),
    ("brick", [["brick"]], 25),
    ("concrete", [["concrete"], ["asphalt", "plaster"]], 25),
    ("marble", [["marble", "travertine", "onyx"]], 25),
    ("dirt", [["ground", "dirt"], ["gravel", "clay", "sand", "mud"]], 25),
    ("grass", [["grass", "moss", "leaves"]], 15),
    ("steel", [["metal", "steel", "iron"], ["diamondplate", "corrugated", "metalplates"]], 25),
    ("rusted_metal", [["rust"]], 20),
    ("leather", [["leather"]], 25),
    ("fabric", [["fabric", "carpet", "cloth", "woven"]], 25),
    ("snow", [["snow"]], 20),
    ("plastic_rubber", [["plastic"], ["rubber"]], 25),
]


def fetch_ambientcg_cached() -> List[dict]:
    all_assets = []
    page = 1
    url = "https://ambientCG.com/api/v3/assets"
    params = {"type": "material", "limit": 250, "include": "downloads,maps,tags,title"}

    while url:
        cache_file = CACHE_DIR / f"ambientcg_page_{page}.json"
        if cache_file.exists():
            data = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            data = None
            for attempt in range(3):
                try:
                    r = requests.get(url, params=params, headers=HEADERS, timeout=60)
                    r.raise_for_status()
                    data = r.json()
                    break
                except Exception as e:
                    print(f"Retry {attempt+1}/3 on page {page}: {e}")
            if data is None:
                raise RuntimeError(f"Failed to fetch ambientCG page {page}")
            cache_file.write_text(json.dumps(data), encoding="utf-8")
        all_assets.extend(data.get("assets", []))
        url = data.get("nextPageHttp")
        params = None
        page += 1
    return all_assets


def fetch_polyhaven_cached() -> Dict[str, dict]:
    cache_file = CACHE_DIR / "polyhaven_textures.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    r = requests.get("https://api.polyhaven.com/assets?t=textures", headers=HEADERS, timeout=30)
    r.raise_for_status()
    data = r.json()
    cache_file.write_text(json.dumps(data), encoding="utf-8")
    return data


def get_1k_jpg_url(asset: dict) -> str:
    for d in asset.get("downloads") or []:
        if d.get("attributes") == "1K-JPG" and d.get("url"):
            return d["url"]
    return ""


def get_polyhaven_1k_albedo(aid: str) -> str:
    cache_file = CACHE_DIR / f"ph_files_{aid}.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        r = requests.get(f"https://api.polyhaven.com/files/{aid}", headers=HEADERS, timeout=20)
        if r.status_code != 200:
            return ""
        data = r.json()
        cache_file.write_text(json.dumps(data), encoding="utf-8")
    for map_key in ("Diffuse", "col", "albedo"):
        node = data.get(map_key, {}).get("1k", {}).get("jpg", {})
        if node.get("url"):
            return node["url"]
    return ""


def download_ambientcg_albedo(url: str, out_path: Path) -> bool:
    if out_path.exists():
        return True
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        if r.status_code != 200:
            return False
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            color_files = [
                n for n in zf.namelist()
                if "_Color." in n and n.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            if not color_files:
                return False
            img = Image.open(io.BytesIO(zf.read(color_files[0]))).convert("RGB")
            img = img.resize((256, 256), Image.Resampling.LANCZOS)
            img.save(out_path, quality=95)
            return True
    except Exception:
        return False


def download_direct_image(url: str, out_path: Path) -> bool:
    if out_path.exists():
        return True
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        if r.status_code != 200:
            return False
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        img = img.resize((256, 256), Image.Resampling.LANCZOS)
        img.save(out_path, quality=95)
        return True
    except Exception:
        return False


def build_contact_sheet(cls: str, img_paths: List[Path], out_path: Path):
    cols, rows = 8, 6
    thumb = 128
    canvas = Image.new("RGB", (cols * thumb, rows * thumb), (20, 20, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, p in enumerate(img_paths[: cols * rows]):
        try:
            im = Image.open(p).convert("RGB").resize((thumb, thumb), Image.Resampling.BILINEAR)
            r, c = divmod(idx, cols)
            canvas.paste(im, (c * thumb, r * thumb))
            draw.text((c * thumb + 4, r * thumb + 4), p.stem[:14], fill=(255, 255, 0))
        except Exception:
            pass
    canvas.save(out_path)


def main():
    rng = random.Random(SEED)
    acg_assets = fetch_ambientcg_cached()
    ph_assets = fetch_polyhaven_cached()
    print(f"Loaded {len(acg_assets)} ambientCG assets and {len(ph_assets)} Poly Haven textures.")

    claimed = set()
    manifest_entries = []
    final_counts = {}

    for cls, sub_groups, min_req in CLASS_RULES:
        buckets: List[List[dict]] = [[] for _ in sub_groups]
        for a in acg_assets:
            aid = a.get("id")
            if not aid or aid in claimed:
                continue
            # Strictly exclude Ice from snow, and exclude ceramic Tiles from brick
            if cls == "snow" and "ice" in aid.lower():
                continue
            if cls == "brick" and "tile" in aid.lower():
                continue
            maps = a.get("maps") or []
            dl_url = get_1k_jpg_url(a)
            if "color" not in maps or not dl_url:
                continue
            haystack = " ".join([aid, a.get("title") or "", " ".join(a.get("tags") or [])]).lower()
            for bi, kws in enumerate(sub_groups):
                if any(kw in haystack for kw in kws):
                    buckets[bi].append({"id": aid, "url": dl_url, "source": "ambientCG", "license": "CC0", "query": "+".join(kws)})
                    claimed.add(aid)
                    break

        # Stratified round-robin selection with seed 42 up to CAP_PER_CLASS
        for b in buckets:
            rng.shuffle(b)
        selected = []
        idx = 0
        while len(selected) < CAP_PER_CLASS and any(idx < len(b) for b in buckets):
            for b in buckets:
                if idx < len(b) and len(selected) < CAP_PER_CLASS:
                    selected.append(b[idx])
            idx += 1

        # Poly Haven supplements strictly for grass and rusted_metal (no broad categories)
        if cls in ("grass", "rusted_metal") and len(selected) < 35:
            match_terms = ["grass"] if cls == "grass" else ["rust", "rusty", "corroded"]
            ph_cands = []
            for aid, info in ph_assets.items():
                if aid in claimed:
                    continue
                cats = [c.lower() for c in (info.get("categories") or [])]
                if any(bad in cats for bad in ("aerial", "natural", "dirty", "verdant_trail")):
                    continue
                hay = " ".join([aid, info.get("name") or "", " ".join(info.get("tags") or [])]).lower()
                if any(t in hay for t in match_terms):
                    ph_cands.append((aid, info))
            rng.shuffle(ph_cands)
            for aid, _ in ph_cands:
                if len(selected) >= 35:
                    break
                ph_url = get_polyhaven_1k_albedo(aid)
                if ph_url:
                    claimed.add(aid)
                    selected.append({"id": f"ph_{aid}", "url": ph_url, "source": "Poly Haven", "license": "CC0", "query": match_terms[0]})

        cls_dir = IMG_DIR / cls
        cls_dir.mkdir(exist_ok=True)
        from concurrent.futures import ThreadPoolExecutor

        def _fetch_one(item):
            out_img = cls_dir / f"{item['id']}.jpg"
            ok = (
                download_ambientcg_albedo(item["url"], out_img)
                if item["source"] == "ambientCG"
                else download_direct_image(item["url"], out_img)
            )
            return (item, out_img) if ok else None

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_fetch_one, selected))
        downloaded = [r for r in results if r is not None]

        if len(downloaded) < min_req:
            print(f"[DROP] {cls}: {len(downloaded)} < min {min_req}")
            continue

        # 85/15 split by asset with at least 3 validation materials
        rng.shuffle(downloaded)
        n_val = max(3, int(round(len(downloaded) * 0.15)))
        val_set = downloaded[:n_val]
        train_set = downloaded[n_val:]

        for split_name, subset in (("train", train_set), ("val", val_set)):
            for item, out_img in subset:
                manifest_entries.append({
                    "assetId": item["id"],
                    "source": item["source"],
                    "license": item["license"],
                    "query": item["query"],
                    "class": cls,
                    "split": split_name,
                    "rel_path": f"images/{cls}/{out_img.name}",
                })

        build_contact_sheet(cls, [p for _, p in downloaded], SHEET_DIR / f"{cls}.png")
        final_counts[cls] = {"total": len(downloaded), "train": len(train_set), "val": len(val_set)}
        print(f"[OK] {cls:<15} total={len(downloaded):>2} (train={len(train_set):>2}, val={len(val_set):>2})")

    # Build material_catalog.json
    catalog = {}
    for cls, cnt_info in final_counts.items():
        meta = CATALOG_META[cls]
        n_train = max(1, cnt_info["train"])
        crops_per_image = max(16, round(TARGET_PATCHES_PER_CLASS / n_train))
        catalog[cls] = {
            "name": cls,
            "metallic": meta["metallic"],
            "default_roughness": meta["default_roughness"],
            "tile_world_size_m": meta["tile_world_size_m"],
            "allowed_parts_hint": meta["allowed_parts_hint"],
            "train_assets": cnt_info["train"],
            "val_assets": cnt_info["val"],
            "crops_per_image": crops_per_image,
        }

    (OUT_DIR / "manifest.json").write_text(json.dumps({"counts": final_counts, "assets": manifest_entries}, indent=2), encoding="utf-8")
    (OUT_DIR / "material_catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    (OUT_DIR / "CREDITS.md").write_text(
        "# Texture Dataset Credits & Licenses\n\n"
        "- **ambientCG (CC0 1.0 Universal)**: Tileable 1K-JPG PBR Color/Albedo maps fetched via ambientCG API v3 (`https://ambientCG.com/api/v3/`) in accordance with ambientCG API terms.\n"
        "- **Powered by Poly Haven (CC0 1.0 Universal)**: Supplemental `grass` and `rusted_metal` albedo maps fetched via Poly Haven API (`https://api.polyhaven.com`).\n",
        encoding="utf-8",
    )

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file() and CACHE_DIR not in p.parents:
                zf.write(p, p.relative_to(OUT_DIR))

    print(f"\nDONE! Saved dataset zip to {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
