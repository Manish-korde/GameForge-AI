"""
Audit trained Texture cDCGAN v3 outputs, calibrate Best-of-8 quality gate
from real training patches, and curate 6 visually distinct seeds per class.
"""
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
import texture_cgan_service as tcs

DATA_ROOT = ROOT / "texture_dataset_v3"
MODEL_DIR = ROOT / "models" / "6_Texture_cDCGAN_v1"
OUT_DIR = Path(r"C:\Users\manis\.gemini\antigravity\brain\12386f99-ed1e-4943-964f-40147924629f")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


class ImprovedMaterialCNN(nn.Module):
    """Lightweight 4-block CNN for real-vs-generated material gating (eval only)."""
    def __init__(self, num_classes: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.LeakyReLU(0.2, True),
            nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 3, 2, 1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True),
            nn.Conv2d(128, 192, 3, 2, 1, bias=False), nn.BatchNorm2d(192), nn.LeakyReLU(0.2, True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(192, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def rgb_patch_stats(arr_uint8: np.ndarray) -> dict:
    """Compute luminance, HSV saturation, circular hue, and contrast std on RGB uint8 [0..255]."""
    img_pil = Image.fromarray(arr_uint8, mode="RGB")
    hsv = np.asarray(img_pil.convert("HSV"), dtype=np.float32)  # H,S,V in [0..255]
    rgb = arr_uint8.astype(np.float32) / 255.0
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    sat = hsv[..., 1] / 255.0
    # Circular hue in degrees [0, 360), weighted by saturation so greys don't skew hue
    h_rad = (hsv[..., 0] / 255.0) * (2.0 * np.pi)
    w = np.maximum(sat, 0.02)
    sin_m = float((w * np.sin(h_rad)).sum() / w.sum())
    cos_m = float((w * np.cos(h_rad)).sum() / w.sum())
    hue_deg = float((np.degrees(np.arctan2(sin_m, cos_m)) + 360.0) % 360.0)
    return {
        "luma": float(luma.mean()),
        "sat": float(sat.mean()),
        "hue_deg": hue_deg,
        "contrast": float(luma.std()),
        "r_minus_b": float((rgb[..., 0] - rgb[..., 2]).mean()),
        "g_minus_r": float((rgb[..., 1] - rgb[..., 0]).mean()),
    }


def load_real_patches(manifest, classes, split, patches_per_asset):
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    xs, ys = [], []
    stats_by_cls = {c: [] for c in classes}
    rng = np.random.default_rng(42 if split == "train" else 99)
    for entry in manifest["assets"]:
        if entry["split"] != split or entry["class"] not in cls_to_idx:
            continue
        c = entry["class"]
        ci = cls_to_idx[c]
        img = Image.open(DATA_ROOT / entry["rel_path"]).convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
        arr = np.asarray(img, dtype=np.uint8)
        for _ in range(patches_per_asset):
            top = int(rng.integers(0, 65))
            left = int(rng.integers(0, 65))
            crop = arr[top:top + 64, left:left + 64]
            if rng.random() < 0.5:
                crop = crop[:, ::-1]
            if rng.random() < 0.5:
                crop = crop[::-1, :]
            if split == "train":
                stats_by_cls[c].append(rgb_patch_stats(crop))
            t = torch.from_numpy(crop.copy()).permute(2, 0, 1).float() / 127.5 - 1.0
            xs.append(t)
            ys.append(ci)
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long), stats_by_cls


def passes_gate(st: dict, gate: dict) -> bool:
    if not (gate["luma_min"] <= st["luma"] <= gate["luma_max"]):
        return False
    if not (gate["sat_min"] <= st["sat"] <= gate["sat_max"]):
        return False
    if st["contrast"] < gate["contrast_min"]:
        return False
    if st["r_minus_b"] < gate["r_minus_b_min"] or st["r_minus_b"] > gate["r_minus_b_max"]:
        return False
    if st["g_minus_r"] < gate["g_minus_r_min"] or st["g_minus_r"] > gate["g_minus_r_max"]:
        return False
    return True


def make_contact_sheet(images_with_flags, title_path: Path, cols: int = 8):
    tile = 64
    pad = 4
    rows = (len(images_with_flags) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * (tile + pad) + pad, rows * (tile + pad) + pad), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for idx, (img, ok) in enumerate(images_with_flags):
        r, c = divmod(idx, cols)
        x = pad + c * (tile + pad)
        y = pad + r * (tile + pad)
        canvas.paste(img, (x, y))
        border = (40, 210, 90) if ok else (235, 60, 60)
        draw.rectangle([x - 1, y - 1, x + tile, y + tile], outline=border, width=2)
    canvas.save(title_path)


def main():
    manifest = json.loads((DATA_ROOT / "manifest.json").read_text(encoding="utf-8"))
    cfg = json.loads((MODEL_DIR / "texture_config.json").read_text(encoding="utf-8"))
    classes = cfg["classes"]
    num_classes = len(classes)

    # 1. Asset listing for grass, steel, wood, brick
    print("=== 1. TRAINING ASSETS FOR AUDIT CLASSES ===")
    audit_classes = ["grass", "steel", "wood", "brick"]
    asset_report = {}
    for c in audit_classes:
        assets = [e for e in manifest["assets"] if e["split"] == "train" and e["class"] == c]
        asset_report[c] = assets
        print(f"\n[{c}] ({len(assets)} train assets):")
        for e in assets:
            tags_str = ",".join(e.get("tags", [])) or e.get("query", "-")
            print(f"  - {e.get('assetId', e.get('id', '?')):<34} src={e['source']:<10} query/tags={tags_str}")

    # 2. Train ImprovedMaterialCNN on real patches
    print("\n=== 2. TRAINING IMPROVED MATERIAL CLASSIFIER CNN ===")
    train_x, train_y, stats_by_cls = load_real_patches(manifest, classes, "train", patches_per_asset=12)
    val_x, val_y, _ = load_real_patches(manifest, classes, "val", patches_per_asset=16)

    clf = ImprovedMaterialCNN(num_classes=num_classes)
    opt = torch.optim.Adam(clf.parameters(), lr=1.5e-3, weight_decay=1e-4)
    bs = 128
    for ep in range(1, 26):
        clf.train()
        perm = torch.randperm(train_x.size(0))
        for i in range(0, train_x.size(0), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(clf(train_x[idx]), train_y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    clf.eval()
    with torch.no_grad():
        val_pred = clf(val_x).argmax(1)
        val_acc = float((val_pred == val_y).float().mean().item())
    print(f"ImprovedMaterialCNN Real Val Acc: {val_acc * 100:.1f}% ({len(val_y)} val patches)")
    torch.save(clf.state_dict(), MODEL_DIR / "material_gate_clf.pt")

    # 3. Compute per-class percentile sanity gates from real train patches
    print("\n=== 3. PER-CLASS REAL PATCH PERCENTILE GATES ===")
    sanity_gates = {}
    for c in classes:
        st_list = stats_by_cls[c]
        lumas = [s["luma"] for s in st_list]
        sats = [s["sat"] for s in st_list]
        conts = [s["contrast"] for s in st_list]
        rmb = [s["r_minus_b"] for s in st_list]
        gmr = [s["g_minus_r"] for s in st_list]
        gate = {
            "luma_min": round(float(np.percentile(lumas, 3)), 4),
            "luma_max": round(float(np.percentile(lumas, 97)), 4),
            "sat_min": round(float(np.percentile(sats, 3)), 4),
            "sat_max": round(float(np.percentile(sats, 97)), 4),
            "contrast_min": round(float(np.percentile(conts, 5)), 4),
            "r_minus_b_min": round(float(np.percentile(rmb, 3)), 4),
            "r_minus_b_max": round(float(np.percentile(rmb, 97)), 4),
            "g_minus_r_min": round(float(np.percentile(gmr, 3)), 4),
            "g_minus_r_max": round(float(np.percentile(gmr, 97)), 4),
        }
        sanity_gates[c] = gate
        print(f"  {c:<15} luma=[{gate['luma_min']:.2f},{gate['luma_max']:.2f}] sat=[{gate['sat_min']:.2f},{gate['sat_max']:.2f}] min_std={gate['contrast_min']:.3f}")

    cfg["sanity_gates"] = sanity_gates
    cfg["truncation_sigma"] = 0.85
    (MODEL_DIR / "texture_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # 4. Generate 64 raw (sigma=1.0) samples per class & audit contamination
    gen = tcs._load_generator()
    assert gen is not None, "Trained generator must be loaded!"
    gen.eval()

    def sample_batch(ci: int, n: int, sigma: float, base_seed: int):
        rng = torch.Generator(device="cpu").manual_seed(base_seed)
        z = torch.randn((n, tcs.LATENT_DIM), generator=rng) * sigma
        y = torch.full((n,), ci, dtype=torch.long)
        with torch.no_grad():
            out = gen(z, y)
            probs = F.softmax(clf(out), dim=1).numpy()
        imgs = [
            Image.fromarray(((out[i].permute(1, 2, 0).numpy() * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8), "RGB")
            for i in range(n)
        ]
        return imgs, probs

    print("\n=== 4. RAW (sigma=1.0) CONTAMINATION AUDIT (64 samples/class) ===")
    for ci, c in enumerate(classes):
        imgs, probs = sample_batch(ci, 64, sigma=1.0, base_seed=1000 + ci * 100)
        off_clf = 0
        off_gate = 0
        off_either = 0
        sheet_items = []
        for i, img in enumerate(imgs):
            pred_c = int(probs[i].argmax())
            st = rgb_patch_stats(np.asarray(img))
            ok_clf = (pred_c == ci)
            ok_gate = passes_gate(st, sanity_gates[c])
            if not ok_clf:
                off_clf += 1
            if not ok_gate:
                off_gate += 1
            if not (ok_clf and ok_gate):
                off_either += 1
            sheet_items.append((img, ok_clf and ok_gate))
        print(f"  {c:<15} off_clf={off_clf:2d}/64 ({off_clf/64*100:4.1f}%) | off_gate={off_gate:2d}/64 ({off_gate/64*100:4.1f}%) | off_either={off_either:2d}/64 ({off_either/64*100:4.1f}%)")
        if c in audit_classes:
            make_contact_sheet(sheet_items, OUT_DIR / f"audit_{c}_64.png", cols=8)

    # 5. Truncation comparison strip (sigma 0.7 / 0.85 / 1.0)
    strip_rows = []
    for ci, c in enumerate(classes):
        row_imgs = []
        for sig in (0.7, 0.85, 1.0):
            imgs, _ = sample_batch(ci, 2, sigma=sig, base_seed=5000 + ci * 10)
            row_imgs.extend(imgs)
        strip_rows.append(row_imgs)
    # Assemble 12 rows x 6 cols (2@0.7, 2@0.85, 2@1.0)
    w, h = 6 * 66 + 4, 12 * 66 + 4
    strip_canvas = Image.new("RGB", (w, h), (18, 18, 18))
    for r, row_imgs in enumerate(strip_rows):
        for col, im in enumerate(row_imgs):
            strip_canvas.paste(im, (4 + col * 66, 4 + r * 66))
    strip_canvas.save(OUT_DIR / "truncation_070_085_100.png")

    # 6. Best-of-8 Gated Sampling test (sigma=0.85, 64 trials/class) + 6 curated variants
    print("\n=== 5. BEST-OF-8 GATED (sigma=0.85) CONTAMINATION & 6 CURATED VARIANTS ===")
    presets = {}
    curated_canvas = Image.new("RGB", (6 * 66 + 4, 12 * 66 + 4), (18, 18, 18))
    for ci, c in enumerate(classes):
        gated_imgs = []
        gated_seeds = []
        fallbacks = 0
        off_after_gate = 0
        # Test 64 independent base seeds with best-of-8
        for t in range(64):
            base_s = 10000 + ci * 1000 + t * 17
            cands, probs = sample_batch(ci, 8, sigma=0.85, base_seed=base_s)
            passing = []
            all_scored = []
            for k in range(8):
                st = rgb_patch_stats(np.asarray(cands[k]))
                score = float(probs[k, ci])
                ok_g = passes_gate(st, sanity_gates[c])
                all_scored.append((score, k, cands[k], int(probs[k].argmax()), ok_g))
                if ok_g:
                    passing.append((score, k, cands[k], int(probs[k].argmax()), True))
            if passing:
                best = max(passing, key=lambda x: x[0])
            else:
                fallbacks += 1
                best = max(all_scored, key=lambda x: x[0])
            if best[3] != ci or not best[4]:
                off_after_gate += 1
            if best[4] and best[0] >= 0.35:
                gated_imgs.append(np.asarray(best[2], dtype=np.float32) / 255.0)
                gated_seeds.append((best[0], base_s + best[1], best[2]))

        # Greedy max-min diversity selection for 6 curated variants
        if len(gated_seeds) < 6:
            # Relax threshold if needed while still preferring highest score
            cands, probs = sample_batch(ci, 64, sigma=0.85, base_seed=77700 + ci * 100)
            for k in range(64):
                gated_imgs.append(np.asarray(cands[k], dtype=np.float32) / 255.0)
                gated_seeds.append((float(probs[k, ci]), 77700 + ci * 100 + k, cands[k]))

        chosen_idx = [int(np.argmax([g[0] for g in gated_seeds]))]
        vecs = [im.reshape(-1) for im in gated_imgs]
        while len(chosen_idx) < 6 and len(chosen_idx) < len(vecs):
            best_i = None
            best_d = -1.0
            for i in range(len(vecs)):
                if i in chosen_idx:
                    continue
                min_d = min(float(np.linalg.norm(vecs[i] - vecs[j])) for j in chosen_idx)
                if min_d > best_d:
                    best_d = min_d
                    best_i = i
            chosen_idx.append(best_i)

        presets[c] = [int(gated_seeds[i][1]) for i in chosen_idx]
        for v_i, idx in enumerate(chosen_idx):
            curated_canvas.paste(gated_seeds[idx][2], (4 + v_i * 66, 4 + ci * 66))
        print(f"  {c:<15} gated_off={off_after_gate:2d}/64 ({off_after_gate/64*100:4.1f}%) | gate_fallbacks={fallbacks:2d}/64 | presets={presets[c]}")

    curated_canvas.save(OUT_DIR / "curated_6_variants.png")
    (MODEL_DIR / "texture_presets.json").write_text(json.dumps(presets, indent=2), encoding="utf-8")
    print("\nSaved material_gate_clf.pt, updated texture_config.json, texture_presets.json, and all contact sheets!")


if __name__ == "__main__":
    main()
