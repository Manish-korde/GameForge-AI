"""
GameForge AI — Seamless Texture cDCGAN Inference Service

Reads `models/6_Texture_cDCGAN_v1/texture_config.json` and `texture_cgenerator_ema.pt`
when available (`weights="trained"`), or reports `weights="fallback"` when using the
deterministic Sobel/procedural material fallback.
"""

import base64
import io
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

MODEL_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "models", "6_Texture_cDCGAN_v1")
)
WEIGHTS_PATH = os.path.join(MODEL_DIR, "texture_cgenerator_ema.pt")
CONFIG_PATH = os.path.join(MODEL_DIR, "texture_config.json")
GATE_CLF_PATH = os.path.join(MODEL_DIR, "material_gate_clf.pt")
PRESETS_PATH = os.path.join(MODEL_DIR, "texture_presets.json")

DEFAULT_CATALOG: Dict[str, Dict] = {
    "brick": {"name": "brick", "metallic": 0, "default_roughness": 0.86, "tile_world_size_m": 1.1, "color": [154, 78, 62]},
    "concrete": {"name": "concrete", "metallic": 0, "default_roughness": 0.85, "tile_world_size_m": 1.2, "color": [140, 142, 140]},
    "dirt": {"name": "dirt", "metallic": 0, "default_roughness": 0.92, "tile_world_size_m": 1.2, "color": [112, 86, 62]},
    "fabric": {"name": "fabric", "metallic": 0, "default_roughness": 0.88, "tile_world_size_m": 0.45, "color": [126, 86, 118]},
    "grass": {"name": "grass", "metallic": 0, "default_roughness": 0.88, "tile_world_size_m": 1.0, "color": [74, 122, 58]},
    "leather": {"name": "leather", "metallic": 0, "default_roughness": 0.65, "tile_world_size_m": 0.35, "color": [108, 68, 44]},
    "marble": {"name": "marble", "metallic": 0, "default_roughness": 0.30, "tile_world_size_m": 0.8, "color": [212, 210, 206]},
    "plastic_rubber": {"name": "plastic_rubber", "metallic": 0, "default_roughness": 0.60, "tile_world_size_m": 0.35, "color": [54, 58, 64]},
    "rusted_metal": {"name": "rusted_metal", "metallic": 1, "default_roughness": 0.70, "tile_world_size_m": 1.0, "color": [128, 74, 48]},
    "snow": {"name": "snow", "metallic": 0, "default_roughness": 0.82, "tile_world_size_m": 1.0, "color": [228, 234, 240]},
    "steel": {"name": "steel", "metallic": 1, "default_roughness": 0.45, "tile_world_size_m": 0.5, "color": [168, 174, 182]},
    "stone": {"name": "stone", "metallic": 0, "default_roughness": 0.85, "tile_world_size_m": 1.1, "color": [122, 124, 120]},
    "wood": {"name": "wood", "metallic": 0, "default_roughness": 0.80, "tile_world_size_m": 1.1, "color": [132, 92, 56]},
}

COLOR_EDIT_PRESETS: Dict[str, Dict] = {
    "gunmetal": {"hue_shift": 0, "saturation": 0.35, "brightness": 0.62, "contrast": 1.15, "tint_hex": "#4b5563", "tint_strength": 0.45},
    "silver": {"hue_shift": 0, "saturation": 0.10, "brightness": 1.25, "contrast": 1.05, "tint_hex": "#e2e8f0", "tint_strength": 0.40},
    "platinum": {"hue_shift": 0, "saturation": 0.12, "brightness": 1.32, "contrast": 1.08, "colorize_stops": ["#64748b", "#e2e8f0", "#ffffff"], "colorize_strength": 0.65},
    "gold": {"hue_shift": 0, "saturation": 1.15, "brightness": 1.05, "contrast": 1.10, "colorize_stops": ["#5c3d0c", "#d4a017", "#fff1a8"], "colorize_strength": 0.88},
    "brass": {"hue_shift": 0, "saturation": 1.05, "brightness": 1.00, "contrast": 1.10, "colorize_stops": ["#4a3b10", "#b5942b", "#f3e38a"], "colorize_strength": 0.85},
    "bronze": {"hue_shift": 0, "saturation": 1.05, "brightness": 0.92, "contrast": 1.12, "colorize_stops": ["#3a2212", "#9c6134", "#deb083"], "colorize_strength": 0.85},
    "copper": {"hue_shift": 0, "saturation": 1.15, "brightness": 0.98, "contrast": 1.10, "colorize_stops": ["#4a1e12", "#b85635", "#f0a082"], "colorize_strength": 0.85},
    "rose_gold": {"hue_shift": 0, "saturation": 1.10, "brightness": 1.08, "contrast": 1.05, "colorize_stops": ["#5e2a2c", "#d4847a", "#ffd8cf"], "colorize_strength": 0.84},
    "red": {"hue_shift": 0, "saturation": 1.15, "brightness": 1.00, "contrast": 1.10, "colorize_stops": ["#450a0a", "#dc2626", "#fca5a5"], "colorize_strength": 0.85},
    "crimson": {"hue_shift": 0, "saturation": 1.20, "brightness": 0.92, "contrast": 1.15, "colorize_stops": ["#3b0712", "#9f1239", "#fda4af"], "colorize_strength": 0.85},
    "orange": {"hue_shift": 0, "saturation": 1.15, "brightness": 1.05, "contrast": 1.08, "colorize_stops": ["#431407", "#ea580c", "#fdba74"], "colorize_strength": 0.85},
    "yellow": {"hue_shift": 0, "saturation": 1.15, "brightness": 1.08, "contrast": 1.06, "colorize_stops": ["#422006", "#eab308", "#fef08a"], "colorize_strength": 0.85},
    "emerald": {"hue_shift": 0, "saturation": 1.15, "brightness": 1.00, "contrast": 1.10, "colorize_stops": ["#022c22", "#10b981", "#a7f3d0"], "colorize_strength": 0.85},
    "green": {"hue_shift": 0, "saturation": 1.10, "brightness": 1.00, "contrast": 1.08, "colorize_stops": ["#052e16", "#16a34a", "#86efac"], "colorize_strength": 0.85},
    "teal": {"hue_shift": 0, "saturation": 1.10, "brightness": 1.02, "contrast": 1.08, "colorize_stops": ["#042f2e", "#0d9488", "#99f6e4"], "colorize_strength": 0.85},
    "cyan": {"hue_shift": 0, "saturation": 1.15, "brightness": 1.08, "contrast": 1.05, "colorize_stops": ["#083344", "#06b6d4", "#a5f3fc"], "colorize_strength": 0.85},
    "blue": {"hue_shift": 0, "saturation": 1.15, "brightness": 1.00, "contrast": 1.10, "colorize_stops": ["#172554", "#2563eb", "#93c5fd"], "colorize_strength": 0.85},
    "cobalt": {"hue_shift": 0, "saturation": 1.20, "brightness": 0.96, "contrast": 1.12, "colorize_stops": ["#1e1b4b", "#3b82f6", "#bfdbfe"], "colorize_strength": 0.85},
    "purple": {"hue_shift": 0, "saturation": 1.15, "brightness": 1.02, "contrast": 1.10, "colorize_stops": ["#2e1065", "#7c3aed", "#ddd6fe"], "colorize_strength": 0.85},
    "pink": {"hue_shift": 0, "saturation": 1.15, "brightness": 1.12, "contrast": 1.05, "colorize_stops": ["#6b1d45", "#ec4899", "#fbcfe8"], "colorize_strength": 0.85},
    "rose": {"hue_shift": 0, "saturation": 1.10, "brightness": 1.08, "contrast": 1.05, "colorize_stops": ["#591c34", "#d95b8b", "#ffd1e3"], "colorize_strength": 0.82},
    "black": {"hue_shift": 0, "saturation": 0.25, "brightness": 0.38, "contrast": 1.20, "tint_hex": "#111827", "tint_strength": 0.55},
    "white": {"hue_shift": 0, "saturation": 0.10, "brightness": 1.45, "contrast": 0.95, "tint_hex": "#f8fafc", "tint_strength": 0.55},
}

LATENT_DIM = 128
EMBED_DIM = 32


class SeamlessUpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, padding_mode="circular", bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class TextureGenerator(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM, num_classes: int = 13, embed_dim: int = EMBED_DIM, img_size: int = 64):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(latent_dim + embed_dim, 512 * 4 * 4, bias=False),
            nn.BatchNorm1d(512 * 4 * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )
        if int(img_size) == 128:
            self.up = nn.Sequential(
                SeamlessUpBlock(512, 256),
                SeamlessUpBlock(256, 128),
                SeamlessUpBlock(128, 64),
                SeamlessUpBlock(64, 32),
                SeamlessUpBlock(32, 16),
                nn.Conv2d(16, 3, kernel_size=3, stride=1, padding=1, padding_mode="circular"),
                nn.Tanh(),
            )
        else:
            self.up = nn.Sequential(
                SeamlessUpBlock(512, 256),
                SeamlessUpBlock(256, 128),
                SeamlessUpBlock(128, 64),
                SeamlessUpBlock(64, 32),
                nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1, padding_mode="circular"),
                nn.Tanh(),
            )

    def forward(self, z, labels):
        c = self.label_emb(labels)
        x = torch.cat([z, c], dim=1)
        x = self.fc(x).view(-1, 512, 4, 4)
        return self.up(x)


_generator: Optional[TextureGenerator] = None
_gate_clf: Optional[nn.Module] = None
_raw_cfg_cache: Optional[Dict] = None


class ImprovedMaterialCNN(nn.Module):
    """Lightweight 4-block CNN for Best-of-8 material gating (evaluation/filter only)."""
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


def _load_raw_config() -> Dict:
    global _raw_cfg_cache
    if _raw_cfg_cache is not None:
        return _raw_cfg_cache
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                _raw_cfg_cache = json.load(f)
                return _raw_cfg_cache
        except Exception:
            pass
    _raw_cfg_cache = {}
    return _raw_cfg_cache


def load_texture_presets() -> Dict[str, List[int]]:
    if os.path.exists(PRESETS_PATH):
        try:
            with open(PRESETS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return {str(k): [int(s) for s in v] for k, v in data.items() if isinstance(v, list)}
        except Exception:
            pass
    return {}


def _load_gate_clf(num_classes: int) -> Optional[nn.Module]:
    global _gate_clf
    if _gate_clf is not None:
        return _gate_clf
    if not os.path.exists(GATE_CLF_PATH):
        return None
    try:
        clf = ImprovedMaterialCNN(num_classes=num_classes)
        clf.load_state_dict(torch.load(GATE_CLF_PATH, map_location="cpu", weights_only=True))
        clf.eval()
        _gate_clf = clf
        return _gate_clf
    except Exception:
        return None


def _patch_sanity_stats(arr_uint8: np.ndarray) -> Dict[str, float]:
    hsv = np.asarray(Image.fromarray(arr_uint8, mode="RGB").convert("HSV"), dtype=np.float32)
    rgb = arr_uint8.astype(np.float32) / 255.0
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    h_deg = (hsv[..., 0] / 255.0) * 360.0
    sat = hsv[..., 1] / 255.0
    h, w = luma.shape
    bh, bw = max(1, h // 8), max(1, w // 8)
    blocks = luma[:8 * bh, :8 * bw].reshape(8, bh, 8, bw).transpose(0, 2, 1, 3).reshape(64, bh * bw)
    return {
        "luma": float(luma.mean()),
        "sat": float(sat.mean()),
        "contrast": float(luma.std()),
        "r_minus_b": float((rgb[..., 0] - rgb[..., 2]).mean()),
        "g_minus_r": float((rgb[..., 1] - rgb[..., 0]).mean()),
        "frac_white": float((luma > 0.75).mean()),
        "frac_black": float((luma < 0.12).mean()),
        "frac_orange": float(((h_deg >= 0.0) & (h_deg <= 45.0) & (sat > 0.20)).mean()),
        "frac_navy": float(((h_deg >= 195.0) & (h_deg <= 255.0) & (sat > 0.18)).mean()),
        "local_contrast_var": float(blocks.std(axis=1).var()),
    }


def _passes_sanity_gate(stats: Dict[str, float], gate: Optional[Dict]) -> bool:
    if not gate:
        return True
    if not (gate.get("luma_min", 0.0) <= stats["luma"] <= gate.get("luma_max", 1.0)):
        return False
    if not (gate.get("sat_min", 0.0) <= stats["sat"] <= gate.get("sat_max", 1.0)):
        return False
    if stats["contrast"] < gate.get("contrast_min", 0.0):
        return False
    if stats["r_minus_b"] < gate.get("r_minus_b_min", -1.0) or stats["r_minus_b"] > gate.get("r_minus_b_max", 1.0):
        return False
    if stats["g_minus_r"] < gate.get("g_minus_r_min", -1.0) or stats["g_minus_r"] > gate.get("g_minus_r_max", 1.0):
        return False
    if "max_frac_white" in gate and stats["frac_white"] > gate["max_frac_white"]:
        return False
    if "max_frac_black" in gate and stats["frac_black"] > gate["max_frac_black"]:
        return False
    if "max_frac_orange" in gate and stats["frac_orange"] > gate["max_frac_orange"]:
        return False
    if "max_frac_navy" in gate and stats["frac_navy"] > gate["max_frac_navy"]:
        return False
    if "local_var_min" in gate and not (gate["local_var_min"] <= stats["local_contrast_var"] <= gate.get("local_var_max", 1.0)):
        return False
    return True


def load_texture_config() -> Tuple[List[str], Dict[str, Dict]]:
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            classes = cfg.get("classes")
            cat = cfg.get("catalog") or {}
            if isinstance(classes, list) and classes:
                merged_cat = {}
                for c in classes:
                    base = dict(DEFAULT_CATALOG.get(c, {"name": c, "metallic": 0, "default_roughness": 0.7, "tile_world_size_m": 0.6, "color": [128, 128, 128]}))
                    if c in cat:
                        base.update(cat[c])
                    if "color" not in base:
                        base["color"] = DEFAULT_CATALOG.get(c, {}).get("color", [128, 128, 128])
                    merged_cat[c] = base
                return [str(c) for c in classes], merged_cat
        except Exception:
            pass
    classes = sorted(DEFAULT_CATALOG.keys())
    return classes, dict(DEFAULT_CATALOG)


TEXTURE_CLASSES, MATERIAL_CATALOG = load_texture_config()


def is_texture_model_available() -> bool:
    return os.path.exists(WEIGHTS_PATH)


def get_texture_status() -> str:
    if _generator is not None:
        return f"Loaded ({os.path.basename(WEIGHTS_PATH)}, {len(TEXTURE_CLASSES)} classes)"
    if is_texture_model_available():
        return f"Ready (Lazy-Load: {os.path.basename(WEIGHTS_PATH)})"
    return "Fallback Mode (Place trained weights in models/6_Texture_cDCGAN_v1/)"


def unload_model():
    global _generator, _gate_clf
    _generator = None
    _gate_clf = None


def _load_generator() -> Optional[TextureGenerator]:
    global _generator, TEXTURE_CLASSES, MATERIAL_CATALOG, _raw_cfg_cache
    if _generator is not None:
        return _generator
    if not is_texture_model_available():
        return None
    _raw_cfg_cache = None
    TEXTURE_CLASSES, MATERIAL_CATALOG = load_texture_config()
    raw_cfg = _load_raw_config()
    img_size = int(raw_cfg.get("img_size", 64))
    state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    num_classes = int(state["label_emb.weight"].shape[0]) if "label_emb.weight" in state else len(TEXTURE_CLASSES)
    model = TextureGenerator(num_classes=num_classes, img_size=img_size)
    model.load_state_dict(state)
    model.eval()
    _generator = model
    return _generator


def _fallback_material_tile(material_name: str, seed: int = 1337, size: int = 64) -> Image.Image:
    """Deterministic seeded fallback tileable texture when trained cDCGAN weights are absent."""
    meta = MATERIAL_CATALOG.get(material_name, DEFAULT_CATALOG.get(material_name, {"color": [128, 128, 128]}))
    base = np.array(meta.get("color", [128, 128, 128]), dtype=np.float32)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    coarse = rng.normal(0.0, 14.0, size=(16, 16, 1))
    if material_name in ("wood", "fabric"):
        band = 10.0 * np.sin(np.linspace(0, np.pi * 4, 16))[:, None, None]
        coarse = coarse + band
    elif material_name == "brick":
        coarse[::4, :, :] -= 22.0
        coarse[:, ::8, :] -= 18.0
    patch = np.clip(base[None, None, :] + coarse, 12, 248).astype(np.uint8)
    return Image.fromarray(patch, mode="RGB").resize((size, size), Image.Resampling.NEAREST)


def _sample_best_of_8(gen: TextureGenerator, classes: List[str], material_name: str, use_seed: int) -> Tuple[Image.Image, Dict]:
    raw_cfg = _load_raw_config()
    sigma = float(raw_cfg.get("truncation_sigma", 0.85))
    gate = (raw_cfg.get("sanity_gates") or {}).get(material_name)
    class_id = classes.index(material_name)

    rng = torch.Generator(device="cpu")
    rng.manual_seed(use_seed)
    z = torch.randn((8, LATENT_DIM), generator=rng) * sigma
    y = torch.full((8,), class_id, dtype=torch.long)
    with torch.no_grad():
        out = gen(z, y)
        clf = _load_gate_clf(len(classes))
        if clf is not None:
            probs = torch.softmax(clf(out), dim=1)[:, class_id].numpy()
        else:
            probs = np.ones(8, dtype=np.float32)

    passing = []
    all_cands = []
    for k in range(8):
        arr = ((out[k].permute(1, 2, 0).numpy() * 0.5 + 0.5).clip(0.0, 1.0) * 255.0).astype(np.uint8)
        st = _patch_sanity_stats(arr)
        score = float(probs[k])
        ok = _passes_sanity_gate(st, gate)
        cand = (score, k, arr, ok)
        all_cands.append(cand)
        if ok:
            passing.append(cand)

    if passing:
        best = max(passing, key=lambda x: x[0])
        gate_fallback = False
    else:
        best = max(all_cands, key=lambda x: x[0])
        gate_fallback = True

    return Image.fromarray(best[2], mode="RGB"), {
        "weights": "trained",
        "seed_used": use_seed,
        "candidate_index": int(best[1]),
        "candidate_score": round(best[0], 4),
        "gate_fallback": gate_fallback,
    }


def _blend_two_tiles_seamless(img_a: Image.Image, img_b: Image.Image) -> Image.Image:
    """Cheap render-time anti-repetition: blend two seamless 64x64 tiles with a periodic mask."""
    a = np.asarray(img_a, dtype=np.float32)
    b = np.asarray(img_b, dtype=np.float32)
    h, w = a.shape[:2]
    ys = np.linspace(0, 2 * np.pi, h, endpoint=False)[:, None]
    xs = np.linspace(0, 2 * np.pi, w, endpoint=False)[None, :]
    mask = (0.5 + 0.35 * np.sin(xs) * np.cos(ys))[:, :, None]
    blended = np.clip(a * mask + b * (1.0 - mask), 0, 255).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def _parse_hex_rgb(hex_str: Optional[str]) -> Optional[np.ndarray]:
    if not hex_str:
        return None
    h = str(hex_str).strip().lstrip("#")
    if len(h) != 6:
        return None
    try:
        return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0
    except ValueError:
        return None


def apply_color_edits(pil_img: Image.Image, color_edit: Optional[Dict] = None) -> Image.Image:
    """
    Applies non-GAN post-generation color edits (hue shift, saturation, brightness,
    contrast, tint blend, and 2-3 stop gradient Colorize) to an RGB PIL image.
    """
    if not color_edit:
        return pil_img
    rgb = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0

    hue_shift = float(color_edit.get("hue_shift", 0.0) or 0.0)
    sat_mul = float(color_edit.get("saturation", 1.0) if color_edit.get("saturation") is not None else 1.0)
    if abs(hue_shift) > 1e-3 or abs(sat_mul - 1.0) > 1e-3:
        hsv = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8), "RGB").convert("HSV"), dtype=np.float32)
        hsv[..., 0] = (hsv[..., 0] + (hue_shift / 360.0) * 255.0) % 255.0
        hsv[..., 1] = np.clip(hsv[..., 1] * sat_mul, 0.0, 255.0)
        rgb = np.asarray(Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB"), dtype=np.float32) / 255.0

    brightness = float(color_edit.get("brightness", 1.0) if color_edit.get("brightness") is not None else 1.0)
    contrast = float(color_edit.get("contrast", 1.0) if color_edit.get("contrast") is not None else 1.0)
    if abs(brightness - 1.0) > 1e-3 or abs(contrast - 1.0) > 1e-3:
        rgb = np.clip((rgb - 0.5) * contrast + 0.5 * brightness, 0.0, 1.0)

    stops = color_edit.get("colorize_stops")
    c_str = float(color_edit.get("colorize_strength", 0.0) or 0.0)
    if isinstance(stops, list) and len(stops) >= 2 and c_str > 1e-3:
        parsed_stops = [_parse_hex_rgb(s) for s in stops]
        parsed_stops = [s for s in parsed_stops if s is not None]
        if len(parsed_stops) >= 2:
            luma = np.clip(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2], 0.0, 1.0)
            # Stretch local contrast slightly so gradient map reads cleanly
            lo, hi = float(np.percentile(luma, 3)), float(np.percentile(luma, 97))
            if hi - lo > 0.05:
                luma = np.clip((luma - lo) / (hi - lo), 0.0, 1.0)
            grad = np.zeros_like(rgb)
            n_seg = len(parsed_stops) - 1
            pos = luma * n_seg
            idx = np.clip(np.floor(pos).astype(np.int32), 0, n_seg - 1)
            frac = (pos - idx)[..., None]
            stops_arr = np.stack(parsed_stops, axis=0)
            grad = stops_arr[idx] * (1.0 - frac) + stops_arr[idx + 1] * frac
            rgb = np.clip(rgb * (1.0 - c_str) + grad * c_str, 0.0, 1.0)

    tint_rgb = _parse_hex_rgb(color_edit.get("tint_hex"))
    t_str = float(color_edit.get("tint_strength", 0.0) or 0.0)
    if tint_rgb is not None and t_str > 1e-3:
        rgb = np.clip(rgb * (1.0 - t_str) + tint_rgb[None, None, :] * t_str, 0.0, 1.0)

    return Image.fromarray((rgb * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")


def generate_material_texture_with_meta(
    material_name: str,
    seed: Optional[int] = 1337,
    anti_repeat_blend: bool = False,
    color_edit: Optional[Dict] = None,
    upscale_to: int = 256,
) -> Tuple[Image.Image, Dict]:
    """
    Returns (upscaled RGB PIL Image, meta_dict) using truncated Best-of-8 rejection sampling
    when trained weights are loaded, or deterministic fallback otherwise.
    """
    classes, _ = load_texture_config()
    if material_name not in classes:
        raise ValueError(f"Unknown material '{material_name}'. Valid materials: {classes}")
    use_seed = int(seed) if seed is not None else 1337
    gen = _load_generator()
    if gen is not None:
        img, meta = _sample_best_of_8(gen, classes, material_name, use_seed)
        if anti_repeat_blend:
            img_b, _ = _sample_best_of_8(gen, classes, material_name, use_seed + 7919)
            img = _blend_two_tiles_seamless(img, img_b)
        if upscale_to and img.size[0] != upscale_to:
            img = img.resize((upscale_to, upscale_to), Image.Resampling.LANCZOS)
        img = apply_color_edits(img, color_edit)
        meta["anti_repeat_blend"] = bool(anti_repeat_blend)
        meta["color_edit"] = color_edit or None
        return img, meta
    fb = _fallback_material_tile(material_name, seed=use_seed, size=upscale_to or 256)
    fb = apply_color_edits(fb, color_edit)
    return fb, {
        "weights": "fallback",
        "seed_used": use_seed,
        "candidate_index": 0,
        "candidate_score": 0.0,
        "gate_fallback": True,
        "anti_repeat_blend": bool(anti_repeat_blend),
        "color_edit": color_edit or None,
    }


def generate_material_texture(material_name: str, seed: Optional[int] = 1337) -> Tuple[Image.Image, str]:
    """
    Returns (64x64 RGB PIL Image, weights_mode) where weights_mode is 'trained' or 'fallback'.
    """
    img, meta = generate_material_texture_with_meta(material_name, seed=seed)
    return img, meta["weights"]


def map_prompt_to_texture_class(prompt: str, category: Optional[str] = None) -> int:
    classes, _ = load_texture_config()
    text = f"{category or ''} {prompt or ''}".lower()

    def _idx(name: str, fallback: int = 0) -> int:
        return classes.index(name) if name in classes else fallback

    if any(k in text for k in ("rust", "rusty", "corrod", "oxid")):
        return _idx("rusted_metal", _idx("steel"))
    if any(k in text for k in ("steel", "iron", "metal", "blade", "guard", "pommel", "barrel")):
        return _idx("steel")
    if any(k in text for k in ("wood", "oak", "plank", "chest", "crate", "log")):
        return _idx("wood")
    if any(k in text for k in ("leather", "hide", "grip", "handle")):
        return _idx("leather")
    if any(k in text for k in ("fabric", "cloth", "linen", "wool", "carpet")):
        return _idx("fabric")
    if any(k in text for k in ("rubber", "plastic", "polymer")):
        return _idx("plastic_rubber")
    if any(k in text for k in ("marble", "onyx", "travertine")):
        return _idx("marble")
    if any(k in text for k in ("concrete", "asphalt", "plaster")):
        return _idx("concrete")
    if any(k in text for k in ("brick", "masonry")):
        return _idx("brick")
    if any(k in text for k in ("stone", "rock", "pillar", "cobble")):
        return _idx("stone")
    if any(k in text for k in ("grass", "moss", "turf")):
        return _idx("grass")
    if any(k in text for k in ("dirt", "mud", "sand", "earth", "soil")):
        return _idx("dirt")
    if any(k in text for k in ("snow", "frost")):
        return _idx("snow")
    return _idx("wood")


def generate_texture_image(class_id: int = 0, seed: Optional[int] = 1337) -> Optional[Image.Image]:
    classes, _ = load_texture_config()
    mat_name = classes[int(class_id) % len(classes)]
    img, mode = generate_material_texture(mat_name, seed=seed)
    return img if mode == "trained" else None


def generate_textures_batch(category: str = "wood", count: int = 4, seed: Optional[int] = None) -> Dict:
    classes, _ = load_texture_config()
    class_id = map_prompt_to_texture_class("", category=category)
    mat_name = classes[class_id]
    base_seed = int(seed) if seed is not None else 1337
    textures: List[str] = []
    weights_mode = "fallback"
    for i in range(max(1, min(int(count), 16))):
        img, weights_mode = generate_material_texture(mat_name, seed=base_seed + i)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        textures.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8"))
    return {
        "category": mat_name,
        "class_id": class_id,
        "weights": weights_mode,
        "textures": textures,
    }
