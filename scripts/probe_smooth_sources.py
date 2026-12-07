"""Probe exact download URLs for Cethiel, ScreamingBrain, Lynocs, and ambientCG procedural."""
import json
import re
import urllib.request

def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    return urllib.request.urlopen(req, timeout=25).read().decode("utf-8", "ignore")

oga_pages = [
    "/content/tileable-bricks-ground-textures-set-1",
    "/content/tileable-brick-ground-textures-set-2",
    "/content/tileable-dirt-textures",
    "/content/tileable-grass-textures-set-1",
    "/content/tileable-grass-textures-set-2",
    "/content/base-material-texture-pack",
    "/content/tiny-texture-pack-1",
    "/content/tiny-texture-pack-2",
    "/content/tiny-texture-pack-3",
    "/content/photorealistic-texture-pack-1",
    "/content/photorealistic-texture-pack-2",
    "/content/photorealistic-texture-pack-3",
    "/content/synthetic-texture-pack",
    "/content/200-tile-floor-textures",
]
print("=== OPENGAMEART ARCHIVES ===")
for p in oga_pages:
    try:
        h = fetch("https://opengameart.org" + p)
        files = sorted(set(re.findall(r'https://opengameart\.org/sites/default/files/[^"\'\s<>]+\.(?:zip|7z|rar|tar\.gz)', h, re.I)))
        print(f"  {p:<46} -> {files}")
    except Exception as e:
        print(f"  {p:<46} -> ERR: {e}")

print("\n=== LYNOCS ITCH.IO ===")
try:
    h = fetch("https://lynocs.itch.io/")
    print("Lynocs itch links:", re.findall(r'https://lynocs\.itch\.io/[a-z0-9-]+', h)[:10])
except Exception as e:
    print("Lynocs ERR:", e)

print("\n=== AMBIENTCG PROCEDURAL PROBE ===")
try:
    d = json.loads(fetch("https://ambientCG.com/api/v3/assets?type=material&limit=20&include=downloads,maps,tags,title"))
    for a in d.get("assets", [])[:5]:
        print(" ", a.get("id"), "keys:", list(a.keys()), "tags:", a.get("tags"))
except Exception as e:
    print("ambientCG ERR:", e)
