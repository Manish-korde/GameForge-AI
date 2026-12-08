import base64
import io
import os
import sys
import time
import unittest

import numpy as np
from PIL import Image
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mesh_3d_service


def _make_sample_sprite(color=(180, 90, 40, 255), size=64) -> Image.Image:
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[12:52, 16:48] = color
    arr[20:44, 24:40] = (230, 190, 70, 255)
    return Image.fromarray(arr, mode="RGBA")


def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


class TestPartBasedMesh3DService(unittest.TestCase):
    def test_all_11_templates_build_named_parts_and_finite_uvs(self):
        for tpl in mesh_3d_service.PROP_TEMPLATES:
            res = mesh_3d_service.build_part_prop_3d(template=tpl, seed=1337)
            self.assertIn(res["weights"], ("trained", "fallback"))
            part_names = [p["part"] for p in res["parts"]]
            self.assertEqual(len(part_names), len(set(part_names)))
            self.assertGreater(len(part_names), 0)

            glb_path = mesh_3d_service.get_3d_asset_path(res["asset_id"], fmt="glb")
            obj_zip = mesh_3d_service.get_3d_asset_path(res["asset_id"], fmt="obj")
            with open(glb_path, "rb") as f:
                self.assertEqual(f.read(4), b"glTF")
            self.assertTrue(obj_zip.endswith("_obj.zip"))

            scene = trimesh.load(glb_path)
            self.assertIsInstance(scene, trimesh.Scene)
            for geom in scene.geometry.values():
                uv = getattr(geom.visual, "uv", None)
                if uv is not None:
                    self.assertTrue(np.all(np.isfinite(uv)))

    def test_retexture_one_part_preserves_other_parts_and_same_seed_deterministic(self):
        res1 = mesh_3d_service.build_part_prop_3d(template="sword", seed=42)
        orig_parts = {p["part"]: p["albedo_b64"] for p in res1["parts"]}

        t0 = time.time()
        res2 = mesh_3d_service.retexture_prop_part(res1["asset_id"], part="grip", material="leather", seed=777)
        elapsed = time.time() - t0
        self.assertLess(elapsed, 1.0)

        new_parts = {p["part"]: p["albedo_b64"] for p in res2["parts"]}
        for pname in ("blade", "guard", "pommel"):
            self.assertEqual(orig_parts[pname], new_parts[pname])

        # Same seed gives identical texture
        res3 = mesh_3d_service.retexture_prop_part(res1["asset_id"], part="grip", material="leather", seed=777)
        self.assertEqual(res2["updated_part"]["albedo_b64"], res3["updated_part"]["albedo_b64"])

    def test_prompt_to_part_lexicon(self):
        parsed = mesh_3d_service.parse_prompt_to_part_assignments("steel sword with leather grip and gold pommel")
        self.assertEqual(parsed["template"], "sword")
        self.assertEqual(parsed["assignments"]["blade"], "steel")
        self.assertEqual(parsed["assignments"]["grip"], "leather")
        self.assertEqual(parsed["assignments"]["pommel"], "steel")

        parsed2 = mesh_3d_service.parse_prompt_to_part_assignments("pink coloured steel wall")
        self.assertEqual(parsed2["template"], "tile")
        self.assertEqual(parsed2["assignments"]["tile"], "steel")
        self.assertEqual(parsed2["color_name"], "pink")
        self.assertIsNotNone(parsed2["color_edit"])

    def test_part_bounding_boxes_connected(self):
        """Every part in multi-part templates must touch or overlap at least one neighbor (<= 0.01m gap)."""
        for tpl in ("sword", "dagger", "axe", "shield", "pistol", "rifle", "chest", "barrel", "crate", "pillar"):
            res = mesh_3d_service.build_part_prop_3d(template=tpl, seed=101)
            glb_path = mesh_3d_service.get_3d_asset_path(res["asset_id"], fmt="glb")
            scene = trimesh.load(glb_path)
            bounds = {k: g.bounds for k, g in scene.geometry.items()}
            names = list(bounds.keys())
            for a in names:
                ba = bounds[a]
                connected = False
                for b in names:
                    if a == b:
                        continue
                    bb = bounds[b]
                    gap = np.maximum(0.0, np.maximum(ba[0] - bb[1], bb[0] - ba[1])).max()
                    if gap <= 0.01:
                        connected = True
                        break
                self.assertTrue(connected, f"Part '{a}' in template '{tpl}' is detached from all other parts!")

    def test_walk_cycle_3d_builds_8_frames(self):
        frames = [_img_to_b64(_make_sample_sprite(color=(80 + i * 15, 120, 200, 255))) for i in range(8)]
        res = mesh_3d_service.build_walk_cycle_3d(frames)
        self.assertEqual(res["frame_count"], 8)
        for frame in res["frames"]:
            glb_path = mesh_3d_service.get_3d_asset_path(frame["asset_id"], fmt="glb")
            with open(glb_path, "rb") as f:
                self.assertEqual(f.read(4), b"glTF")

    def test_edge_cases(self):
        with self.assertRaises(ValueError):
            mesh_3d_service.build_part_prop_3d(template="invalid_xyz")
        with self.assertRaises(FileNotFoundError):
            mesh_3d_service.get_3d_asset_path("../app.py", fmt="glb")


class TestPartBased3DEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        import app as fastapi_app
        cls.client = TestClient(fastapi_app.app)

    def test_templates_build_texture_part_and_validation(self):
        # Unauthenticated generation must be rejected with 401
        unauth = self.client.post("/api/3d/build", json={"template": "sword", "seed": 123})
        self.assertEqual(unauth.status_code, 401)

        login_resp = self.client.post("/auth/login", json={"identifier": "creator", "password": "GameForge@2026"})
        self.assertEqual(login_resp.status_code, 200)
        headers = {"Authorization": f"Bearer {login_resp.json()['token']}"}

        t_resp = self.client.get("/api/3d/templates")
        self.assertEqual(t_resp.status_code, 200)
        self.assertIn("sword", t_resp.json()["templates"])

        b_resp = self.client.post("/api/3d/build", json={"template": "sword", "seed": 123}, headers=headers)
        self.assertEqual(b_resp.status_code, 200)
        aid = b_resp.json()["asset_id"]

        tp_resp = self.client.post("/api/3d/texture_part", json={"asset_id": aid, "part": "grip", "material": "leather", "seed": 99}, headers=headers)
        self.assertEqual(tp_resp.status_code, 200)
        self.assertEqual(tp_resp.json()["updated_part"]["material"], "leather")

        bad_part = self.client.post("/api/3d/texture_part", json={"asset_id": aid, "part": "wings", "material": "leather"}, headers=headers)
        self.assertEqual(bad_part.status_code, 422)

        missing = self.client.post("/api/3d/texture_part", json={"asset_id": "no_such_id", "part": "grip", "material": "leather"}, headers=headers)
        self.assertEqual(missing.status_code, 404)

        dl = self.client.get(f"/api/3d/download/{aid}?fmt=glb", headers=headers)
        self.assertEqual(dl.status_code, 200)
        self.assertEqual(dl.content[:4], b"glTF")


if __name__ == "__main__":
    unittest.main()
