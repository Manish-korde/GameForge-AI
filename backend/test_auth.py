import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class TestAuthAndAuthorization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import auth_service
        cls.orig_db_path = auth_service.DEFAULT_DB_PATH
        cls.orig_env_db = os.environ.get("GAMEFORGE_AUTH_DB")
        cls.tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        cls.tmp_db.close()
        os.environ["GAMEFORGE_AUTH_DB"] = cls.tmp_db.name
        auth_service.DEFAULT_DB_PATH = cls.tmp_db.name
        auth_service.init_auth_db()
        from fastapi.testclient import TestClient
        import app as fastapi_app
        cls.client_cls = TestClient
        cls.app = fastapi_app.app
        cls.auth_service = auth_service

    @classmethod
    def tearDownClass(cls):
        cls.auth_service.DEFAULT_DB_PATH = cls.orig_db_path
        if cls.orig_env_db is None:
            os.environ.pop("GAMEFORGE_AUTH_DB", None)
        else:
            os.environ["GAMEFORGE_AUTH_DB"] = cls.orig_env_db
        cls.auth_service.init_auth_db()
        try:
            os.remove(cls.tmp_db.name)
        except Exception:
            pass

    def test_protected_endpoints_reject_unauthenticated(self):
        c = self.client_cls(self.app)
        self.assertEqual(c.get("/auth/me").status_code, 401)
        self.assertEqual(c.get("/auth/users").status_code, 401)
        self.assertEqual(c.post("/generate_concept", json={"prompt": "knight"}).status_code, 401)
        self.assertEqual(c.post("/dcgan/generate_character", data={"count": "2"}).status_code, 401)
        self.assertEqual(c.post("/api/3d/build", json={"template": "sword"}).status_code, 401)

    def test_register_login_logout_revocation_and_rbac(self):
        c = self.client_cls(self.app)
        # Register new user
        reg = c.post("/auth/register", json={
            "username": "alice_dev",
            "email": "alice@example.com",
            "password": "StrongPassword1"
        })
        self.assertEqual(reg.status_code, 200)
        alice_tok = reg.json()["token"]
        self.assertEqual(reg.json()["user"]["role"], "creator")
        self.assertIn("gf_token", reg.cookies)

        # Duplicate registration blocked (409)
        dup = c.post("/auth/register", json={
            "username": "alice_dev",
            "email": "alice@example.com",
            "password": "StrongPassword1"
        })
        self.assertEqual(dup.status_code, 409)

        # Wrong password rejected (401)
        bad = c.post("/auth/login", json={"identifier": "alice_dev", "password": "WrongPassword"})
        self.assertEqual(bad.status_code, 401)

        # Authenticated creator can access /auth/me & save asset, but NOT /auth/users (403)
        me = c.get("/auth/me", headers={"Authorization": f"Bearer {alice_tok}"})
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.json()["user"]["username"], "alice_dev")

        rbac_denied = c.get("/auth/users", headers={"Authorization": f"Bearer {alice_tok}"})
        self.assertEqual(rbac_denied.status_code, 403)

        # Ownership / IDOR test on /api/library
        created = c.post("/api/library", json={
            "title": "Alice Sword",
            "asset_type": "3D Prop",
            "model_name": "Texture cDCGAN"
        }, headers={"Authorization": f"Bearer {alice_tok}"})
        self.assertEqual(created.status_code, 200)
        item_id = created.json()["item"]["id"]

        # Another creator logs in and cannot delete Alice's item (403)
        c2 = self.client_cls(self.app)
        bob_login = c2.post("/auth/login", json={"identifier": "creator", "password": "GameForge@2026"})
        self.assertEqual(bob_login.status_code, 200)
        bob_tok = bob_login.json()["token"]
        idor = c2.delete(f"/api/library/{item_id}", headers={"Authorization": f"Bearer {bob_tok}"})
        self.assertEqual(idor.status_code, 403)

        # Admin can view users (200)
        admin_login = c2.post("/auth/login", json={"identifier": "admin", "password": "AdminForge@2026"})
        self.assertEqual(admin_login.status_code, 200)
        admin_tok = admin_login.json()["token"]
        users_resp = c2.get("/auth/users", headers={"Authorization": f"Bearer {admin_tok}"})
        self.assertEqual(users_resp.status_code, 200)
        self.assertGreaterEqual(len(users_resp.json()["users"]), 3)

        # Alice logs out -> her existing JWT must be rejected immediately (401)
        out = c.post("/auth/logout", headers={"Authorization": f"Bearer {alice_tok}"})
        self.assertEqual(out.status_code, 200)
        after_logout = c.get("/auth/me", headers={"Authorization": f"Bearer {alice_tok}"})
        self.assertEqual(after_logout.status_code, 401)


if __name__ == "__main__":
    unittest.main()
