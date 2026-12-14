import os
import time

from backend.models import Scan, User, UserRole
from conftest import register_and_login


def _wait_ready(client):
    for _ in range(60):
        if client.get("/api/health").json().get("ensemble_ready"):
            return
        time.sleep(0.5)
    raise RuntimeError("ModelService did not become ready in time")


def _sample_bytes():
    with open("frontend/public/samples/nih_effusion.png", "rb") as f:
        return f.read()


def test_unauthenticated_scans_return_401(test_client):
    assert test_client.get("/api/scans").status_code == 401
    assert test_client.get("/api/scans/stats").status_code == 401
    assert test_client.get("/api/scans/1").status_code == 401
    assert test_client.get("/api/scans/1/image").status_code == 401
    assert test_client.get("/api/scans/1/gradcam").status_code == 401
    assert test_client.patch("/api/scans/1", json={"notes": "x"}).status_code == 401
    assert test_client.delete("/api/scans/1").status_code == 401


def test_predict_saves_scan_and_returns_scan_id(test_client, auth_headers):
    _wait_ready(test_client)
    resp = test_client.post(
        "/api/predict",
        headers=auth_headers,
        files={"file": ("nih_effusion.png", _sample_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data.get("scan_id"), int)

    scan_id = data["scan_id"]
    detail = test_client.get(f"/api/scans/{scan_id}", headers=auth_headers)
    assert detail.status_code == 200
    assert detail.json()["original_filename"] == "nih_effusion.png"

    stats = test_client.get("/api/scans/stats", headers=auth_headers)
    assert stats.status_code == 200
    assert stats.json()["total_scans"] == 1
    assert stats.json()["scans_last_7_days"] == 1


def test_list_returns_only_current_user_scans_and_cross_user_404(test_client):
    _wait_ready(test_client)
    headers_a = register_and_login(test_client, full_name="User A", email="usera@example.com")
    pred_a = test_client.post(
        "/api/predict",
        headers=headers_a,
        files={"file": ("nih_effusion.png", _sample_bytes(), "image/png")},
    )
    scan_id = pred_a.json()["scan_id"]

    headers_b = register_and_login(test_client, full_name="User B", email="userb@example.com")
    list_b = test_client.get("/api/scans", headers=headers_b)
    assert list_b.status_code == 200
    assert list_b.json()["total"] == 0

    # User B must get 404 (not 403) on all User A scan endpoints
    assert test_client.get(f"/api/scans/{scan_id}", headers=headers_b).status_code == 404
    assert test_client.get(f"/api/scans/{scan_id}/image", headers=headers_b).status_code == 404
    assert test_client.get(f"/api/scans/{scan_id}/gradcam", headers=headers_b).status_code == 404
    assert test_client.patch(f"/api/scans/{scan_id}", headers=headers_b, json={"notes": "hack"}).status_code == 404
    assert test_client.delete(f"/api/scans/{scan_id}", headers=headers_b).status_code == 404


def test_delete_removes_db_row_and_files(test_client, auth_headers):
    _wait_ready(test_client)
    pred = test_client.post(
        "/api/predict",
        headers=auth_headers,
        files={"file": ("nih_effusion.png", _sample_bytes(), "image/png")},
    )
    scan_id = pred.json()["scan_id"]

    with test_client._testing_session_local() as db:
        scan = db.query(Scan).filter(Scan.id == scan_id).first()
        img_abs = os.path.join(test_client._testing_storage_dir, scan.image_path)
        gc_abs = os.path.join(test_client._testing_storage_dir, scan.gradcam_path)
        assert os.path.isfile(img_abs)
        assert os.path.isfile(gc_abs)

    del_resp = test_client.delete(f"/api/scans/{scan_id}", headers=auth_headers)
    assert del_resp.status_code == 200
    assert test_client.get(f"/api/scans/{scan_id}", headers=auth_headers).status_code == 404
    assert not os.path.exists(img_abs)
    assert not os.path.exists(gc_abs)


def test_pagination_and_finding_filter(test_client, auth_headers):
    _wait_ready(test_client)
    for idx in range(3):
        test_client.post(
            "/api/predict",
            headers=auth_headers,
            files={"file": (f"scan_{idx}.png", _sample_bytes(), "image/png")},
        )

    page1 = test_client.get("/api/scans?limit=2&offset=0", headers=auth_headers).json()
    page2 = test_client.get("/api/scans?limit=2&offset=2", headers=auth_headers).json()
    assert page1["total"] == 3
    assert len(page1["items"]) == 2
    assert len(page2["items"]) == 1

    eff = test_client.get("/api/scans?finding=Effusion", headers=auth_headers).json()
    assert eff["total"] == 3
    none_match = test_client.get("/api/scans?finding=Hernia", headers=auth_headers).json()
    assert none_match["total"] == 0


def test_admin_role_endpoint_requires_admin(test_client):
    headers_patient = register_and_login(test_client, full_name="Pat", email="pat@example.com")
    headers_admin = register_and_login(test_client, full_name="Adm", email="adm@example.com")

    with test_client._testing_session_local() as db:
        pat = db.query(User).filter(User.email == "pat@example.com").first()
        adm = db.query(User).filter(User.email == "adm@example.com").first()
        pat_id = pat.id
        adm.role = UserRole.admin
        db.commit()

    # Non-admin gets 403
    forbidden = test_client.patch(
        f"/api/admin/users/{pat_id}/role",
        headers=headers_patient,
        json={"role": "doctor"},
    )
    assert forbidden.status_code == 403

    # Admin can promote user to doctor (must re-login or use existing admin token; get_current_user reads DB role!)
    ok = test_client.patch(
        f"/api/admin/users/{pat_id}/role",
        headers=headers_admin,
        json={"role": "doctor"},
    )
    assert ok.status_code == 200
    assert ok.json()["user"]["role"] == "doctor"


def test_path_traversal_rejected_on_image_endpoint(test_client, auth_headers):
    _wait_ready(test_client)
    pred = test_client.post(
        "/api/predict",
        headers=auth_headers,
        files={"file": ("nih_effusion.png", _sample_bytes(), "image/png")},
    )
    scan_id = pred.json()["scan_id"]

    with test_client._testing_session_local() as db:
        scan = db.query(Scan).filter(Scan.id == scan_id).first()
        scan.image_path = "../../.env"
        db.commit()

    resp = test_client.get(f"/api/scans/{scan_id}/image", headers=auth_headers)
    assert resp.status_code == 400
