import os
import time

from backend.models import Scan, User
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


def _create_scan(client, headers):
    _wait_ready(client)
    resp = client.post(
        "/api/predict",
        headers=headers,
        files={"file": ("nih_effusion.png", _sample_bytes(), "image/png")},
    )
    assert resp.status_code == 200
    return resp.json()["scan_id"]


def test_owner_downloads_valid_pdf(test_client, auth_headers):
    scan_id = _create_scan(test_client, auth_headers)
    resp = test_client.get(f"/api/scans/{scan_id}/report", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    disp = resp.headers.get("content-disposition", "")
    assert "attachment" in disp
    assert f"mediscan_report_{scan_id}_" in disp
    assert resp.content.startswith(b"%PDF")


def test_another_user_gets_404_on_report(test_client):
    headers_a = register_and_login(test_client, full_name="Owner A", email="ownera@example.com")
    scan_id = _create_scan(test_client, headers_a)

    headers_b = register_and_login(test_client, full_name="Other B", email="otherb@example.com")
    resp = test_client.get(f"/api/scans/{scan_id}/report", headers=headers_b)
    assert resp.status_code == 404


def test_unauthenticated_gets_401_on_report(test_client):
    resp = test_client.get("/api/scans/1/report")
    assert resp.status_code == 401


def test_nonexistent_scan_id_returns_404(test_client, auth_headers):
    resp = test_client.get("/api/scans/999999/report", headers=auth_headers)
    assert resp.status_code == 404


def test_scan_without_gradcam_still_returns_valid_pdf(test_client, auth_headers):
    scan_id = _create_scan(test_client, auth_headers)
    with test_client._testing_session_local() as db:
        scan = db.query(Scan).filter(Scan.id == scan_id).first()
        if scan.gradcam_path:
            gc_abs = os.path.join(test_client._testing_storage_dir, scan.gradcam_path)
            if os.path.isfile(gc_abs):
                os.remove(gc_abs)
        scan.gradcam_path = None
        db.commit()

    resp = test_client.get(f"/api/scans/{scan_id}/report", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.content.startswith(b"%PDF")


def test_notes_with_markup_and_non_ascii_return_valid_pdf(test_client, auth_headers):
    scan_id = _create_scan(test_client, auth_headers)
    with test_client._testing_session_local() as db:
        user = db.query(User).filter(User.email == "testuser@example.com").first()
        user.full_name = "Shivani — José Müller"
        scan = db.query(Scan).filter(Scan.id == scan_id).first()
        scan.notes = ("Follow-up <tag> & <b>bold</b> check — café naïve.\n" * 60)
        db.commit()

    resp = test_client.get(f"/api/scans/{scan_id}/report", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.content.startswith(b"%PDF")


def test_scan_with_missing_optional_fields_returns_valid_pdf(test_client, auth_headers):
    scan_id = _create_scan(test_client, auth_headers)
    with test_client._testing_session_local() as db:
        scan = db.query(Scan).filter(Scan.id == scan_id).first()
        scan.input_quality = None
        scan.model_version = None
        scan.notes = None
        scan.top_findings = []
        scan.predictions = [
            {"label": "Effusion", "raw_label": "Effusion", "confidence": 0.25, "percentage": 25.0}
        ]
        db.commit()

    resp = test_client.get(f"/api/scans/{scan_id}/report", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.content.startswith(b"%PDF")
