import time

from backend.models import AccessLog, ScanReview, ScanShare, User, UserRole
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


def _set_user_role(client, email, role, is_active=True):
    db = client._testing_session_local()
    try:
        user = db.query(User).filter(User.email == email).first()
        assert user is not None
        user.role = role
        user.is_active = is_active
        db.commit()
        db.refresh(user)
        return user.id
    finally:
        db.close()


def test_doctor_search_security_and_validation(test_client):
    patient_headers = register_and_login(
        test_client, full_name="Alice Patient", email="alice_search@example.com"
    )
    register_and_login(test_client, full_name="Dr. Bob", email="bob_doc@example.com")
    _set_user_role(test_client, "bob_doc@example.com", UserRole.doctor)

    register_and_login(test_client, full_name="Bob NonDoctor", email="bob_patient@example.com")
    register_and_login(test_client, full_name="Dr. Inactive", email="inactive_doc@example.com")
    _set_user_role(test_client, "inactive_doc@example.com", UserRole.doctor, is_active=False)

    # Query shorter than 3 chars rejected
    short_resp = test_client.get("/api/doctors?query=bo", headers=patient_headers)
    assert short_resp.status_code == 422

    # Valid query returns only active doctors, masked email, no password hashes
    resp = test_client.get("/api/doctors?query=Bob", headers=patient_headers)
    assert resp.status_code == 200
    doctors = resp.json()["doctors"]
    assert len(doctors) == 1
    doc = doctors[0]
    assert doc["full_name"] == "Dr. Bob"
    assert "hashed_password" not in doc
    assert "email" not in doc
    assert "masked_email" in doc
    assert doc["masked_email"] != "bob_doc@example.com"


def test_share_validation_and_patient_isolation(test_client):
    patient_a = register_and_login(test_client, full_name="Patient A", email="pa_share@example.com")
    patient_b = register_and_login(test_client, full_name="Patient B", email="pb_share@example.com")
    register_and_login(test_client, full_name="Dr. Active", email="doc_active@example.com")
    doc_id = _set_user_role(test_client, "doc_active@example.com", UserRole.doctor)

    register_and_login(test_client, full_name="Dr. Off", email="doc_off@example.com")
    off_doc_id = _set_user_role(test_client, "doc_off@example.com", UserRole.doctor, is_active=False)

    # Get patient A id and patient B id
    pa_id = test_client.get("/api/auth/me", headers=patient_a).json()["user"]["id"]
    pb_id = test_client.get("/api/auth/me", headers=patient_b).json()["user"]["id"]

    scan_id = _create_scan(test_client, patient_a)

    # Sharing with yourself is rejected
    self_resp = test_client.post(
        f"/api/scans/{scan_id}/shares", json={"doctor_id": pa_id}, headers=patient_a
    )
    assert self_resp.status_code == 400

    # Sharing with a non-doctor is rejected
    nondoc_resp = test_client.post(
        f"/api/scans/{scan_id}/shares", json={"doctor_id": pb_id}, headers=patient_a
    )
    assert nondoc_resp.status_code == 400

    # Sharing with an inactive doctor is rejected
    off_resp = test_client.post(
        f"/api/scans/{scan_id}/shares", json={"doctor_id": off_doc_id}, headers=patient_a
    )
    assert off_resp.status_code == 400

    # Patient B (non-owner) gets 404 on share / list shares / revoke / reviews / access-log
    assert (
        test_client.post(
            f"/api/scans/{scan_id}/shares", json={"doctor_id": doc_id}, headers=patient_b
        ).status_code
        == 404
    )
    assert test_client.get(f"/api/scans/{scan_id}/shares", headers=patient_b).status_code == 404
    assert (
        test_client.delete(f"/api/scans/{scan_id}/shares/{doc_id}", headers=patient_b).status_code
        == 404
    )
    assert test_client.get(f"/api/scans/{scan_id}/reviews", headers=patient_b).status_code == 404
    assert test_client.get(f"/api/scans/{scan_id}/access-log", headers=patient_b).status_code == 404


def test_doctor_access_review_revoke_reshare_and_audit_log(test_client):
    patient_headers = register_and_login(
        test_client, full_name="Patient Zero", email="pzero@example.com"
    )
    doc1_headers = register_and_login(
        test_client, full_name="Dr. One", email="doc1@example.com"
    )
    doc1_id = _set_user_role(test_client, "doc1@example.com", UserRole.doctor)

    doc2_headers = register_and_login(
        test_client, full_name="Dr. Two", email="doc2@example.com"
    )
    _set_user_role(test_client, "doc2@example.com", UserRole.doctor)

    scan_id = _create_scan(test_client, patient_headers)
    # Add private patient notes
    patch_resp = test_client.patch(
        f"/api/scans/{scan_id}",
        json={"notes": "Private patient note should never leak"},
        headers=patient_headers,
    )
    assert patch_resp.status_code == 200

    # Patient role gets 403 on /api/doctor/*
    assert test_client.get("/api/doctor/stats", headers=patient_headers).status_code == 403
    assert test_client.get("/api/doctor/shared-scans", headers=patient_headers).status_code == 403

    # Doctor with NO share gets 404 on details, image, gradcam, and review
    assert (
        test_client.get(f"/api/doctor/shared-scans/{scan_id}", headers=doc2_headers).status_code
        == 404
    )
    assert (
        test_client.get(
            f"/api/doctor/shared-scans/{scan_id}/image", headers=doc2_headers
        ).status_code
        == 404
    )
    assert (
        test_client.get(
            f"/api/doctor/shared-scans/{scan_id}/gradcam", headers=doc2_headers
        ).status_code
        == 404
    )
    assert (
        test_client.put(
            f"/api/doctor/shared-scans/{scan_id}/review",
            json={"overall_assessment": "agree", "comment": "No access", "finding_reviews": []},
            headers=doc2_headers,
        ).status_code
        == 404
    )

    # Share with Dr. One
    share_resp = test_client.post(
        f"/api/scans/{scan_id}/shares",
        json={"doctor_id": doc1_id},
        headers=patient_headers,
    )
    assert share_resp.status_code == 201
    assert share_resp.json()["share"]["doctor_id"] == doc1_id

    # Dr. One sees scan in list & stats, and no patient email or notes leak
    stats = test_client.get("/api/doctor/stats", headers=doc1_headers).json()
    assert stats["total_shared"] == 1
    assert stats["pending_count"] == 1
    assert stats["reviewed_count"] == 0

    list_resp = test_client.get("/api/doctor/shared-scans", headers=doc1_headers)
    assert list_resp.status_code == 200
    items = list_resp.json()["items"]
    assert len(items) == 1
    assert items[0]["scan_id"] == scan_id
    assert items[0]["patient_name"] == "Patient Zero"
    assert "pzero@example.com" not in str(items[0])

    # Dr. One fetches details, image, gradcam
    detail_resp = test_client.get(f"/api/doctor/shared-scans/{scan_id}", headers=doc1_headers)
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["patient_name"] == "Patient Zero"
    assert "notes" not in detail
    assert "pzero@example.com" not in str(detail)

    img_resp = test_client.get(f"/api/doctor/shared-scans/{scan_id}/image", headers=doc1_headers)
    assert img_resp.status_code == 200
    gc_resp = test_client.get(f"/api/doctor/shared-scans/{scan_id}/gradcam", headers=doc1_headers)
    assert gc_resp.status_code == 200

    # Dr. Two still cannot see it
    assert (
        test_client.get(f"/api/doctor/shared-scans/{scan_id}", headers=doc2_headers).status_code
        == 404
    )

    # Review validation: invalid assessment, invalid verdict, comment > 2000 chars
    bad_assess = test_client.put(
        f"/api/doctor/shared-scans/{scan_id}/review",
        json={"overall_assessment": "invalid", "comment": "ok", "finding_reviews": []},
        headers=doc1_headers,
    )
    assert bad_assess.status_code == 422

    bad_verdict = test_client.put(
        f"/api/doctor/shared-scans/{scan_id}/review",
        json={
            "overall_assessment": "agree",
            "comment": "ok",
            "finding_reviews": [{"finding": "Effusion", "verdict": "maybe"}],
        },
        headers=doc1_headers,
    )
    assert bad_verdict.status_code == 422

    too_long = test_client.put(
        f"/api/doctor/shared-scans/{scan_id}/review",
        json={
            "overall_assessment": "agree",
            "comment": "x" * 2001,
            "finding_reviews": [],
        },
        headers=doc1_headers,
    )
    assert too_long.status_code == 422

    # Create review
    rev_create = test_client.put(
        f"/api/doctor/shared-scans/{scan_id}/review",
        json={
            "overall_assessment": "partially_agree",
            "comment": "Initial clinical note.",
            "finding_reviews": [{"finding": "Effusion", "verdict": "confirmed"}],
        },
        headers=doc1_headers,
    )
    assert rev_create.status_code == 200
    assert rev_create.json()["review"]["overall_assessment"] == "partially_agree"

    # Update review (must still be only 1 row in DB)
    rev_update = test_client.put(
        f"/api/doctor/shared-scans/{scan_id}/review",
        json={
            "overall_assessment": "agree",
            "comment": "Updated clinical note.",
            "finding_reviews": [{"finding": "Effusion", "verdict": "confirmed"}],
        },
        headers=doc1_headers,
    )
    assert rev_update.status_code == 200
    assert rev_update.json()["review"]["comment"] == "Updated clinical note."

    db = test_client._testing_session_local()
    try:
        review_count = (
            db.query(ScanReview)
            .filter(ScanReview.scan_id == scan_id, ScanReview.doctor_id == doc1_id)
            .count()
        )
        assert review_count == 1
    finally:
        db.close()

    # Revoke access
    revoke_resp = test_client.delete(
        f"/api/scans/{scan_id}/shares/{doc1_id}", headers=patient_headers
    )
    assert revoke_resp.status_code == 200

    # Doctor immediately loses access (404)
    assert (
        test_client.get(f"/api/doctor/shared-scans/{scan_id}", headers=doc1_headers).status_code
        == 404
    )
    assert (
        test_client.get(
            f"/api/doctor/shared-scans/{scan_id}/image", headers=doc1_headers
        ).status_code
        == 404
    )
    assert (
        test_client.get(
            f"/api/doctor/shared-scans/{scan_id}/gradcam", headers=doc1_headers
        ).status_code
        == 404
    )

    # Review remains visible to the patient
    patient_reviews = test_client.get(f"/api/scans/{scan_id}/reviews", headers=patient_headers)
    assert patient_reviews.status_code == 200
    revs = patient_reviews.json()["reviews"]
    assert len(revs) == 1
    assert revs[0]["comment"] == "Updated clinical note."

    # Re-sharing reactivates the existing row without creating a duplicate
    reshare_resp = test_client.post(
        f"/api/scans/{scan_id}/shares",
        json={"doctor_id": doc1_id},
        headers=patient_headers,
    )
    assert reshare_resp.status_code == 201
    db = test_client._testing_session_local()
    try:
        share_count = (
            db.query(ScanShare)
            .filter(ScanShare.scan_id == scan_id, ScanShare.doctor_id == doc1_id)
            .count()
        )
        assert share_count == 1
    finally:
        db.close()

    # Access log records share, view, review, and revoke
    log_resp = test_client.get(f"/api/scans/{scan_id}/access-log", headers=patient_headers)
    assert log_resp.status_code == 200
    actions = {entry["action"] for entry in log_resp.json()["logs"]}
    assert {"share", "view", "review", "revoke"}.issubset(actions)


def test_admin_users_list_and_role_update(test_client):
    patient_headers = register_and_login(
        test_client, full_name="Regular User", email="reguser@example.com"
    )
    admin_headers = register_and_login(
        test_client, full_name="Admin User", email="adminuser@example.com"
    )
    _set_user_role(test_client, "adminuser@example.com", UserRole.admin)

    reg_id = test_client.get("/api/auth/me", headers=patient_headers).json()["user"]["id"]

    # Non-admin gets 403 on GET /api/admin/users and PATCH /api/admin/users/{id}/role
    assert test_client.get("/api/admin/users", headers=patient_headers).status_code == 403
    assert (
        test_client.patch(
            f"/api/admin/users/{reg_id}/role",
            json={"role": "doctor"},
            headers=patient_headers,
        ).status_code
        == 403
    )

    # Admin can list users and promote to doctor
    list_resp = test_client.get("/api/admin/users", headers=admin_headers)
    assert list_resp.status_code == 200
    users = list_resp.json()["users"]
    assert any(u["email"] == "reguser@example.com" for u in users)

    patch_resp = test_client.patch(
        f"/api/admin/users/{reg_id}/role",
        json={"role": "doctor"},
        headers=admin_headers,
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["user"]["role"] == "doctor"
