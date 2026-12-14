from conftest import register_and_login


def test_register_success(test_client):
    resp = test_client.post(
        "/api/auth/register",
        json={
            "full_name": "Alice Patient",
            "email": "alice@example.com",
            "password": "Password123",
        },
    )
    assert resp.status_code == 201
    user = resp.json()["user"]
    assert user["email"] == "alice@example.com"
    assert user["full_name"] == "Alice Patient"
    assert user["role"] == "patient"
    assert "hashed_password" not in user


def test_register_duplicate_email(test_client):
    payload = {
        "full_name": "Bob Patient",
        "email": "bob@example.com",
        "password": "Password123",
    }
    r1 = test_client.post("/api/auth/register", json=payload)
    assert r1.status_code == 201

    r2 = test_client.post("/api/auth/register", json=payload)
    assert r2.status_code == 400


def test_register_weak_password(test_client):
    for bad_pw in ["short1", "allletters", "12345678"]:
        resp = test_client.post(
            "/api/auth/register",
            json={
                "full_name": "Weak Pw",
                "email": f"weak_{bad_pw}@example.com",
                "password": bad_pw,
            },
        )
        assert resp.status_code == 422


def test_register_cannot_set_admin_or_doctor_role(test_client):
    for role in ["admin", "doctor"]:
        resp = test_client.post(
            "/api/auth/register",
            json={
                "full_name": "Role Escalation",
                "email": f"{role}@example.com",
                "password": "Password123",
                "role": role,
            },
        )
        assert resp.status_code == 403


def test_login_success_and_failure(test_client):
    test_client.post(
        "/api/auth/register",
        json={
            "full_name": "Carol Patient",
            "email": "carol@example.com",
            "password": "Password123",
        },
    )

    ok = test_client.post(
        "/api/auth/login",
        json={"email": "carol@example.com", "password": "Password123"},
    )
    assert ok.status_code == 200
    data = ok.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert "refresh_token" in ok.cookies

    bad_pw = test_client.post(
        "/api/auth/login",
        json={"email": "carol@example.com", "password": "WrongPassword1"},
    )
    bad_email = test_client.post(
        "/api/auth/login",
        json={"email": "nobody@example.com", "password": "Password123"},
    )
    assert bad_pw.status_code == 401
    assert bad_email.status_code == 401
    assert bad_pw.json()["detail"] == "Invalid email or password"
    assert bad_email.json()["detail"] == "Invalid email or password"


def test_auth_me_with_and_without_token(test_client):
    unauth = test_client.get("/api/auth/me")
    assert unauth.status_code == 401

    headers = register_and_login(test_client, email="me@example.com")
    authed = test_client.get("/api/auth/me", headers=headers)
    assert authed.status_code == 200
    assert authed.json()["user"]["email"] == "me@example.com"


def test_logout_then_refresh_fails(test_client):
    register_and_login(test_client, email="logout@example.com")

    refresh_ok = test_client.post("/api/auth/refresh")
    assert refresh_ok.status_code == 200
    assert "access_token" in refresh_ok.json()

    logout_resp = test_client.post("/api/auth/logout")
    assert logout_resp.status_code == 200

    refresh_after_logout = test_client.post("/api/auth/refresh")
    assert refresh_after_logout.status_code == 401


def test_predict_returns_401_without_token(test_client):
    resp = test_client.post(
        "/api/predict",
        files={"file": ("dummy.png", b"not-even-needed", "image/png")},
    )
    assert resp.status_code == 401
