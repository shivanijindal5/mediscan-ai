import os
import tempfile
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Ensure SECRET_KEY is set for tests before importing backend modules
os.environ.setdefault("SECRET_KEY", "test-only-secret-key-32-chars-minimum")

from backend.database import Base, get_db  # noqa: E402
from backend.main import app  # noqa: E402
from backend.routes_auth import limiter  # noqa: E402


@contextmanager
def temporary_test_client():
    """Yields a FastAPI TestClient wired to an isolated temporary SQLite DB and STORAGE_DIR."""
    limiter.reset()
    tmpdir = tempfile.TemporaryDirectory()
    db_path = os.path.join(tmpdir.name, "test_mediscan.db")
    storage_dir = os.path.join(tmpdir.name, "storage")
    os.makedirs(storage_dir, exist_ok=True)
    prev_storage = os.environ.get("STORAGE_DIR")
    os.environ["STORAGE_DIR"] = storage_dir

    test_engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            client._testing_session_local = TestingSessionLocal
            client._testing_storage_dir = storage_dir
            yield client
    finally:
        app.dependency_overrides.pop(get_db, None)
        test_engine.dispose()
        if prev_storage is None:
            os.environ.pop("STORAGE_DIR", None)
        else:
            os.environ["STORAGE_DIR"] = prev_storage
        tmpdir.cleanup()


def register_and_login(
    client: TestClient,
    full_name: str = "Test User",
    email: str = "testuser@example.com",
    password: str = "Password123",
) -> dict:
    """Registers a test user (if needed), logs in, and returns Authorization header."""
    client.post(
        "/api/auth/register",
        json={"full_name": full_name, "email": email, "password": password},
    )
    resp = client.post(
        "/api/auth/login",
        json={"email": email, "password": password},
    )
    assert resp.status_code == 200, f"Test login failed: {resp.text}"
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def test_client():
    with temporary_test_client() as client:
        yield client


@pytest.fixture()
def auth_headers(test_client):
    return register_and_login(test_client)
