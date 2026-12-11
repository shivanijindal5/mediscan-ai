import base64
import os
import re
import shutil
import uuid
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


def get_storage_root() -> str:
    root = os.getenv("STORAGE_DIR", "./backend/storage")
    return os.path.realpath(root)


def sanitize_filename(filename: Optional[str]) -> str:
    base = os.path.basename(filename or "scan.png")
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return (cleaned or "scan.png")[:180]


def _ext_from_filename(filename: str) -> str:
    _, ext = os.path.splitext(filename)
    ext_lower = ext.lower()
    if ext_lower in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        return ext_lower
    return ".png"


def save_scan_files(
    user_id: int,
    scan_id: int,
    image_bytes: bytes,
    original_filename: str,
    gradcam_b64: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    """Save uploaded image and optional Grad-CAM image under STORAGE_DIR/scans/<user_id>/<scan_id>/."""
    storage_root = get_storage_root()
    scan_dir = os.path.realpath(os.path.join(storage_root, "scans", str(user_id), str(scan_id)))
    if not scan_dir.startswith(storage_root + os.sep):
        raise ValueError("Invalid storage directory path.")
    os.makedirs(scan_dir, exist_ok=True)

    ext = _ext_from_filename(original_filename)
    img_rel = os.path.join("scans", str(user_id), str(scan_id), f"{uuid.uuid4().hex}{ext}")
    img_abs = os.path.realpath(os.path.join(storage_root, img_rel))
    with open(img_abs, "wb") as f:
        f.write(image_bytes)

    gradcam_rel = None
    if gradcam_b64:
        b64_payload = gradcam_b64.split(",", 1)[1] if "," in gradcam_b64 else gradcam_b64
        gradcam_bytes = base64.b64decode(b64_payload)
        gradcam_rel = os.path.join("scans", str(user_id), str(scan_id), f"{uuid.uuid4().hex}_gradcam.jpg")
        gradcam_abs = os.path.realpath(os.path.join(storage_root, gradcam_rel))
        with open(gradcam_abs, "wb") as f:
            f.write(gradcam_bytes)

    return img_rel, gradcam_rel


def resolve_scan_file(rel_or_abs_path: str) -> str:
    """Resolve a stored relative path and verify it stays strictly inside STORAGE_DIR."""
    if not rel_or_abs_path:
        raise ValueError("Empty file path.")
    storage_root = get_storage_root()
    if os.path.isabs(rel_or_abs_path):
        candidate = os.path.realpath(rel_or_abs_path)
    else:
        candidate = os.path.realpath(os.path.join(storage_root, rel_or_abs_path))
    if not candidate.startswith(storage_root + os.sep):
        raise ValueError("Path traversal detected outside STORAGE_DIR.")
    return candidate


def delete_scan_files(user_id: int, scan_id: int) -> None:
    storage_root = get_storage_root()
    scan_dir = os.path.realpath(os.path.join(storage_root, "scans", str(user_id), str(scan_id)))
    if scan_dir.startswith(storage_root + os.sep) and os.path.isdir(scan_dir):
        shutil.rmtree(scan_dir, ignore_errors=True)
