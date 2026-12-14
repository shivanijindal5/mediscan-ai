import os
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from backend.auth import get_current_user, require_role
from backend.database import get_db
from backend.models import (
    AccessAction,
    AccessLog,
    FindingVerdict,
    OverallAssessment,
    Scan,
    ScanReview,
    ScanShare,
    ShareStatus,
    User,
    UserRole,
)
from backend.storage import resolve_scan_file
from ml.ensemble import TARGET_PATHOLOGIES

doctors_search_router = APIRouter(prefix="/api", tags=["doctors"])
doctor_router = APIRouter(
    prefix="/api/doctor",
    tags=["doctor"],
    dependencies=[Depends(require_role(UserRole.doctor))],
)

KNOWN_FINDINGS_NORM = {p.replace("_", " ").lower() for p in TARGET_PATHOLOGIES}


def mask_email(email: str) -> str:
    if "@" not in email:
        return "***"
    local, domain = email.split("@", 1)
    if len(local) <= 1:
        masked_local = "*"
    elif len(local) == 2:
        masked_local = local[0] + "*"
    else:
        masked_local = local[0] + "***" + local[-1]
    return f"{masked_local}@{domain}"


class FindingReviewItem(BaseModel):
    finding: str = Field(..., min_length=1, max_length=100)
    verdict: FindingVerdict


class ScanReviewUpsert(BaseModel):
    overall_assessment: OverallAssessment
    comment: Optional[str] = Field(default=None, max_length=2000)
    finding_reviews: List[FindingReviewItem] = Field(default_factory=list)

    @field_validator("comment")
    @classmethod
    def sanitize_comment(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if len(cleaned) > 2000:
            raise ValueError("Comment must be at most 2000 characters.")
        return cleaned or None


def _get_active_share(db: Session, scan_id: int, doctor_id: int) -> tuple[ScanShare, Scan]:
    share = (
        db.query(ScanShare)
        .filter(
            ScanShare.scan_id == scan_id,
            ScanShare.doctor_id == doctor_id,
            ScanShare.status == ShareStatus.active,
        )
        .first()
    )
    if share is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Shared scan not found.")
    scan = db.query(Scan).filter(Scan.id == scan_id).first()
    if scan is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Shared scan not found.")
    return share, scan


def _serialize_review(review: ScanReview) -> dict:
    return {
        "id": review.id,
        "scan_id": review.scan_id,
        "doctor_id": review.doctor_id,
        "doctor_name": review.doctor.full_name if review.doctor else "Doctor",
        "overall_assessment": (
            review.overall_assessment.value
            if isinstance(review.overall_assessment, OverallAssessment)
            else str(review.overall_assessment)
        ),
        "comment": review.comment,
        "finding_reviews": review.finding_reviews or [],
        "created_at": review.created_at.isoformat() if review.created_at else None,
        "updated_at": review.updated_at.isoformat() if review.updated_at else None,
    }


@doctors_search_router.get("/doctors")
def search_doctors(
    query: str = Query(..., min_length=3, max_length=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = query.strip()
    if len(q) < 3:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Query must be at least 3 characters.",
        )

    doctors = (
        db.query(User)
        .filter(User.role == UserRole.doctor, User.is_active == True)  # noqa: E712
        .all()
    )
    q_lower = q.lower()
    matches = []
    for doc in doctors:
        if q_lower in doc.full_name.lower() or q_lower == doc.email.lower():
            matches.append({
                "id": doc.id,
                "full_name": doc.full_name,
                "masked_email": mask_email(doc.email),
            })
        if len(matches) >= 10:
            break
    return {"doctors": matches}


@doctor_router.get("/stats")
def get_doctor_stats(
    current_user: User = Depends(require_role(UserRole.doctor)),
    db: Session = Depends(get_db),
):
    active_shares = (
        db.query(ScanShare)
        .filter(ScanShare.doctor_id == current_user.id, ScanShare.status == ShareStatus.active)
        .all()
    )
    shared_scan_ids = {s.scan_id for s in active_shares}
    reviewed_ids = {
        r.scan_id
        for r in db.query(ScanReview).filter(ScanReview.doctor_id == current_user.id).all()
        if r.scan_id in shared_scan_ids
    }
    total_shared = len(shared_scan_ids)
    reviewed_count = len(reviewed_ids)
    return {
        "total_shared": total_shared,
        "reviewed_count": reviewed_count,
        "pending_count": total_shared - reviewed_count,
    }


@doctor_router.get("/shared-scans")
def list_shared_scans(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    reviewed: Optional[bool] = Query(None),
    current_user: User = Depends(require_role(UserRole.doctor)),
    db: Session = Depends(get_db),
):
    shares = (
        db.query(ScanShare)
        .filter(ScanShare.doctor_id == current_user.id, ScanShare.status == ShareStatus.active)
        .order_by(ScanShare.created_at.desc(), ScanShare.id.desc())
        .all()
    )
    my_reviews = {
        r.scan_id: r
        for r in db.query(ScanReview).filter(ScanReview.doctor_id == current_user.id).all()
    }

    items = []
    for sh in shares:
        scan = sh.scan
        if scan is None:
            continue
        is_rev = scan.id in my_reviews
        if reviewed is not None and is_rev != reviewed:
            continue
        patient_name = scan.user.full_name if scan.user else "Patient"
        items.append({
            "scan_id": scan.id,
            "created_at": scan.created_at.isoformat() if scan.created_at else None,
            "shared_at": sh.created_at.isoformat() if sh.created_at else None,
            "patient_name": patient_name,
            "original_filename": scan.original_filename,
            "top_findings": scan.top_findings or [],
            "is_low_confidence": bool(scan.is_low_confidence),
            "reviewed_by_me": is_rev,
            "has_gradcam": bool(scan.gradcam_path),
        })

    total = len(items)
    return {
        "items": items[offset : offset + limit],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@doctor_router.get("/shared-scans/{scan_id}")
def get_shared_scan_detail(
    scan_id: int,
    current_user: User = Depends(require_role(UserRole.doctor)),
    db: Session = Depends(get_db),
):
    _, scan = _get_active_share(db, scan_id, current_user.id)

    db.add(AccessLog(scan_id=scan.id, actor_id=current_user.id, action=AccessAction.view))
    db.commit()

    my_review = (
        db.query(ScanReview)
        .filter(ScanReview.scan_id == scan.id, ScanReview.doctor_id == current_user.id)
        .first()
    )
    patient_name = scan.user.full_name if scan.user else "Patient"

    # Never expose patient email or private patient notes to doctor
    return {
        "id": scan.id,
        "created_at": scan.created_at.isoformat() if scan.created_at else None,
        "patient_name": patient_name,
        "original_filename": scan.original_filename,
        "predictions": scan.predictions or [],
        "top_findings": scan.top_findings or [],
        "is_low_confidence": bool(scan.is_low_confidence),
        "input_quality": scan.input_quality,
        "model_version": scan.model_version,
        "has_gradcam": bool(scan.gradcam_path),
        "my_review": _serialize_review(my_review) if my_review else None,
    }


@doctor_router.get("/shared-scans/{scan_id}/image")
def get_shared_scan_image(
    scan_id: int,
    current_user: User = Depends(require_role(UserRole.doctor)),
    db: Session = Depends(get_db),
):
    _, scan = _get_active_share(db, scan_id, current_user.id)
    try:
        abs_path = resolve_scan_file(scan.image_path)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid image path.")
    if not os.path.isfile(abs_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image file not found.")
    return FileResponse(abs_path)


@doctor_router.get("/shared-scans/{scan_id}/gradcam")
def get_shared_scan_gradcam(
    scan_id: int,
    current_user: User = Depends(require_role(UserRole.doctor)),
    db: Session = Depends(get_db),
):
    _, scan = _get_active_share(db, scan_id, current_user.id)
    if not scan.gradcam_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Grad-CAM image not available.")
    try:
        abs_path = resolve_scan_file(scan.gradcam_path)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid Grad-CAM path.")
    if not os.path.isfile(abs_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Grad-CAM file not found.")
    return FileResponse(abs_path, media_type="image/jpeg")


@doctor_router.put("/shared-scans/{scan_id}/review")
def upsert_scan_review(
    scan_id: int,
    payload: ScanReviewUpsert,
    current_user: User = Depends(require_role(UserRole.doctor)),
    db: Session = Depends(get_db),
):
    _, scan = _get_active_share(db, scan_id, current_user.id)

    allowed_findings = set(KNOWN_FINDINGS_NORM)
    for p in (scan.predictions or []):
        if p.get("label"):
            allowed_findings.add(str(p["label"]).replace("_", " ").lower())
        if p.get("raw_label"):
            allowed_findings.add(str(p["raw_label"]).replace("_", " ").lower())

    serialized_findings = []
    for item in payload.finding_reviews:
        norm_f = item.finding.strip().replace("_", " ").lower()
        if norm_f not in allowed_findings:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Unknown finding name: {item.finding}",
            )
        serialized_findings.append({
            "finding": item.finding.strip(),
            "verdict": item.verdict.value,
        })

    review = (
        db.query(ScanReview)
        .filter(ScanReview.scan_id == scan.id, ScanReview.doctor_id == current_user.id)
        .first()
    )
    now = datetime.now(timezone.utc)
    if review is None:
        review = ScanReview(
            scan_id=scan.id,
            doctor_id=current_user.id,
            overall_assessment=payload.overall_assessment,
            comment=payload.comment,
            finding_reviews=serialized_findings,
            created_at=now,
            updated_at=now,
        )
        db.add(review)
    else:
        review.overall_assessment = payload.overall_assessment
        review.comment = payload.comment
        review.finding_reviews = serialized_findings
        review.updated_at = now

    db.add(AccessLog(scan_id=scan.id, actor_id=current_user.id, action=AccessAction.review))
    db.commit()
    db.refresh(review)
    return {"review": _serialize_review(review)}
