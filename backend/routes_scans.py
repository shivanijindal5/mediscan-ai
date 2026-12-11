from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.auth import get_current_user
from backend.database import get_db
from backend.models import (
    AccessAction,
    AccessLog,
    OverallAssessment,
    Scan,
    ScanReview,
    ScanShare,
    ShareStatus,
    User,
    UserRole,
)
from backend.reports import build_scan_report
from backend.routes_auth import limiter
from backend.routes_doctor import mask_email
from backend.storage import delete_scan_files, resolve_scan_file

router = APIRouter(prefix="/api/scans", tags=["scans"])


class ScanNotesUpdate(BaseModel):
    notes: Optional[str] = None


class ShareCreateRequest(BaseModel):
    doctor_id: int


def _get_owned_scan(db: Session, scan_id: int, current_user: User) -> Scan:
    """Return scan only if owned by current_user; return 404 otherwise to prevent ID probing."""
    scan = db.query(Scan).filter(Scan.id == scan_id, Scan.user_id == current_user.id).first()
    if scan is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scan not found.")
    return scan


def _serialize_light(scan: Scan) -> dict:
    return {
        "id": scan.id,
        "created_at": scan.created_at.isoformat() if scan.created_at else None,
        "original_filename": scan.original_filename,
        "top_findings": scan.top_findings or [],
        "is_low_confidence": bool(scan.is_low_confidence),
        "has_gradcam": bool(scan.gradcam_path),
        "notes": scan.notes,
    }


def _serialize_full(scan: Scan) -> dict:
    return {
        "id": scan.id,
        "user_id": scan.user_id,
        "created_at": scan.created_at.isoformat() if scan.created_at else None,
        "original_filename": scan.original_filename,
        "predictions": scan.predictions or [],
        "top_findings": scan.top_findings or [],
        "is_low_confidence": bool(scan.is_low_confidence),
        "input_quality": scan.input_quality,
        "model_version": scan.model_version,
        "notes": scan.notes,
        "has_gradcam": bool(scan.gradcam_path),
    }


@router.get("/stats")
def get_scan_stats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scans = db.query(Scan).filter(Scan.user_id == current_user.id).all()
    now = datetime.now(timezone.utc)
    cutoff_7d = now - timedelta(days=7)

    last_7_days = 0
    low_confidence_count = 0
    finding_counts: Counter = Counter()

    for s in scans:
        created = s.created_at
        if created is not None:
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            if created >= cutoff_7d:
                last_7_days += 1
        if s.is_low_confidence:
            low_confidence_count += 1
        for f in (s.top_findings or []):
            label = f.get("label") or f.get("raw_label")
            if label:
                finding_counts[label] += 1

    most_common = finding_counts.most_common(1)[0][0] if finding_counts else None
    return {
        "total_scans": len(scans),
        "scans_last_7_days": last_7_days,
        "finding_counts": dict(finding_counts),
        "most_common_finding": most_common,
        "low_confidence_count": low_confidence_count,
    }


@router.get("")
def list_scans(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    finding: Optional[str] = Query(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = (
        db.query(Scan)
        .filter(Scan.user_id == current_user.id)
        .order_by(Scan.created_at.desc(), Scan.id.desc())
    )
    all_scans = query.all()

    if finding and finding.strip():
        needle = finding.strip().lower().replace("_", " ")
        filtered = []
        for s in all_scans:
            for f in (s.top_findings or []):
                lbl = str(f.get("label", "")).lower().replace("_", " ")
                raw = str(f.get("raw_label", "")).lower().replace("_", " ")
                if needle == lbl or needle == raw or needle in lbl:
                    filtered.append(s)
                    break
        all_scans = filtered

    total = len(all_scans)
    page_items = all_scans[offset : offset + limit]
    return {
        "items": [_serialize_light(s) for s in page_items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/{scan_id}")
def get_scan(
    scan_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = _get_owned_scan(db, scan_id, current_user)
    return _serialize_full(scan)


@router.get("/{scan_id}/image")
def get_scan_image(
    scan_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = _get_owned_scan(db, scan_id, current_user)
    try:
        abs_path = resolve_scan_file(scan.image_path)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid image path.")
    import os
    if not os.path.isfile(abs_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image file not found.")
    return FileResponse(abs_path)


@router.get("/{scan_id}/gradcam")
def get_scan_gradcam(
    scan_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = _get_owned_scan(db, scan_id, current_user)
    if not scan.gradcam_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Grad-CAM image not available.")
    try:
        abs_path = resolve_scan_file(scan.gradcam_path)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid Grad-CAM path.")
    import os
    if not os.path.isfile(abs_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Grad-CAM file not found.")
    return FileResponse(abs_path, media_type="image/jpeg")


@router.get("/{scan_id}/report")
@limiter.limit("10/minute")
def get_scan_report(
    request: Request,
    scan_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = _get_owned_scan(db, scan_id, current_user)
    pdf_bytes = build_scan_report(scan, current_user)
    date_str = (
        scan.created_at.strftime("%Y%m%d")
        if scan.created_at
        else datetime.now(timezone.utc).strftime("%Y%m%d")
    )
    filename = f"mediscan_report_{scan.id}_{date_str}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.patch("/{scan_id}")
def update_scan_notes(
    scan_id: int,
    payload: ScanNotesUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = _get_owned_scan(db, scan_id, current_user)
    scan.notes = payload.notes
    db.commit()
    db.refresh(scan)
    return _serialize_full(scan)


@router.delete("/{scan_id}")
def delete_scan(
    scan_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = _get_owned_scan(db, scan_id, current_user)
    user_id = scan.user_id
    db.delete(scan)
    db.commit()
    delete_scan_files(user_id, scan_id)
    return {"detail": "Scan deleted.", "id": scan_id}


@router.post("/{scan_id}/shares", status_code=status.HTTP_201_CREATED)
def share_scan_with_doctor(
    scan_id: int,
    payload: ShareCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = _get_owned_scan(db, scan_id, current_user)
    if payload.doctor_id == current_user.id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot share a scan with yourself.")

    doctor = db.query(User).filter(User.id == payload.doctor_id).first()
    if doctor is None or not doctor.is_active or doctor.role != UserRole.doctor:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Target user must be an active doctor.",
        )

    share = (
        db.query(ScanShare)
        .filter(ScanShare.scan_id == scan.id, ScanShare.doctor_id == doctor.id)
        .first()
    )
    now = datetime.now(timezone.utc)
    if share is None:
        share = ScanShare(
            scan_id=scan.id,
            patient_id=current_user.id,
            doctor_id=doctor.id,
            status=ShareStatus.active,
            created_at=now,
        )
        db.add(share)
    else:
        share.status = ShareStatus.active
        share.revoked_at = None
        share.created_at = now

    db.add(AccessLog(scan_id=scan.id, actor_id=current_user.id, action=AccessAction.share))
    db.commit()
    db.refresh(share)
    return {
        "share": {
            "id": share.id,
            "scan_id": share.scan_id,
            "doctor_id": doctor.id,
            "doctor_name": doctor.full_name,
            "masked_email": mask_email(doctor.email),
            "status": share.status.value,
            "created_at": share.created_at.isoformat() if share.created_at else None,
        }
    }


@router.get("/{scan_id}/shares")
def list_scan_shares(
    scan_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = _get_owned_scan(db, scan_id, current_user)
    shares = (
        db.query(ScanShare)
        .filter(ScanShare.scan_id == scan.id, ScanShare.status == ShareStatus.active)
        .order_by(ScanShare.created_at.desc())
        .all()
    )
    return {
        "shares": [
            {
                "id": sh.id,
                "scan_id": sh.scan_id,
                "doctor_id": sh.doctor_id,
                "doctor_name": sh.doctor.full_name if sh.doctor else "Doctor",
                "masked_email": mask_email(sh.doctor.email) if sh.doctor else "***",
                "status": sh.status.value,
                "created_at": sh.created_at.isoformat() if sh.created_at else None,
            }
            for sh in shares
        ]
    }


@router.delete("/{scan_id}/shares/{doctor_id}")
def revoke_scan_share(
    scan_id: int,
    doctor_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = _get_owned_scan(db, scan_id, current_user)
    share = (
        db.query(ScanShare)
        .filter(
            ScanShare.scan_id == scan.id,
            ScanShare.doctor_id == doctor_id,
            ScanShare.status == ShareStatus.active,
        )
        .first()
    )
    if share is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Active share not found.")

    share.status = ShareStatus.revoked
    share.revoked_at = datetime.now(timezone.utc)
    db.add(AccessLog(scan_id=scan.id, actor_id=current_user.id, action=AccessAction.revoke))
    db.commit()
    return {"detail": "Share revoked.", "scan_id": scan.id, "doctor_id": doctor_id}


@router.get("/{scan_id}/reviews")
def list_scan_reviews(
    scan_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = _get_owned_scan(db, scan_id, current_user)
    reviews = (
        db.query(ScanReview)
        .filter(ScanReview.scan_id == scan.id)
        .order_by(ScanReview.updated_at.desc())
        .all()
    )
    return {
        "reviews": [
            {
                "id": r.id,
                "scan_id": r.scan_id,
                "doctor_id": r.doctor_id,
                "doctor_name": r.doctor.full_name if r.doctor else "Doctor",
                "overall_assessment": (
                    r.overall_assessment.value
                    if isinstance(r.overall_assessment, OverallAssessment)
                    else str(r.overall_assessment)
                ),
                "comment": r.comment,
                "finding_reviews": r.finding_reviews or [],
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "updated_at": r.updated_at.isoformat() if r.updated_at else None,
            }
            for r in reviews
        ]
    }


@router.get("/{scan_id}/access-log")
def get_scan_access_log(
    scan_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = _get_owned_scan(db, scan_id, current_user)
    logs = (
        db.query(AccessLog)
        .filter(AccessLog.scan_id == scan.id)
        .order_by(AccessLog.created_at.desc(), AccessLog.id.desc())
        .all()
    )
    return {
        "logs": [
            {
                "id": entry.id,
                "scan_id": entry.scan_id,
                "actor_id": entry.actor_id,
                "actor_name": entry.actor.full_name if entry.actor else "User",
                "actor_role": (
                    entry.actor.role.value
                    if entry.actor and isinstance(entry.actor.role, UserRole)
                    else (str(entry.actor.role) if entry.actor else "unknown")
                ),
                "action": entry.action.value if isinstance(entry.action, AccessAction) else str(entry.action),
                "created_at": entry.created_at.isoformat() if entry.created_at else None,
            }
            for entry in logs
        ]
    }
