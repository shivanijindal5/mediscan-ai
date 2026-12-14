from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.auth import require_role
from backend.database import get_db
from backend.models import User, UserRole
from backend.routes_auth import UserOut

router = APIRouter(prefix="/api/admin", tags=["admin"])


class RoleUpdateRequest(BaseModel):
    role: UserRole


@router.get("/users")
def list_users(
    _admin: User = Depends(require_role(UserRole.admin)),
    db: Session = Depends(get_db),
):
    users = db.query(User).order_by(User.id.asc()).all()
    return {"users": [UserOut.from_user(u) for u in users]}


@router.patch("/users/{user_id}/role")
def update_user_role(
    user_id: int,
    payload: RoleUpdateRequest,
    _admin: User = Depends(require_role(UserRole.admin)),
    db: Session = Depends(get_db),
):
    target_user = db.query(User).filter(User.id == user_id).first()
    if target_user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    target_user.role = payload.role
    db.commit()
    db.refresh(target_user)
    return {"user": UserOut.from_user(target_user)}
