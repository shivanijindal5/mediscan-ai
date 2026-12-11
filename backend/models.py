import enum
from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum as SQLEnum,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship
from backend.database import Base


class UserRole(str, enum.Enum):
    patient = "patient"
    doctor = "doctor"
    admin = "admin"


class ShareStatus(str, enum.Enum):
    active = "active"
    revoked = "revoked"


class OverallAssessment(str, enum.Enum):
    agree = "agree"
    partially_agree = "partially_agree"
    disagree = "disagree"


class FindingVerdict(str, enum.Enum):
    confirmed = "confirmed"
    rejected = "rejected"
    uncertain = "uncertain"


class AccessAction(str, enum.Enum):
    share = "share"
    revoke = "revoke"
    view = "view"
    review = "review"


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(120), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    role = Column(SQLEnum(UserRole), default=UserRole.patient, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    scans = relationship("Scan", back_populates="user", cascade="all, delete-orphan")


class RevokedToken(Base):
    __tablename__ = "revoked_tokens"

    id = Column(Integer, primary_key=True, index=True)
    jti = Column(String(64), unique=True, index=True, nullable=False)
    revoked_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=True)


class Scan(Base):
    __tablename__ = "scans"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True, nullable=False)
    original_filename = Column(String(255), nullable=False)
    image_path = Column(String(512), nullable=False)
    gradcam_path = Column(String(512), nullable=True)
    predictions = Column(JSON, nullable=False)
    top_findings = Column(JSON, nullable=False)
    is_low_confidence = Column(Boolean, default=False, nullable=False)
    input_quality = Column(JSON, nullable=True)
    model_version = Column(String(255), nullable=True)
    notes = Column(Text, nullable=True)

    user = relationship("User", back_populates="scans")
    shares = relationship("ScanShare", back_populates="scan", cascade="all, delete-orphan")
    reviews = relationship("ScanReview", back_populates="scan", cascade="all, delete-orphan")
    access_logs = relationship("AccessLog", back_populates="scan", cascade="all, delete-orphan")


class ScanShare(Base):
    __tablename__ = "scan_shares"
    __table_args__ = (UniqueConstraint("scan_id", "doctor_id", name="uq_scan_doctor_share"),)

    id = Column(Integer, primary_key=True, index=True)
    scan_id = Column(Integer, ForeignKey("scans.id", ondelete="CASCADE"), index=True, nullable=False)
    patient_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    doctor_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    status = Column(SQLEnum(ShareStatus), default=ShareStatus.active, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    revoked_at = Column(DateTime(timezone=True), nullable=True)

    scan = relationship("Scan", back_populates="shares")
    doctor = relationship("User", foreign_keys=[doctor_id])
    patient = relationship("User", foreign_keys=[patient_id])


class ScanReview(Base):
    __tablename__ = "scan_reviews"
    __table_args__ = (UniqueConstraint("scan_id", "doctor_id", name="uq_scan_doctor_review"),)

    id = Column(Integer, primary_key=True, index=True)
    scan_id = Column(Integer, ForeignKey("scans.id", ondelete="CASCADE"), index=True, nullable=False)
    doctor_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    overall_assessment = Column(SQLEnum(OverallAssessment), nullable=False)
    comment = Column(Text, nullable=True)
    finding_reviews = Column(JSON, nullable=False, default=list)

    scan = relationship("Scan", back_populates="reviews")
    doctor = relationship("User", foreign_keys=[doctor_id])


class AccessLog(Base):
    __tablename__ = "access_logs"

    id = Column(Integer, primary_key=True, index=True)
    scan_id = Column(Integer, ForeignKey("scans.id", ondelete="CASCADE"), index=True, nullable=False)
    actor_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    action = Column(SQLEnum(AccessAction), nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    scan = relationship("Scan", back_populates="access_logs")
    actor = relationship("User", foreign_keys=[actor_id])
