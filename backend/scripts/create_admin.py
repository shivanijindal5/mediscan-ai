import argparse
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.auth import hash_password, validate_password_strength  # noqa: E402
from backend.database import Base, SessionLocal, engine  # noqa: E402
from backend.models import User, UserRole  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Create or promote an admin user in MediScan DB.")
    parser.add_argument("--email", default=os.getenv("ADMIN_EMAIL"), help="Admin email (or set ADMIN_EMAIL)")
    parser.add_argument("--password", default=os.getenv("ADMIN_PASSWORD"), help="Admin password if creating (or set ADMIN_PASSWORD)")
    parser.add_argument("--full-name", default=os.getenv("ADMIN_NAME", "MediScan Admin"), help="Full name if creating")
    args = parser.parse_args()

    if not args.email:
        raise SystemExit("Error: --email or ADMIN_EMAIL is required.")

    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        email = args.email.strip().lower()
        user = db.query(User).filter(User.email == email).first()
        if user is not None:
            user.role = UserRole.admin
            db.commit()
            print(f"Promoted existing user '{email}' (id={user.id}) to admin.")
        else:
            if not args.password:
                raise SystemExit("Error: --password or ADMIN_PASSWORD is required when creating a new admin user.")
            validate_password_strength(args.password)
            user = User(
                full_name=args.full_name.strip(),
                email=email,
                hashed_password=hash_password(args.password),
                role=UserRole.admin,
                is_active=True,
            )
            db.add(user)
            db.commit()
            db.refresh(user)
            print(f"Created admin user '{email}' (id={user.id}).")
    finally:
        db.close()


if __name__ == "__main__":
    main()
