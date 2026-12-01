
from getpass import getpass

from backend.database import SessionLocal
from backend.models import User
from backend.auth import hash_password


db = SessionLocal()

try:
    name = input("Instructor name: ").strip()
    email = input("Instructor email: ").strip().lower()
    password = getpass("Create password (minimum 8 characters): ")

    if not name or not email:
        raise ValueError("Name and email are required.")

    if len(password) < 8:
        raise ValueError("Password must contain at least 8 characters.")

    existing = db.query(User).filter(
        User.email == email
    ).first()

    if existing:
        raise ValueError("This email is already registered.")

    instructor = User(
        name=name,
        email=email,
        hashed_password=hash_password(password),
        role="instructor"
    )

    db.add(instructor)
    db.commit()

    print("Instructor account created successfully!")

except Exception as error:
    db.rollback()
    print("Error:", error)

finally:
    db.close()
