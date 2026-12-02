
from getpass import getpass

from backend.database import SessionLocal
from backend.models import User
from backend.auth import hash_password


def main():
    db = SessionLocal()

    try:
        print("\n===== LEARNMATE AI ACCOUNTS =====\n")

        users = db.query(User).order_by(User.id).all()

        if not users:
            print("No accounts found.")
            return

        for user in users:
            print(
                f"ID: {user.id} | "
                f"Name: {user.name} | "
                f"Email: {user.email} | "
                f"Role: {user.role}"
            )

        print("\n1. Reset account password")
        print("2. Exit")

        choice = input("\nChoose option: ").strip()

        if choice == "1":
            user_id = int(input("Enter account ID: "))

            user = db.query(User).filter(
                User.id == user_id
            ).first()

            if not user:
                print("Account not found.")
                return

            password = getpass("Enter new password: ")

            if len(password) < 8:
                print("Password must contain at least 8 characters.")
                return

            confirm = getpass("Confirm new password: ")

            if password != confirm:
                print("Passwords do not match.")
                return

            user.hashed_password = hash_password(password)

            db.commit()

            print("\nPassword updated successfully!")
            print("Email:", user.email)
            print("Role:", user.role)

        elif choice == "2":
            print("Exited.")

        else:
            print("Invalid option.")

    except ValueError:
        print("Please enter a valid account ID.")

    except Exception as error:
        db.rollback()
        print("Error:", error)

    finally:
        db.close()


if __name__ == "__main__":
    main()
