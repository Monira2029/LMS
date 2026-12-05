from backend.database import SessionLocal
from backend.models import Enrollment, Lesson

db = SessionLocal()

print("=== LESSONS ===")

lessons = db.query(Lesson).all()

for lesson in lessons:
    print(
        "Lesson ID:", lesson.id,
        "| Course ID:", lesson.course_id,
        "| Title:", lesson.title
    )

print("\n=== ENROLLMENTS ===")

enrollments = db.query(Enrollment).all()

for enrollment in enrollments:
    print(
        "Student ID:", enrollment.student_id,
        "| Course ID:", enrollment.course_id
    )

db.close()