
from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session

from backend.database import Base, engine, get_db
from backend.models import Course

app = FastAPI(
    title="LearnMate AI API",
    description="Learning Management System API",
    version="1.0.0"
)

# Create database tables
Base.metadata.create_all(bind=engine)


@app.get("/")
def home():
    return {"message": "LearnMate AI API is running"}


@app.post("/api/courses")
def add_course(
    title: str,
    description: str,
    instructor: str,
    db: Session = Depends(get_db)
):
    course = Course(
        title=title,
        description=description,
        instructor=instructor
    )

    db.add(course)
    db.commit()
    db.refresh(course)

    return {
        "message": "Course added successfully",
        "course_id": course.id,
        "title": course.title
    }


@app.get("/api/courses")
def get_courses(db: Session = Depends(get_db)):
    courses = db.query(Course).all()

    return [
        {
            "id": course.id,
            "title": course.title,
            "description": course.description,
            "instructor": course.instructor
        }
        for course in courses
    ]
