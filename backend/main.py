
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session
from backend.models import Course, User, Enrollment
from backend.models import Lesson, LessonProgress
from sqlalchemy import func


from backend.database import Base, engine, get_db
from backend.models import Course, User
from backend.auth import (
    hash_password,
    verify_password,
    create_access_token,
    get_current_user
)

app = FastAPI(
    title="LearnMate AI API",
    description="Learning Management System API",
    version="1.0.0"
)

Base.metadata.create_all(bind=engine)


# Request schemas
class RegisterRequest(BaseModel):
    name: str
    email: EmailStr
    password: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


# Home
@app.get("/")
def home():
    return {"message": "LearnMate AI API is running"}


# Student registration
@app.post("/api/register")
def register(
    data: RegisterRequest,
    db: Session = Depends(get_db)
):
    existing_user = db.query(User).filter(
        User.email == data.email
    ).first()

    if existing_user:
        raise HTTPException(
            status_code=400,
            detail="Email already registered"
        )

    if len(data.password) < 8:
        raise HTTPException(
            status_code=400,
            detail="Password must contain at least 8 characters"
        )

    user = User(
        name=data.name,
        email=data.email,
        hashed_password=hash_password(data.password),
        role="student"
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    return {
        "message": "Registration successful",
        "user_id": user.id,
        "role": user.role
    }


# Login
@app.post("/api/login")
def login(
    data: LoginRequest,
    db: Session = Depends(get_db)
):
    user = db.query(User).filter(
        User.email == data.email
    ).first()

    if not user or not verify_password(
        data.password,
        user.hashed_password
    ):
        raise HTTPException(
            status_code=401,
            detail="Incorrect email or password"
        )

    token = create_access_token(user.id)

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "name": user.name,
            "email": user.email,
            "role": user.role
        }
    }


# Current logged-in user
@app.get("/api/me")
def get_me(
    current_user: User = Depends(get_current_user)
):
    return {
        "id": current_user.id,
        "name": current_user.name,
        "email": current_user.email,
        "role": current_user.role
    }


# Course creation - Instructor only
@app.post("/api/courses")
def add_course(
    data: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if current_user.role != "instructor":
        raise HTTPException(
            status_code=403,
            detail="Only instructors can add courses"
        )

    course = Course(
        title=data.get("title"),
        description=data.get("description", ""),
        instructor=current_user.name
    )

    if not course.title:
        raise HTTPException(
            status_code=400,
            detail="Course title is required"
        )

    db.add(course)
    db.commit()
    db.refresh(course)

    return {
        "message": "Course added successfully",
        "course_id": course.id,
        "title": course.title
    }


# Course list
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

@app.post("/api/courses/{course_id}/enroll")
def enroll_course(
    course_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if current_user.role != "student":
        raise HTTPException(
            status_code=403,
            detail="Only students can enroll"
        )

    course = db.query(Course).filter(
        Course.id == course_id
    ).first()

    if not course:
        raise HTTPException(
            status_code=404,
            detail="Course not found"
        )

    existing = db.query(Enrollment).filter(
        Enrollment.student_id == current_user.id,
        Enrollment.course_id == course_id
    ).first()

    if existing:
        raise HTTPException(
            status_code=400,
            detail="Already enrolled in this course"
        )

    enrollment = Enrollment(
        student_id=current_user.id,
        course_id=course_id
    )

    db.add(enrollment)
    db.commit()

    return {
        "message": "Successfully enrolled!",
        "course_id": course_id
    }


@app.get("/api/my-courses")
def my_courses(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if current_user.role != "student":
        raise HTTPException(
            status_code=403,
            detail="Only students can access this endpoint"
        )

    enrollments = db.query(Enrollment).filter(
        Enrollment.student_id == current_user.id
    ).all()

    result = []

    for enrollment in enrollments:
        course = db.query(Course).filter(
            Course.id == enrollment.course_id
        ).first()

        if course:
            result.append({
                "id": course.id,
                "title": course.title,
                "description": course.description,
                "instructor": course.instructor,
                "enrolled_at": enrollment.enrolled_at.isoformat()
            })

    return result

class LessonCreate(BaseModel):
    title: str
    content: str


@app.post("/api/courses/{course_id}/lessons")
def create_lesson(
    course_id: int,
    data: LessonCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if current_user.role != "instructor":
        raise HTTPException(
            status_code=403,
            detail="Only instructors can create lessons"
        )

    course = db.query(Course).filter(
        Course.id == course_id,
        Course.instructor == current_user.name
    ).first()

    if not course:
        raise HTTPException(
            status_code=404,
            detail="Course not found or not owned by instructor"
        )

    lesson = Lesson(
        course_id=course_id,
        title=data.title,
        content=data.content
    )

    db.add(lesson)
    db.commit()
    db.refresh(lesson)

    return {
        "message": "Lesson created successfully",
        "lesson_id": lesson.id
    }

@app.get("/api/courses/{course_id}/lessons")
def get_course_lessons(
    course_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if current_user.role != "student":
        raise HTTPException(
            status_code=403,
            detail="Only students can access lessons"
        )

    enrollment = db.query(Enrollment).filter(
        Enrollment.student_id == current_user.id,
        Enrollment.course_id == course_id
    ).first()

    if not enrollment:
        raise HTTPException(
            status_code=403,
            detail="Please enroll in this course first"
        )

    lessons = db.query(Lesson).filter(
        Lesson.course_id == course_id
    ).all()

    result = []

    for lesson in lessons:
        progress = db.query(LessonProgress).filter(
            LessonProgress.student_id == current_user.id,
            LessonProgress.lesson_id == lesson.id
        ).first()

        result.append({
            "id": lesson.id,
            "title": lesson.title,
            "content": lesson.content,
            "completed": progress.completed if progress else False
        })

    return result

@app.post("/api/lessons/{lesson_id}/complete")
def complete_lesson(
    lesson_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if current_user.role != "student":
        raise HTTPException(
            status_code=403,
            detail="Only students can complete lessons"
        )

    lesson = db.query(Lesson).filter(
        Lesson.id == lesson_id
    ).first()

    if not lesson:
        raise HTTPException(
            status_code=404,
            detail="Lesson not found"
        )

    enrollment = db.query(Enrollment).filter(
        Enrollment.student_id == current_user.id,
        Enrollment.course_id == lesson.course_id
    ).first()

    if not enrollment:
        raise HTTPException(
            status_code=403,
            detail="Please enroll in this course first"
        )

    progress = db.query(LessonProgress).filter(
        LessonProgress.student_id == current_user.id,
        LessonProgress.lesson_id == lesson_id
    ).first()

    if progress:
        progress.completed = True
    else:
        progress = LessonProgress(
            student_id=current_user.id,
            lesson_id=lesson_id,
            completed=True
        )
        db.add(progress)

    db.commit()

    return {
        "message": "Lesson marked as completed",
        "lesson_id": lesson_id
    }

@app.get("/api/courses/{course_id}/progress")
def get_course_progress(
    course_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if current_user.role != "student":
        raise HTTPException(
            status_code=403,
            detail="Only students can view progress"
        )

    enrollment = db.query(Enrollment).filter(
        Enrollment.student_id == current_user.id,
        Enrollment.course_id == course_id
    ).first()

    if not enrollment:
        raise HTTPException(
            status_code=403,
            detail="Please enroll first"
        )

    total = db.query(Lesson).filter(
        Lesson.course_id == course_id
    ).count()

    completed = (
        db.query(LessonProgress)
        .join(Lesson, LessonProgress.lesson_id == Lesson.id)
        .filter(
            Lesson.course_id == course_id,
            LessonProgress.student_id == current_user.id,
            LessonProgress.completed == True
        )
        .count()
    )

    percentage = round(
        (completed / total) * 100, 2
    ) if total else 0

    return {
        "course_id": course_id,
        "total_lessons": total,
        "completed_lessons": completed,
        "progress_percentage": percentage
    }

@app.get("/api/instructor/courses/{course_id}/lessons")
def get_instructor_course_lessons(
    course_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    # Only instructors can access this endpoint
    if current_user.role != "instructor":
        raise HTTPException(
            status_code=403,
            detail="Only instructors can view course lessons"
        )

    # Verify that the course belongs to this instructor
    course = db.query(Course).filter(
        Course.id == course_id,
        Course.instructor == current_user.name
    ).first()

    if not course:
        raise HTTPException(
            status_code=404,
            detail="Course not found or you do not own this course"
        )

    lessons = db.query(Lesson).filter(
        Lesson.course_id == course_id
    ).order_by(Lesson.id).all()

    return [
        {
            "id": lesson.id,
            "title": lesson.title,
            "content": lesson.content
        }
        for lesson in lessons
    ]