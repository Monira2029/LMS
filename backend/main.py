from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session
from sqlalchemy import func, case

from backend.database import Base, engine, get_db
from backend.models import (
    Course,
    User,
    Enrollment,
    Lesson,
    LessonProgress,
    ActivityLog
)
from backend.auth import (
    hash_password,
    verify_password,
    create_access_token,
    get_current_user
)

from ml.predictor import predict_student_risk


# =====================================================
# APP INITIALIZATION
# =====================================================

app = FastAPI(
    title="LearnMate AI API",
    description="AI-Powered Learning Management System API",
    version="1.0.0"
)

# Create database tables
Base.metadata.create_all(bind=engine)


# =====================================================
# REQUEST SCHEMAS
# =====================================================

class RegisterRequest(BaseModel):
    name: str
    email: EmailStr
    password: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class LessonCreate(BaseModel):
    title: str
    content: str


class RiskPredictionRequest(BaseModel):
    checkpoint_week: int = Field(
        ...,
        description="Allowed values: 2, 4, 6, 8"
    )
    features: dict


# =====================================================
# HOME
# =====================================================

@app.get("/")
def home():
    return {
        "message": "LearnMate AI API is running"
    }


# =====================================================
# AUTHENTICATION
# =====================================================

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


# =====================================================
# COURSE MANAGEMENT
# =====================================================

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


@app.get("/api/courses")
def get_courses(
    db: Session = Depends(get_db)
):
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


# =====================================================
# LESSON MANAGEMENT
# =====================================================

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


# =====================================================
# LESSON VIEW ACTIVITY TRACKING
# =====================================================

@app.post("/api/lessons/{lesson_id}/view")
def track_lesson_view(
    lesson_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if current_user.role != "student":
        raise HTTPException(
            status_code=403,
            detail="Only students can access this endpoint"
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

    activity = ActivityLog(
        student_id=current_user.id,
        course_id=lesson.course_id,
        lesson_id=lesson.id,
        activity_type="lesson_view"
    )

    db.add(activity)
    db.commit()

    return {
        "message": "Lesson view activity recorded",
        "activity_type": "lesson_view",
        "lesson_id": lesson_id
    }


# =====================================================
# LESSON COMPLETION + ACTIVITY TRACKING
# =====================================================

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

    should_record_activity = False

    if progress:
        if not progress.completed:
            progress.completed = True
            should_record_activity = True

    else:
        progress = LessonProgress(
            student_id=current_user.id,
            lesson_id=lesson_id,
            completed=True
        )

        db.add(progress)
        should_record_activity = True

    if should_record_activity:

        activity = ActivityLog(
            student_id=current_user.id,
            course_id=lesson.course_id,
            lesson_id=lesson.id,
            activity_type="lesson_complete"
        )

        db.add(activity)

    db.commit()

    return {
        "message": "Lesson marked as completed",
        "lesson_id": lesson_id,
        "activity_recorded": should_record_activity
    }


# =====================================================
# STUDENT COURSE PROGRESS
# =====================================================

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
        .join(
            Lesson,
            LessonProgress.lesson_id == Lesson.id
        )
        .filter(
            Lesson.course_id == course_id,
            LessonProgress.student_id == current_user.id,
            LessonProgress.completed == True
        )
        .count()
    )

    percentage = round(
        (completed / total) * 100,
        2
    ) if total else 0

    return {
        "course_id": course_id,
        "total_lessons": total,
        "completed_lessons": completed,
        "percentage": percentage,
        "progress_percentage": percentage
    }


# =====================================================
# INSTRUCTOR LESSON ACCESS
# =====================================================

@app.get("/api/instructor/courses/{course_id}/lessons")
def get_instructor_course_lessons(
    course_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if current_user.role != "instructor":
        raise HTTPException(
            status_code=403,
            detail="Only instructors can view course lessons"
        )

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


# =====================================================
# INSTRUCTOR ANALYTICS
# =====================================================

@app.get("/api/instructor/analytics")
def get_instructor_analytics(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    if current_user.role != "instructor":
        raise HTTPException(
            status_code=403,
            detail="Only instructors can access analytics"
        )

    courses = db.query(Course).filter(
        Course.instructor == current_user.name
    ).all()

    total_courses = len(courses)
    total_enrollments = 0
    total_completed_records = 0

    course_analytics = []

    for course in courses:

        enrollment_count = db.query(Enrollment).filter(
            Enrollment.course_id == course.id
        ).count()

        lesson_count = db.query(Lesson).filter(
            Lesson.course_id == course.id
        ).count()

        completed_count = (
            db.query(LessonProgress)
            .join(
                Lesson,
                LessonProgress.lesson_id == Lesson.id
            )
            .join(
                Enrollment,
                (Enrollment.student_id == LessonProgress.student_id)
                & (Enrollment.course_id == Lesson.course_id)
            )
            .filter(
                Lesson.course_id == course.id,
                LessonProgress.completed == True
            )
            .count()
        )

        total_enrollments += enrollment_count
        total_completed_records += completed_count

        possible_completions = (
            enrollment_count * lesson_count
        )

        completion_percentage = (
            round(
                (completed_count / possible_completions) * 100,
                2
            )
            if possible_completions > 0
            else 0
        )

        course_analytics.append({
            "course_id": course.id,
            "course_title": course.title,
            "enrolled_students": enrollment_count,
            "total_lessons": lesson_count,
            "completed_lesson_records": completed_count,
            "completion_percentage": completion_percentage
        })

    overall_possible = sum(
        item["enrolled_students"] * item["total_lessons"]
        for item in course_analytics
    )

    overall_completion = (
        round(
            (total_completed_records / overall_possible) * 100,
            2
        )
        if overall_possible > 0
        else 0
    )

    return {
        "total_courses": total_courses,
        "total_enrollments": total_enrollments,
        "total_completed_lesson_records": total_completed_records,
        "overall_completion_percentage": overall_completion,
        "courses": course_analytics
    }



# =====================================================
# INSTRUCTOR ACTIVITY ANALYTICS
# =====================================================

@app.get("/api/instructor/activity-analytics")
def get_instructor_activity_analytics(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Return activity analytics for courses owned by the logged-in instructor.
    Only lesson_view and lesson_complete events are included.
    """

    if current_user.role != "instructor":
        raise HTTPException(
            status_code=403,
            detail="Only instructors can access activity analytics"
        )

    courses = db.query(Course).filter(
        Course.instructor == current_user.name
    ).order_by(Course.id).all()

    course_ids = [course.id for course in courses]

    if not course_ids:
        return {
            "total_courses": 0,
            "total_lesson_views": 0,
            "total_lesson_completions": 0,
            "total_activity_events": 0,
            "active_students": 0,
            "courses": [],
            "student_activity": []
        }

    # Aggregate activity counts by course and activity type.
    course_activity_rows = (
        db.query(
            ActivityLog.course_id,
            ActivityLog.activity_type,
            func.count(ActivityLog.id)
        )
        .filter(ActivityLog.course_id.in_(course_ids))
        .group_by(
            ActivityLog.course_id,
            ActivityLog.activity_type
        )
        .all()
    )

    course_activity = {}
    for course_id, activity_type, event_count in course_activity_rows:
        course_activity.setdefault(course_id, {})
        course_activity[course_id][activity_type] = int(event_count)

    # Aggregate activity by lesson, including view and completion counts.
    lesson_activity_rows = (
        db.query(
            ActivityLog.course_id,
            ActivityLog.lesson_id,
            ActivityLog.activity_type,
            func.count(ActivityLog.id)
        )
        .filter(ActivityLog.course_id.in_(course_ids))
        .group_by(
            ActivityLog.course_id,
            ActivityLog.lesson_id,
            ActivityLog.activity_type
        )
        .all()
    )

    lesson_activity = {}
    for course_id, lesson_id, activity_type, event_count in lesson_activity_rows:
        lesson_activity.setdefault(course_id, {})
        lesson_activity[course_id].setdefault(lesson_id, {})
        lesson_activity[course_id][lesson_id][activity_type] = int(event_count)

    course_results = []
    total_views = 0
    total_completions = 0
    active_student_ids = set()

    for course in courses:
        enrolled_count = db.query(Enrollment).filter(
            Enrollment.course_id == course.id
        ).count()

        lessons = db.query(Lesson).filter(
            Lesson.course_id == course.id
        ).order_by(Lesson.id).all()

        course_counts = course_activity.get(course.id, {})
        views = course_counts.get("lesson_view", 0)
        completions = course_counts.get("lesson_complete", 0)

        total_views += views
        total_completions += completions

        # Find students who generated at least one activity in this course.
        course_active_ids = {
            row[0]
            for row in (
                db.query(ActivityLog.student_id)
                .filter(
                    ActivityLog.course_id == course.id,
                    ActivityLog.activity_type.in_(
                        ["lesson_view", "lesson_complete"]
                    )
                )
                .distinct()
                .all()
            )
        }
        active_student_ids.update(course_active_ids)

        lesson_results = []
        for lesson in lessons:
            counts = lesson_activity.get(course.id, {}).get(
                lesson.id, {}
            )
            lesson_results.append({
                "lesson_id": lesson.id,
                "lesson_title": lesson.title,
                "views": counts.get("lesson_view", 0),
                "completions": counts.get("lesson_complete", 0)
            })

        most_viewed = max(
            lesson_results,
            key=lambda item: item["views"],
            default=None
        )

        if most_viewed and most_viewed["views"] == 0:
            most_viewed = None

        course_results.append({
            "course_id": course.id,
            "course_title": course.title,
            "enrolled_students": enrolled_count,
            "total_lessons": len(lessons),
            "total_views": views,
            "total_completions": completions,
            "active_students": len(course_active_ids),
            "most_viewed_lesson": most_viewed,
            "lessons": lesson_results
        })

    # Student-level summaries are limited to students who have activity
    # in courses owned by this instructor.
    student_rows = (
        db.query(
            User.id,
            User.name,
            func.sum(
                case(
                    (ActivityLog.activity_type == "lesson_view", 1),
                    else_=0
                )
            ).label("lesson_views"),
            func.sum(
                case(
                    (ActivityLog.activity_type == "lesson_complete", 1),
                    else_=0
                )
            ).label("lesson_completions"),
            func.count(func.distinct(ActivityLog.course_id)).label(
                "active_courses"
            ),
            func.max(ActivityLog.created_at).label("last_activity")
        )
        .join(ActivityLog, ActivityLog.student_id == User.id)
        .filter(
            ActivityLog.course_id.in_(course_ids),
            ActivityLog.activity_type.in_(
                ["lesson_view", "lesson_complete"]
            )
        )
        .group_by(User.id, User.name)
        .order_by(User.name)
        .all()
    )

    student_activity = []
    for row in student_rows:
        last_activity = (
            row.last_activity.isoformat()
            if row.last_activity is not None
            else None
        )
        student_activity.append({
            "student_id": row.id,
            "student_name": row.name,
            "lesson_views": int(row.lesson_views or 0),
            "lesson_completions": int(row.lesson_completions or 0),
            "active_courses": int(row.active_courses or 0),
            "last_activity": last_activity
        })

    return {
        "total_courses": len(courses),
        "total_lesson_views": total_views,
        "total_lesson_completions": total_completions,
        "total_activity_events": total_views + total_completions,
        "active_students": len(active_student_ids),
        "courses": course_results,
        "student_activity": student_activity
    }


# =====================================================
# AI STUDENT RISK PREDICTION
# =====================================================

@app.post("/api/ml/predict")
def predict_risk(
    request: RiskPredictionRequest
):
    try:
        result = predict_student_risk(
            features=request.features,
            checkpoint_week=request.checkpoint_week
        )

        return {
            "success": True,
            "prediction_result": result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )