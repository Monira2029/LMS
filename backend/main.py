
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="LearnMate AI API",
    description="Backend API for LearnMate AI Learning Management System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {
        "message": "Welcome to LearnMate AI API",
        "status": "running"
    }

@app.get("/api/dashboard")
def dashboard():
    return {
        "total_courses": 3,
        "completed_lessons": 12,
        "learning_progress": 65
    }

@app.get("/api/courses")
def get_courses():
    return {
        "courses": [
            "Python Programming",
            "Machine Learning",
            "Database Systems"
        ]
    }
