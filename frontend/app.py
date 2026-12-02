import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="LearnMate AI",
    page_icon="🎓",
    layout="wide"
)

# -----------------------------
# Session State
# -----------------------------
if "token" not in st.session_state:
    st.session_state.token = None

if "user" not in st.session_state:
    st.session_state.user = None


# -----------------------------
# API Helper
# -----------------------------
def api_request(method, endpoint, **kwargs):
    headers = kwargs.pop("headers", {})
    if st.session_state.token:
        headers["Authorization"] = f"Bearer {st.session_state.token}"

    try:
        return requests.request(
            method,
            f"{API_URL}{endpoint}",
            headers=headers,
            timeout=15,
            **kwargs
        )
    except requests.RequestException:
        st.error("Cannot connect to backend. Make sure FastAPI is running.")
        return None


def show_api_error(response, fallback):
    if response is not None:
        try:
            detail = response.json().get("detail", fallback)
        except ValueError:
            detail = fallback
        st.error(detail)


# -----------------------------
# Authentication
# -----------------------------
def login(email, password):
    try:
        response = requests.post(
            f"{API_URL}/api/login",
            json={"email": email, "password": password},
            timeout=15
        )
        if response.status_code == 200:
            data = response.json()
            st.session_state.token = data["access_token"]
            st.session_state.user = data["user"]
            st.rerun()
        else:
            show_api_error(response, "Login failed")
    except requests.RequestException:
        st.error("Cannot connect to backend. Make sure FastAPI is running.")


def register(name, email, password):
    try:
        response = requests.post(
            f"{API_URL}/api/register",
            json={"name": name, "email": email, "password": password},
            timeout=15
        )
        if response.status_code == 200:
            st.success("Registration successful! Please login.")
        else:
            show_api_error(response, "Registration failed")
    except requests.RequestException:
        st.error("Cannot connect to backend. Make sure FastAPI is running.")


# -----------------------------
# Data helpers
# -----------------------------
def fetch_available_courses():
    response = api_request("GET", "/api/courses")
    if response is not None and response.status_code == 200:
        return response.json()
    if response is not None:
        show_api_error(response, "Could not load courses")
    return None


def fetch_my_courses():
    response = api_request("GET", "/api/my-courses")
    if response is not None and response.status_code == 200:
        return response.json()
    if response is not None:
        show_api_error(response, "Could not load enrolled courses")
    return None


def fetch_course_lessons(course_id):
    response = api_request("GET", f"/api/courses/{course_id}/lessons")
    if response is not None and response.status_code == 200:
        return response.json()
    if response is not None:
        show_api_error(response, "Could not load lessons")
    return None


def fetch_course_progress(course_id):
    response = api_request("GET", f"/api/courses/{course_id}/progress")
    if response is not None and response.status_code == 200:
        return response.json()
    if response is not None:
        show_api_error(response, "Could not load course progress")
    return None


def enroll_course(course_id):
    response = api_request("POST", f"/api/courses/{course_id}/enroll")
    if response is not None and response.status_code == 200:
        st.success("Successfully enrolled!")
        st.rerun()
    elif response is not None:
        show_api_error(response, "Enrollment failed")


def mark_lesson_complete(lesson_id):
    response = api_request("POST", f"/api/lessons/{lesson_id}/complete")
    if response is not None and response.status_code == 200:
        st.success("Lesson marked as complete!")
        st.rerun()
    elif response is not None:
        show_api_error(response, "Could not update lesson progress")


# -----------------------------
# Login / Register Page
# -----------------------------
if st.session_state.user is None:
    st.title("🎓 LearnMate AI")
    st.caption("AI-Powered Learning Management System")

    auth_page = st.radio(
        "Choose an option",
        ["Login", "Register"],
        horizontal=True
    )

    if auth_page == "Login":
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")

            if submitted:
                if email.strip() and password:
                    login(email.strip(), password)
                else:
                    st.warning("Enter email and password.")
    else:
        with st.form("register_form"):
            name = st.text_input("Full Name")
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Create Student Account")

            if submitted:
                if name.strip() and email.strip() and password:
                    register(name.strip(), email.strip(), password)
                else:
                    st.warning("Please fill in all fields.")

    st.stop()


# -----------------------------
# Logged-in user information
# -----------------------------
user = st.session_state.user
role = user["role"]

st.sidebar.title("🎓 LearnMate AI")
st.sidebar.write(f"Welcome, {user['name']}")
st.sidebar.caption(f"Role: {role.title()}")

if st.sidebar.button("Logout"):
    st.session_state.token = None
    st.session_state.user = None
    st.rerun()


# =====================================================
# STUDENT DASHBOARD
# =====================================================
if role == "student":
    page = st.sidebar.radio(
        "Navigation",
        [
            "Dashboard",
            "Available Courses",
            "My Courses",
            "Learn Course",
            "My Progress"
        ]
    )

    if page == "Dashboard":
        st.title("🎓 Student Dashboard")
        st.write(f"Welcome, {user['name']}!")

        courses = fetch_my_courses()
        if courses is not None:
            st.metric("Enrolled Courses", len(courses))
            st.subheader("My Learning")

            if courses:
                for course in courses:
                    st.write(f"📚 {course['title']}")
            else:
                st.info("You have not enrolled in any course yet.")

    elif page == "Available Courses":
        st.title("📚 Available Courses")
        courses = fetch_available_courses()
        my_courses = fetch_my_courses()

        if courses is not None and my_courses is not None:
            enrolled_ids = {course["id"] for course in my_courses}

            if not courses:
                st.info("No courses available yet.")

            for course in courses:
                with st.container(border=True):
                    st.subheader(course["title"])
                    st.write(course.get("description") or "No description provided.")
                    st.caption(f"Instructor: {course.get('instructor', 'N/A')}")

                    if course["id"] in enrolled_ids:
                        st.success("Already Enrolled")
                    elif st.button("Enroll Now", key=f"enroll_{course['id']}"):
                        enroll_course(course["id"])

    elif page == "My Courses":
        st.title("📖 My Enrolled Courses")
        courses = fetch_my_courses()

        if courses is not None:
            if not courses:
                st.info("You have not enrolled in any course yet.")

            for course in courses:
                with st.container(border=True):
                    st.subheader(course["title"])
                    st.write(course.get("description") or "No description provided.")
                    st.caption(f"Instructor: {course.get('instructor', 'N/A')}")
                    if course.get("enrolled_at"):
                        st.caption(f"Enrolled at: {course['enrolled_at']}")

    elif page == "Learn Course":
        st.title("📘 Learn Course")
        courses = fetch_my_courses()

        if courses is not None:
            if not courses:
                st.info("Enroll in a course first to access its lessons.")
            else:
                course_lookup = {
                    f"{course['title']} (ID: {course['id']})": course
                    for course in courses
                }
                selected_label = st.selectbox(
                    "Select a course",
                    list(course_lookup.keys())
                )
                selected_course = course_lookup[selected_label]
                course_id = selected_course["id"]

                progress = fetch_course_progress(course_id)
                if progress is not None:
                    percentage = float(progress.get("percentage", 0))
                    st.subheader("Course Progress")
                    st.progress(max(0.0, min(1.0, percentage / 100)))
                    st.caption(
                        f"{progress.get('completed_lessons', 0)} of "
                        f"{progress.get('total_lessons', 0)} lessons completed "
                        f"({percentage:.1f}%)"
                    )

                lessons = fetch_course_lessons(course_id)
                if lessons is not None:
                    if not lessons:
                        st.info("No lessons have been added to this course yet.")
                    else:
                        st.subheader("Course Lessons")
                        for index, lesson in enumerate(lessons, start=1):
                            with st.expander(
                                f"Lesson {index}: {lesson['title']}",
                                expanded=False
                            ):
                                st.write(lesson.get("content", ""))
                                if lesson.get("completed"):
                                    st.success("Completed")
                                elif st.button(
                                    "Mark as Complete",
                                    key=f"complete_{lesson['id']}"
                                ):
                                    mark_lesson_complete(lesson["id"])

    elif page == "My Progress":
        st.title("📊 My Learning Progress")
        courses = fetch_my_courses()

        if courses is not None:
            if not courses:
                st.info("Enroll in a course to start tracking progress.")
            else:
                for course in courses:
                    with st.container(border=True):
                        st.subheader(course["title"])
                        progress = fetch_course_progress(course["id"])

                        if progress is not None:
                            percentage = float(progress.get("percentage", 0))
                            st.progress(max(0.0, min(1.0, percentage / 100)))
                            st.write(
                                f"Completed: {progress.get('completed_lessons', 0)} / "
                                f"{progress.get('total_lessons', 0)} lessons"
                            )
                            st.caption(f"Progress: {percentage:.1f}%")


# =====================================================
# INSTRUCTOR DASHBOARD
# =====================================================
elif role == "instructor":
    page = st.sidebar.radio(
        "Navigation",
        [
            "Dashboard",
            "Manage Courses",
            "Manage Lessons",
            "Student Analytics"
        ]
    )

    if page == "Dashboard":
        st.title("👨‍🏫 Instructor Dashboard")
        st.write(f"Welcome, {user['name']}!")

        all_courses = fetch_available_courses()
        own_courses = (
            [c for c in all_courses if c.get("instructor") == user["name"]]
            if all_courses is not None else None
        )

        if own_courses is not None:
            st.metric("My Courses", len(own_courses))
            st.subheader("Courses Created by Me")
            if own_courses:
                for course in own_courses:
                    st.write(f"📚 {course['title']}")
            else:
                st.info("You have not created a course yet.")

    elif page == "Manage Courses":
        st.title("📚 Manage Courses")

        with st.form("add_course_form"):
            title = st.text_input("Course Title")
            description = st.text_area("Course Description")
            submitted = st.form_submit_button("Add Course")

            if submitted:
                if title.strip():
                    response = api_request(
                        "POST",
                        "/api/courses",
                        json={
                            "title": title.strip(),
                            "description": description.strip()
                        }
                    )
                    if response is not None and response.status_code == 200:
                        st.success("Course added successfully!")
                        st.rerun()
                    elif response is not None:
                        show_api_error(response, "Could not add course")
                else:
                    st.warning("Course title is required.")

        st.divider()
        st.subheader("My Courses")

        all_courses = fetch_available_courses()
        if all_courses is not None:
            own_courses = [
                course for course in all_courses
                if course.get("instructor") == user["name"]
            ]
            if not own_courses:
                st.info("You have not created any courses yet.")
            for course in own_courses:
                with st.container(border=True):
                    st.subheader(course["title"])
                    st.write(course.get("description") or "No description provided.")

    elif page == "Manage Lessons":
        st.title("📝 Manage Lessons")

        all_courses = fetch_available_courses()
        if all_courses is not None:
            own_courses = [
                course for course in all_courses
                if course.get("instructor") == user["name"]
            ]

            if not own_courses:
                st.info("Create a course first. Then you can add lessons.")
            else:
                course_lookup = {
                    f"{course['title']} (ID: {course['id']})": course
                    for course in own_courses
                }
                selected_label = st.selectbox(
                    "Select your course",
                    list(course_lookup.keys())
                )
                selected_course = course_lookup[selected_label]
                course_id = selected_course["id"]

                st.subheader(f"Add lesson to: {selected_course['title']}")
                with st.form("add_lesson_form"):
                    lesson_title = st.text_input("Lesson Title")
                    lesson_content = st.text_area(
                        "Lesson Content",
                        height=180
                    )
                    submitted = st.form_submit_button("Add Lesson")

                    if submitted:
                        if lesson_title.strip() and lesson_content.strip():
                            response = api_request(
                                "POST",
                                f"/api/courses/{course_id}/lessons",
                                json={
                                    "title": lesson_title.strip(),
                                    "content": lesson_content.strip()
                                }
                            )
                            if response is not None and response.status_code == 200:
                                st.success("Lesson added successfully!")
                                st.rerun()
                            elif response is not None:
                                show_api_error(response, "Could not add lesson")
                        else:
                            st.warning("Both lesson title and content are required.")

                st.divider()
                st.subheader("Lessons in this Course")

                response = api_request(
                    "GET",
                    f"/api/instructor/courses/{course_id}/lessons"
                )

                if response is not None and response.status_code == 200:
                    lessons = response.json()
                    if not lessons:
                        st.info("No lessons added to this course yet.")
                    else:
                        for number, lesson in enumerate(lessons, start=1):
                            with st.expander(
                                f"Lesson {number}: {lesson['title']}"
                            ):
                                st.write(lesson.get("content", ""))
                elif response is not None:
                    show_api_error(response, "Could not load your lessons")

    elif page == "Student Analytics":
        st.title("📊 Student Analytics")
        st.info(
            "Student learning analytics and ML-based risk analysis "
            "will be integrated in a later project step."
        )

else:
    st.error("Unknown user role. Please contact the administrator.")

st.sidebar.divider()
st.sidebar.caption("LearnMate AI | Capstone Project")
