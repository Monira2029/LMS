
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
        headers["Authorization"] = (
            f"Bearer {st.session_state.token}"
        )

    try:
        response = requests.request(
            method,
            f"{API_URL}{endpoint}",
            headers=headers,
            timeout=10,
            **kwargs
        )

        return response

    except requests.RequestException:
        st.error("Cannot connect to backend.")
        return None


# -----------------------------
# Authentication
# -----------------------------
def login(email, password):
    try:
        response = requests.post(
            f"{API_URL}/api/login",
            json={
                "email": email,
                "password": password
            },
            timeout=10
        )

        if response.status_code == 200:
            data = response.json()

            st.session_state.token = data["access_token"]
            st.session_state.user = data["user"]

            st.rerun()
        else:
            st.error(response.json().get("detail", "Login failed"))

    except requests.RequestException:
        st.error("Cannot connect to backend.")


def register(name, email, password):
    try:
        response = requests.post(
            f"{API_URL}/api/register",
            json={
                "name": name,
                "email": email,
                "password": password
            },
            timeout=10
        )

        if response.status_code == 200:
            st.success("Registration successful! Please login.")
        else:
            st.error(response.json().get("detail", "Registration failed"))

    except requests.RequestException:
        st.error("Cannot connect to backend.")


# -----------------------------
# Fetch Courses
# -----------------------------
def fetch_available_courses():
    response = api_request("GET", "/api/courses")

    if response and response.status_code == 200:
        return response.json()

    if response:
        st.error("Could not load available courses.")

    return None


def fetch_my_courses():
    response = api_request("GET", "/api/my-courses")

    if response and response.status_code == 200:
        return response.json()

    if response:
        st.error(response.json().get("detail", "Could not load enrolled courses"))

    return None


# -----------------------------
# Enroll Course
# -----------------------------
def enroll_course(course_id):
    response = api_request(
        "POST",
        f"/api/courses/{course_id}/enroll"
    )

    if response and response.status_code == 200:
        st.success("Successfully enrolled!")
        st.rerun()

    elif response:
        st.error(
            response.json().get(
                "detail",
                "Enrollment failed"
            )
        )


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
            password = st.text_input(
                "Password",
                type="password"
            )

            submitted = st.form_submit_button("Login")

            if submitted:
                if email and password:
                    login(email, password)
                else:
                    st.warning("Enter email and password.")

    else:

        with st.form("register_form"):
            name = st.text_input("Full Name")
            email = st.text_input("Email")
            password = st.text_input(
                "Password",
                type="password"
            )

            submitted = st.form_submit_button(
                "Create Student Account"
            )

            if submitted:
                if name and email and password:
                    register(name, email, password)
                else:
                    st.warning("Please fill in all fields.")

    st.stop()


# -----------------------------
# User Information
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
            "My Progress"
        ]
    )

    # -------------------------
    # Dashboard
    # -------------------------
    if page == "Dashboard":

        st.title("🎓 Student Dashboard")

        st.write(f"Welcome, {user['name']}!")

        courses = fetch_my_courses()

        if courses is not None:
            total_courses = len(courses)

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Enrolled Courses",
                total_courses
            )

            col2.metric(
                "Completed Lessons",
                "0"
            )

            col3.metric(
                "Learning Progress",
                "0%"
            )

            st.subheader("My Learning")

            if courses:
                for course in courses:
                    st.write(f"📚 {course['title']}")
            else:
                st.info("You have not enrolled in any course yet.")

    # -------------------------
    # Available Courses
    # -------------------------
    elif page == "Available Courses":

        st.title("📚 Available Courses")

        courses = fetch_available_courses()
        my_courses = fetch_my_courses()

        if courses is not None and my_courses is not None:

            enrolled_ids = {
                course["id"] for course in my_courses
            }

            if not courses:
                st.info("No courses available yet.")

            for course in courses:

                with st.container(border=True):

                    st.subheader(course["title"])

                    st.write(course["description"])

                    st.caption(
                        f"Instructor: {course['instructor']}"
                    )

                    if course["id"] in enrolled_ids:

                        st.success("Already Enrolled")

                    else:

                        if st.button(
                            "Enroll Now",
                            key=f"enroll_{course['id']}"
                        ):
                            enroll_course(course["id"])

    # -------------------------
    # My Courses
    # -------------------------
    elif page == "My Courses":

        st.title("📖 My Enrolled Courses")

        courses = fetch_my_courses()

        if courses is not None:

            if not courses:
                st.info(
                    "You have not enrolled in any course yet."
                )

            for course in courses:

                with st.container(border=True):

                    st.subheader(course["title"])

                    st.write(course["description"])

                    st.caption(
                        f"Instructor: {course['instructor']}"
                    )

                    st.caption(
                        f"Enrolled at: {course['enrolled_at']}"
                    )

    # -------------------------
    # My Progress
    # -------------------------
    elif page == "My Progress":

        st.title("📊 My Learning Progress")

        st.info(
            "Lesson completion and progress tracking "
            "will be added in a future step."
        )


# =====================================================
# INSTRUCTOR DASHBOARD
# =====================================================
elif role == "instructor":

    page = st.sidebar.radio(
        "Navigation",
        [
            "Dashboard",
            "Manage Courses",
            "Student Analytics"
        ]
    )

    # -------------------------
    # Instructor Dashboard
    # -------------------------
    if page == "Dashboard":

        st.title("👨‍🏫 Instructor Dashboard")

        st.write(f"Welcome, {user['name']}!")

        courses = fetch_available_courses()

        if courses is not None:
            st.metric("Total Courses", len(courses))

    # -------------------------
    # Manage Courses
    # -------------------------
    elif page == "Manage Courses":

        st.title("📚 Manage Courses")

        with st.form("add_course_form"):

            title = st.text_input("Course Title")

            description = st.text_area(
                "Course Description"
            )

            submitted = st.form_submit_button(
                "Add Course"
            )

            if submitted:

                if title.strip():

                    response = api_request(
                        "POST",
                        "/api/courses",
                        json={
                            "title": title,
                            "description": description
                        }
                    )

                    if response and response.status_code == 200:
                        st.success("Course added successfully!")
                        st.rerun()

                    elif response:
                        st.error(
                            response.json().get(
                                "detail",
                                "Could not add course"
                            )
                        )

                else:
                    st.warning("Course title is required.")

        st.divider()

        st.subheader("Available Courses")

        courses = fetch_available_courses()

        if courses is not None:

            for course in courses:

                with st.container(border=True):

                    st.subheader(course["title"])
                    st.write(course["description"])
                    st.caption(course["instructor"])

    # -------------------------
    # Student Analytics
    # -------------------------
    elif page == "Student Analytics":

        st.title("📊 Student Analytics")

        st.info(
            "Student learning analytics and ML-based "
            "risk analysis will be integrated later."
        )


st.sidebar.divider()
st.sidebar.caption("LearnMate AI | Capstone Project")
