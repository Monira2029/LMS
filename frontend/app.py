
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="LearnMate AI",
    page_icon="🎓",
    layout="wide"
)

# Initialize session state
if "token" not in st.session_state:
    st.session_state.token = None

if "user" not in st.session_state:
    st.session_state.user = None


def login(email, password):
    try:
        response = requests.post(
            f"{API_URL}/api/login",
            json={
                "email": email,
                "password": password
            },
            timeout=5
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
            timeout=5
        )

        if response.status_code == 200:
            st.success("Registration successful! Please login.")
        else:
            st.error(response.json().get("detail", "Registration failed"))

    except requests.RequestException:
        st.error("Cannot connect to backend.")


def fetch_courses():
    try:
        response = requests.get(
            f"{API_URL}/api/courses",
            timeout=5
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException:
        st.error("Could not load courses.")
        return None


def add_course(title, description):
    try:
        response = requests.post(
            f"{API_URL}/api/courses",
            json={
                "title": title,
                "description": description
            },
            headers={
                "Authorization": f"Bearer {st.session_state.token}"
            },
            timeout=5
        )

        if response.status_code == 200:
            st.success("Course added successfully!")
            st.rerun()
        else:
            st.error(response.json().get("detail", "Could not add course"))

    except requests.RequestException:
        st.error("Cannot connect to backend.")


# -------------------------
# Authentication screen
# -------------------------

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
                if email and password:
                    login(email, password)
                else:
                    st.warning("Enter email and password.")

    else:

        with st.form("register_form"):
            name = st.text_input("Full Name")
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Create Student Account")

            if submitted:
                if name and email and password:
                    register(name, email, password)
                else:
                    st.warning("Please fill in all fields.")

    st.stop()


# -------------------------
# Logged-in dashboard
# -------------------------

user = st.session_state.user
role = user["role"]

st.sidebar.title("🎓 LearnMate AI")
st.sidebar.write(f"Welcome, {user['name']}")
st.sidebar.caption(f"Role: {role.title()}")

if st.sidebar.button("Logout"):
    st.session_state.token = None
    st.session_state.user = None
    st.rerun()


if role == "student":

    page = st.sidebar.radio(
        "Navigation",
        ["Dashboard", "My Courses", "My Progress"]
    )

    if page == "Dashboard":
        st.title("🎓 Student Dashboard")
        st.write(f"Welcome, {user['name']}!")

        col1, col2, col3 = st.columns(3)
        col1.metric("Enrolled Courses", "0")
        col2.metric("Completed Lessons", "0")
        col3.metric("Learning Progress", "0%")

        st.info("Your learning analytics will appear here.")

    elif page == "My Courses":
        st.title("📚 Available Courses")

        courses = fetch_courses()

        if courses is not None:
            if courses:
                for course in courses:
                    with st.container(border=True):
                        st.subheader(course["title"])
                        st.write(course["description"])
                        st.caption(course["instructor"])
            else:
                st.info("No courses available yet.")

    elif page == "My Progress":
        st.title("📊 My Learning Progress")
        st.info("Progress tracking will be added later.")


elif role == "instructor":

    page = st.sidebar.radio(
        "Navigation",
        ["Dashboard", "Manage Courses", "Student Analytics"]
    )

    if page == "Dashboard":
        st.title("👨‍🏫 Instructor Dashboard")
        st.write(f"Welcome, {user['name']}!")
        st.info("Instructor analytics will be added later.")

    elif page == "Manage Courses":
        st.title("📚 Manage Courses")

        with st.form("add_course_form"):
            title = st.text_input("Course Title")
            description = st.text_area("Course Description")

            submitted = st.form_submit_button("Add Course")

            if submitted:
                if title.strip():
                    add_course(title, description)
                else:
                    st.warning("Course title is required.")

        st.divider()
        st.subheader("Available Courses")

        courses = fetch_courses()

        if courses is not None:
            for course in courses:
                with st.container(border=True):
                    st.subheader(course["title"])
                    st.write(course["description"])
                    st.caption(course["instructor"])

    elif page == "Student Analytics":
        st.title("📊 Student Analytics")
        st.info("ML-based risk analysis will be integrated later.")

st.sidebar.divider()
st.sidebar.caption("LearnMate AI | Capstone Project")
