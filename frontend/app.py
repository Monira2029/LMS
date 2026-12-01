
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="LearnMate AI",
    page_icon="🎓",
    layout="wide"
)

st.sidebar.title("🎓 LearnMate AI")
st.sidebar.caption("AI-Powered Learning Management System")

role = st.sidebar.selectbox(
    "Select User Role",
    ["Student", "Instructor"]
)

if role == "Student":
    page = st.sidebar.radio(
        "Navigation",
        ["Dashboard", "My Courses", "My Progress"]
    )
else:
    page = st.sidebar.radio(
        "Navigation",
        ["Dashboard", "Manage Courses", "Student Analytics"]
    )


# -------------------------
# API helper
# -------------------------

def fetch_courses():
    try:
        response = requests.get(
            f"{API_URL}/api/courses",
            timeout=5
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException:
        st.error(
            "Cannot connect to backend. "
            "Please make sure FastAPI is running."
        )
        return None


# -------------------------
# Student Dashboard
# -------------------------

if role == "Student":

    if page == "Dashboard":
        st.title("🎓 Student Dashboard")
        st.write("Welcome to LearnMate AI!")

        col1, col2, col3 = st.columns(3)

        col1.metric("Enrolled Courses", "3")
        col2.metric("Completed Lessons", "12")
        col3.metric("Learning Progress", "65%")

        st.subheader("Learning Progress")
        st.progress(0.65)

        st.info("Keep learning and improve your skills!")

    elif page == "My Courses":
        st.title("📚 My Courses")

        courses = fetch_courses()

        if courses is not None:
            if courses:
                for course in courses:
                    with st.container(border=True):
                        st.subheader(course["title"])
                        st.write(course["description"])
                        st.caption(
                            f"Instructor: {course['instructor']}"
                        )
            else:
                st.info("No courses available yet.")

    elif page == "My Progress":
        st.title("📊 My Learning Progress")

        st.metric("Overall Progress", "65%")
        st.progress(0.65)

        st.write("Your learning progress will be connected "
                 "to actual student activity in a later step.")


# -------------------------
# Instructor Dashboard
# -------------------------

elif role == "Instructor":

    if page == "Dashboard":
        st.title("👨‍🏫 Instructor Dashboard")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Students", "120")
        col2.metric("Active Courses", "5")
        col3.metric("Students to Review", "8")

        st.info("Instructor analytics will be connected "
                "to real database records in later steps.")

    elif page == "Manage Courses":
        st.title("📚 Manage Courses")

        st.subheader("Add New Course")

        with st.form("course_form"):
            title = st.text_input("Course Title")
            description = st.text_area("Course Description")
            instructor = st.text_input("Instructor Name")

            submitted = st.form_submit_button("Add Course")

            if submitted:
                if title.strip() and instructor.strip():
                    try:
                        response = requests.post(
                            f"{API_URL}/api/courses",
                            params={
                                "title": title,
                                "description": description,
                                "instructor": instructor
                            },
                            timeout=5
                        )

                        response.raise_for_status()

                        st.success("Course added successfully!")

                    except requests.RequestException as error:
                        st.error(f"Could not add course: {error}")

                else:
                    st.warning(
                        "Course title and instructor are required."
                    )

        st.divider()
        st.subheader("Available Courses")

        courses = fetch_courses()

        if courses is not None:
            if courses:
                for course in courses:
                    with st.container(border=True):
                        st.write(f"**{course['title']}**")
                        st.write(course["description"])
                        st.caption(course["instructor"])
            else:
                st.info("No courses added yet.")

    elif page == "Student Analytics":
        st.title("📊 Student Analytics")

        st.info(
            "Machine Learning-based student risk analysis "
            "will be added in a future step."
        )


st.sidebar.divider()
st.sidebar.caption("LearnMate AI | Capstone Project")
