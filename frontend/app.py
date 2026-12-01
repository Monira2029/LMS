
import streamlit as st

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="LearnMate AI",
    page_icon="🎓",
    layout="wide"
)

# --------------------------------
# 2. Sidebar Navigation
# --------------------------------

st.sidebar.title("🎓 LearnMate AI")
st.sidebar.caption("Learning Management System")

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

# --------------------------------
# 3. Student Dashboard
# --------------------------------

if role == "Student":

    if page == "Dashboard":

        st.title("🎓 Student Dashboard")
        st.write("Welcome to LearnMate AI!")

        st.divider()

        col1, col2, col3 = st.columns(3)

        col1.metric("Enrolled Courses", "3")
        col2.metric("Completed Lessons", "12")
        col3.metric("Learning Progress", "65%")

        st.subheader("My Learning Progress")

        st.progress(0.65)

        st.info(
            "Keep learning! Continue your courses "
            "to improve your progress."
        )

        st.subheader("Recent Activities")

        st.write("✅ Python Basics - Completed")
        st.write("📖 Machine Learning - In Progress")
        st.write("📝 Database Systems - Quiz Pending")

    elif page == "My Courses":

        st.title("📚 My Courses")

        courses = [
            "Python Programming",
            "Machine Learning",
            "Database Systems"
        ]

        for course in courses:
            st.subheader(course)
            st.write("Course materials and lessons will appear here.")
            st.divider()

    elif page == "My Progress":

        st.title("📊 My Learning Progress")

        st.metric("Overall Progress", "65%")
        st.progress(0.65)

        st.write("Python Programming: 90%")
        st.write("Machine Learning: 55%")
        st.write("Database Systems: 50%")


# --------------------------------
# 4. Instructor Dashboard
# --------------------------------

elif role == "Instructor":

    if page == "Dashboard":

        st.title("👨‍🏫 Instructor Dashboard")
        st.write("Welcome to the instructor panel!")

        st.divider()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Students", "120")
        col2.metric("Active Courses", "5")
        col3.metric("Students to Review", "8")

        st.subheader("Course Overview")

        st.write("Python Programming")
        st.progress(0.80)

        st.write("Machine Learning")
        st.progress(0.60)

        st.write("Database Systems")
        st.progress(0.45)

    elif page == "Manage Courses":

        st.title("📚 Manage Courses")

        course_name = st.text_input("Enter Course Name")

        if st.button("Add Course"):

            if course_name.strip():
                st.success(
                    f"{course_name} added to the demo interface."
                )
            else:
                st.warning("Please enter a course name.")

    elif page == "Student Analytics":

        st.title("📊 Student Analytics")

        st.info(
            "This section will later display student activity "
            "and Machine Learning-based early-warning results."
        )

        st.metric("Students Requiring Review", "8")


# --------------------------------
# 5. Footer
# --------------------------------

st.sidebar.divider()
st.sidebar.caption("LearnMate AI | Capstone Project")
