import os
import streamlit as st
import requests

#API_URL = "http://127.0.0.1:8000"
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="LearnMate AI",
    page_icon="🎓",
    layout="wide"
)

# =====================================================
# SESSION STATE
# =====================================================

if "token" not in st.session_state:
    st.session_state.token = None

if "user" not in st.session_state:
    st.session_state.user = None


# =====================================================
# API HELPER
# =====================================================

def api_request(method, endpoint, **kwargs):

    headers = dict(kwargs.pop("headers", {}))

    if st.session_state.token:
        headers["Authorization"] = (
            f"Bearer {st.session_state.token}"
        )

    try:
        return requests.request(
            method,
            f"{API_URL}{endpoint}",
            headers=headers,
            timeout=15,
            **kwargs
        )

    except requests.RequestException:
        st.error(
            "Cannot connect to backend. "
            "Make sure FastAPI is running."
        )
        return None


def show_api_error(response, fallback):

    if response is not None:

        try:
            detail = response.json().get(
                "detail",
                fallback
            )

        except (ValueError, AttributeError):
            detail = fallback

        st.error(str(detail))


# =====================================================
# AUTHENTICATION
# =====================================================

def login(email, password):

    try:

        response = requests.post(
            f"{API_URL}/api/login",
            json={
                "email": email,
                "password": password
            },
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

        st.error(
            "Cannot connect to backend. "
            "Make sure FastAPI is running."
        )


def register(name, email, password):

    try:

        response = requests.post(
            f"{API_URL}/api/register",
            json={
                "name": name,
                "email": email,
                "password": password
            },
            timeout=15
        )

        if response.status_code == 200:

            st.success(
                "Registration successful! Please login."
            )

        else:
            show_api_error(response, "Registration failed")

    except requests.RequestException:

        st.error(
            "Cannot connect to backend. "
            "Make sure FastAPI is running."
        )


# =====================================================
# DATA HELPERS
# =====================================================

def fetch_available_courses():

    response = api_request(
        "GET",
        "/api/courses"
    )

    if response is not None and response.status_code == 200:
        return response.json()

    if response is not None:
        show_api_error(response, "Could not load courses")

    return None


def fetch_my_courses():

    response = api_request(
        "GET",
        "/api/my-courses"
    )

    if response is not None and response.status_code == 200:
        return response.json()

    if response is not None:
        show_api_error(
            response,
            "Could not load enrolled courses"
        )

    return None


def fetch_course_lessons(course_id):

    response = api_request(
        "GET",
        f"/api/courses/{course_id}/lessons"
    )

    if response is not None and response.status_code == 200:
        return response.json()

    if response is not None:
        show_api_error(response, "Could not load lessons")

    return None


def fetch_course_progress(course_id):

    response = api_request(
        "GET",
        f"/api/courses/{course_id}/progress"
    )

    if response is not None and response.status_code == 200:
        return response.json()

    if response is not None:
        show_api_error(
            response,
            "Could not load course progress"
        )

    return None


def enroll_course(course_id):

    response = api_request(
        "POST",
        f"/api/courses/{course_id}/enroll"
    )

    if response is not None and response.status_code == 200:

        st.success("Successfully enrolled!")
        st.rerun()

    elif response is not None:

        show_api_error(response, "Enrollment failed")


def mark_lesson_complete(lesson_id):

    response = api_request(
        "POST",
        f"/api/lessons/{lesson_id}/complete"
    )

    if response is not None and response.status_code == 200:

        st.success("Lesson marked as complete!")
        st.rerun()

    elif response is not None:

        show_api_error(
            response,
            "Could not update lesson progress"
        )


def track_lesson_view(lesson_id):
    """Record a lesson view once per explicit open action in this session."""
    response = api_request(
        "POST",
        f"/api/lessons/{lesson_id}/view"
    )

    if response is not None and response.status_code == 200:
        return True

    if response is not None:
        show_api_error(response, "Could not record lesson view")

    return False


# =====================================================
# LOGIN / REGISTER PAGE
# =====================================================

if st.session_state.user is None:

    st.title("🎓 LearnMate AI")

    st.caption(
        "AI-Powered Learning Management System"
    )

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

                if email.strip() and password:

                    login(
                        email.strip(),
                        password
                    )

                else:

                    st.warning(
                        "Enter email and password."
                    )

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

                if name.strip() and email.strip() and password:

                    register(
                        name.strip(),
                        email.strip(),
                        password
                    )

                else:

                    st.warning(
                        "Please fill in all fields."
                    )

    st.stop()


# =====================================================
# LOGGED-IN USER INFORMATION
# =====================================================

user = st.session_state.user
role = user["role"]

st.sidebar.title("🎓 LearnMate AI")

st.sidebar.write(
    f"Welcome, {user['name']}"
)

st.sidebar.caption(
    f"Role: {role.title()}"
)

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
            "My Progress",
            "AI Risk Prediction"
        ]
    )

    # -------------------------------------------------
    # STUDENT DASHBOARD
    # -------------------------------------------------

    if page == "Dashboard":

        st.title("🎓 Student Dashboard")

        st.write(
            f"Welcome, {user['name']}!"
        )

        courses = fetch_my_courses()

        if courses is not None:

            st.metric(
                "Enrolled Courses",
                len(courses)
            )

            st.subheader("My Learning")

            if courses:

                for course in courses:

                    st.write(
                        f"📚 {course['title']}"
                    )

            else:

                st.info(
                    "You have not enrolled in any course yet."
                )

    # -------------------------------------------------
    # AVAILABLE COURSES
    # -------------------------------------------------

    elif page == "Available Courses":

        st.title("📚 Available Courses")

        courses = fetch_available_courses()
        my_courses = fetch_my_courses()

        if courses is not None and my_courses is not None:

            enrolled_ids = {
                course["id"]
                for course in my_courses
            }

            if not courses:
                st.info("No courses available yet.")

            for course in courses:

                with st.container(border=True):

                    st.subheader(course["title"])

                    st.write(
                        course.get("description")
                        or "No description provided."
                    )

                    st.caption(
                        f"Instructor: "
                        f"{course.get('instructor', 'N/A')}"
                    )

                    if course["id"] in enrolled_ids:

                        st.success("Already Enrolled")

                    elif st.button(
                        "Enroll Now",
                        key=f"enroll_{course['id']}"
                    ):

                        enroll_course(course["id"])

    # -------------------------------------------------
    # MY COURSES
    # -------------------------------------------------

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

                    st.write(
                        course.get("description")
                        or "No description provided."
                    )

                    st.caption(
                        f"Instructor: "
                        f"{course.get('instructor', 'N/A')}"
                    )

                    if course.get("enrolled_at"):

                        st.caption(
                            f"Enrolled at: {course['enrolled_at']}"
                        )

    # -------------------------------------------------
    # LEARN COURSE
    # -------------------------------------------------

    elif page == "Learn Course":

        st.title("📘 Learn Course")

        courses = fetch_my_courses()

        if courses is not None:

            if not courses:

                st.info(
                    "Enroll in a course first "
                    "to access its lessons."
                )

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

                    percentage = float(
                        progress.get(
                            "progress_percentage",
                            progress.get("percentage", 0)
                        )
                    )

                    st.subheader("Course Progress")

                    st.progress(
                        max(0.0, min(1.0, percentage / 100))
                    )

                    st.caption(
                        f"{progress.get('completed_lessons', 0)} "
                        f"of {progress.get('total_lessons', 0)} "
                        f"lessons completed ({percentage:.1f}%)"
                    )

                lessons = fetch_course_lessons(course_id)

                if lessons is not None:

                    if not lessons:

                        st.info(
                            "No lessons have been added "
                            "to this course yet."
                        )

                    else:

                        st.subheader("Course Lessons")
                        st.caption(
                            "Select a lesson and click Open Lesson. "
                            "Your lesson view will then be recorded."
                        )

                        # Keep the currently opened lesson in Streamlit session state.
                        opened_lesson_key = f"opened_lesson_{course_id}"
                        if opened_lesson_key not in st.session_state:
                            st.session_state[opened_lesson_key] = None

                        for index, lesson in enumerate(lessons, start=1):

                            lesson_id = lesson["id"]

                            with st.container(border=True):

                                st.markdown(
                                    f"**Lesson {index}: {lesson['title']}**"
                                )

                                if lesson.get("completed"):
                                    st.success("Completed")

                                if st.button(
                                    "Open Lesson",
                                    key=f"open_lesson_{course_id}_{lesson_id}"
                                ):
                                    with st.spinner("Opening lesson..."):
                                        tracked = track_lesson_view(lesson_id)

                                    if tracked:
                                        st.session_state[opened_lesson_key] = lesson_id
                                        st.rerun()

                                if st.session_state[opened_lesson_key] == lesson_id:

                                    st.divider()
                                    st.write(lesson.get("content", "No lesson content available."))

                                    if lesson.get("completed"):
                                        st.success("You have completed this lesson.")
                                    elif st.button(
                                        "Mark as Complete",
                                        key=f"complete_{course_id}_{lesson_id}"
                                    ):
                                        mark_lesson_complete(lesson_id)

    # -------------------------------------------------
    # MY PROGRESS
    # -------------------------------------------------

    elif page == "My Progress":

        st.title("📊 My Learning Progress")

        courses = fetch_my_courses()

        if courses is not None:

            if not courses:

                st.info(
                    "Enroll in a course to start tracking progress."
                )

            else:

                for course in courses:

                    with st.container(border=True):

                        st.subheader(course["title"])

                        progress = fetch_course_progress(
                            course["id"]
                        )

                        if progress is not None:

                            percentage = float(
                                progress.get(
                                    "progress_percentage",
                                    0
                                )
                            )

                            st.progress(
                                max(
                                    0.0,
                                    min(1.0, percentage / 100)
                                )
                            )

                            st.write(
                                f"Completed: "
                                f"{progress.get('completed_lessons', 0)} / "
                                f"{progress.get('total_lessons', 0)} lessons"
                            )

                            st.caption(
                                f"Progress: {percentage:.1f}%"
                            )

    # -------------------------------------------------
    # AI RISK PREDICTION
    # -------------------------------------------------

    elif page == "AI Risk Prediction":

        st.title("🤖 AI Student Risk Prediction")

        st.write(
            "Run a demonstration prediction using the "
            "OULAD-trained model. This form currently uses "
            "manually entered OULAD-compatible features; "
            "it does not yet read activity automatically "
            "from your LearnMate account."
        )

        st.warning(
            "Research demo only: this model was trained on "
            "historical UK Open University data (OULAD), "
            "not Jahangirnagar University student data. "
            "A Low Risk result is not a guarantee of future "
            "academic outcomes."
        )

        with st.form("risk_prediction_form"):

            st.subheader("Observation checkpoint")

            checkpoint_week = st.selectbox(
                "Select checkpoint week",
                [2, 4, 6, 8],
                index=0
            )

            cutoff_day = checkpoint_week * 7

            st.subheader("Course and student context")

            col1, col2 = st.columns(2)

            with col1:

                code_module = st.selectbox(
                    "OULAD course module",
                    ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]
                )

                gender = st.selectbox(
                    "Gender category",
                    ["M", "F"]
                )

                highest_education = st.selectbox(
                    "Highest education",
                    [
                        "A Level or Equivalent",
                        "HE Qualification",
                        "Lower Than A Level",
                        "No Formal quals",
                        "Post Graduate Qualification"
                    ]
                )

                num_of_prev_attempts = st.number_input(
                    "Previous attempts",
                    min_value=0,
                    max_value=10,
                    value=0,
                    step=1
                )

            with col2:

                code_presentation = st.selectbox(
                    "OULAD presentation",
                    ["2013J", "2014J", "2014B"]
                )

                age_band = st.selectbox(
                    "Age band",
                    ["0-35", "35-55", "55<="]
                )

                studied_credits = st.number_input(
                    "Studied credits",
                    min_value=0,
                    max_value=300,
                    value=60,
                    step=10
                )

            st.subheader(
                "Learning engagement by selected checkpoint"
            )

            col3, col4 = st.columns(2)

            with col3:

                total_clicks = st.number_input(
                    "Total LMS clicks",
                    min_value=0,
                    value=100,
                    step=10
                )

                active_days = st.number_input(
                    "Active days",
                    min_value=0,
                    max_value=cutoff_day,
                    value=min(10, cutoff_day),
                    step=1
                )

                first_activity_day = st.number_input(
                    "First activity day",
                    min_value=0,
                    max_value=cutoff_day,
                    value=0,
                    step=1
                )

            with col4:

                last_activity_day = st.number_input(
                    "Last activity day",
                    min_value=0,
                    max_value=cutoff_day,
                    value=min(13, cutoff_day),
                    step=1
                )

            submitted = st.form_submit_button(
                "Predict Student Risk",
                type="primary"
            )

        if submitted:

            if active_days == 0 and total_clicks > 0:

                st.error(
                    "Active days must be greater than zero "
                    "when clicks are recorded."
                )

            elif active_days > 0 and total_clicks == 0:

                st.error(
                    "Total clicks must be greater than zero "
                    "when active days are recorded."
                )

            elif active_days == 0 and total_clicks == 0:

                st.error(
                    "Please enter valid learning engagement data."
                )

            elif first_activity_day > last_activity_day:

                st.error(
                    "First activity day cannot be after last activity day."
                )

            elif active_days > (
                last_activity_day - first_activity_day + 1
            ):

                st.error(
                    "Active days cannot exceed the selected "
                    "activity period."
                )

            else:

                mean_clicks_per_active_day = (
                    total_clicks / active_days
                )

                activity_span_days = (
                    last_activity_day - first_activity_day
                )

                payload = {
                    "checkpoint_week": int(checkpoint_week),

                    "features": {
                        "code_module": code_module,
                        "code_presentation": code_presentation,
                        "gender": gender,
                        "highest_education": highest_education,
                        "age_band": age_band,
                        "num_of_prev_attempts": int(
                            num_of_prev_attempts
                        ),
                        "studied_credits": int(studied_credits),
                        "total_clicks": int(total_clicks),
                        "active_days": int(active_days),
                        "first_activity_day": int(
                            first_activity_day
                        ),
                        "last_activity_day": int(
                            last_activity_day
                        ),
                        "mean_clicks_per_active_day": float(
                            mean_clicks_per_active_day
                        ),
                        "activity_span_days": int(
                            activity_span_days
                        ),
                        "checkpoint_week": int(checkpoint_week)
                    }
                }

                with st.spinner(
                    "The ML model is analyzing the supplied features..."
                ):

                    response = api_request(
                        "POST",
                        "/api/ml/predict",
                        json=payload
                    )

                if (
                    response is not None
                    and response.status_code == 200
                ):

                    result = response.json().get(
                        "prediction_result",
                        {}
                    )

                    st.divider()

                    st.subheader("📊 Prediction Result")

                    probability = float(
                        result.get(
                            "withdrawal_probability",
                            0.0
                        )
                    )

                    risk_category = result.get(
                        "risk_category",
                        "Unknown"
                    )

                    metric_col1, metric_col2, metric_col3 = (
                        st.columns(3)
                    )

                    metric_col1.metric(
                        "Withdrawal probability",
                        f"{probability * 100:.2f}%"
                    )

                    metric_col2.metric(
                        "Risk category",
                        risk_category
                    )

                    metric_col3.metric(
                        "Checkpoint",
                        f"Week {result.get('checkpoint_week', checkpoint_week)}"
                    )

                    st.progress(
                        max(
                            0.0,
                            min(1.0, probability)
                        )
                    )

                    st.caption(
                        f"Model: {result.get('model_used', 'N/A')} | "
                        f"Decision threshold: "
                        f"{result.get('threshold', 'N/A')}"
                    )

                    st.info(
                        "This is a model-generated estimate for "
                        "research demonstration. It should not be "
                        "used as the sole basis for decisions "
                        "about a student."
                    )

                elif response is not None:

                    show_api_error(
                        response,
                        "Risk prediction failed"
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
            "Manage Lessons",
            "Student Analytics",
            "Activity Analytics"
        ]
    )

    # -------------------------------------------------
    # INSTRUCTOR DASHBOARD
    # -------------------------------------------------

    if page == "Dashboard":

        st.title("👨‍🏫 Instructor Dashboard")

        st.write(
            f"Welcome, {user['name']}!"
        )

        all_courses = fetch_available_courses()

        own_courses = (
            [
                course
                for course in all_courses
                if course.get("instructor") == user["name"]
            ]
            if all_courses is not None
            else None
        )

        if own_courses is not None:

            st.metric(
                "My Courses",
                len(own_courses)
            )

            st.subheader("Courses Created by Me")

            if own_courses:

                for course in own_courses:

                    st.write(
                        f"📚 {course['title']}"
                    )

            else:

                st.info(
                    "You have not created a course yet."
                )

    # -------------------------------------------------
    # MANAGE COURSES
    # -------------------------------------------------

    elif page == "Manage Courses":

        st.title("📚 Manage Courses")

        with st.form("add_course_form"):

            title = st.text_input("Course Title")

            description = st.text_area(
                "Course Description"
            )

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

                    if (
                        response is not None
                        and response.status_code == 200
                    ):

                        st.success(
                            "Course added successfully!"
                        )

                        st.rerun()

                    elif response is not None:

                        show_api_error(
                            response,
                            "Could not add course"
                        )

                else:

                    st.warning(
                        "Course title is required."
                    )

        st.divider()

        st.subheader("My Courses")

        all_courses = fetch_available_courses()

        if all_courses is not None:

            own_courses = [
                course
                for course in all_courses
                if course.get("instructor") == user["name"]
            ]

            if not own_courses:

                st.info(
                    "You have not created any courses yet."
                )

            for course in own_courses:

                with st.container(border=True):

                    st.subheader(course["title"])

                    st.write(
                        course.get("description")
                        or "No description provided."
                    )

    # -------------------------------------------------
    # MANAGE LESSONS
    # -------------------------------------------------

    elif page == "Manage Lessons":

        st.title("📝 Manage Lessons")

        all_courses = fetch_available_courses()

        if all_courses is not None:

            own_courses = [
                course
                for course in all_courses
                if course.get("instructor") == user["name"]
            ]

            if not own_courses:

                st.info(
                    "Create a course first. "
                    "Then you can add lessons."
                )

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

                st.subheader(
                    f"Add lesson to: {selected_course['title']}"
                )

                with st.form("add_lesson_form"):

                    lesson_title = st.text_input(
                        "Lesson Title"
                    )

                    lesson_content = st.text_area(
                        "Lesson Content",
                        height=180
                    )

                    submitted = st.form_submit_button(
                        "Add Lesson"
                    )

                    if submitted:

                        if (
                            lesson_title.strip()
                            and lesson_content.strip()
                        ):

                            response = api_request(
                                "POST",
                                f"/api/courses/{course_id}/lessons",
                                json={
                                    "title": lesson_title.strip(),
                                    "content": lesson_content.strip()
                                }
                            )

                            if (
                                response is not None
                                and response.status_code == 200
                            ):

                                st.success(
                                    "Lesson added successfully!"
                                )

                                st.rerun()

                            elif response is not None:

                                show_api_error(
                                    response,
                                    "Could not add lesson"
                                )

                        else:

                            st.warning(
                                "Both lesson title and content "
                                "are required."
                            )

                st.divider()

                st.subheader("Lessons in this Course")

                response = api_request(
                    "GET",
                    f"/api/instructor/courses/{course_id}/lessons"
                )

                if (
                    response is not None
                    and response.status_code == 200
                ):

                    lessons = response.json()

                    if not lessons:

                        st.info(
                            "No lessons added to this course yet."
                        )

                    else:

                        for number, lesson in enumerate(
                            lessons,
                            start=1
                        ):

                            with st.expander(
                                f"Lesson {number}: {lesson['title']}"
                            ):

                                st.write(
                                    lesson.get("content", "")
                                )

                elif response is not None:

                    show_api_error(
                        response,
                        "Could not load your lessons"
                    )

    # -------------------------------------------------
    # STUDENT ANALYTICS
    # IMPORTANT: This block is inside instructor role
    # -------------------------------------------------

    elif page == "Student Analytics":

        st.title("📊 Student Analytics")

        st.write(
            "Monitor course enrollment and student learning progress."
        )

        response = api_request(
            "GET",
            "/api/instructor/analytics"
        )

        if response is not None and response.status_code == 200:

            analytics = response.json()

            # Summary metrics
            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Total Courses",
                    analytics["total_courses"]
                )

                st.metric(
                    "Total Enrollments",
                    analytics["total_enrollments"]
                )

            with col2:

                st.metric(
                    "Completed Lesson Records",
                    analytics["total_completed_lesson_records"]
                )

                st.metric(
                    "Overall Completion",
                    f'{analytics["overall_completion_percentage"]}%'
                )

            st.divider()

            st.subheader("📚 Course-wise Analytics")

            courses = analytics["courses"]

            if courses:

                for course in courses:

                    with st.expander(
                        f'📘 {course["course_title"]}'
                    ):

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Enrolled Students",
                            course["enrolled_students"]
                        )

                        col2.metric(
                            "Total Lessons",
                            course["total_lessons"]
                        )

                        col3.metric(
                            "Completed Records",
                            course["completed_lesson_records"]
                        )

                        percentage = float(
                            course["completion_percentage"]
                        )

                        st.write("Course Completion")

                        st.progress(
                            max(
                                0.0,
                                min(1.0, percentage / 100)
                            )
                        )

                        st.caption(
                            f"{percentage:.2f}% completed"
                        )

            else:

                st.info(
                    "You have not created any courses yet."
                )

        elif response is not None:

            show_api_error(
                response,
                "Could not load student analytics"
            )


    # -------------------------------------------------
    # INSTRUCTOR ACTIVITY ANALYTICS
    # -------------------------------------------------

    elif page == "Activity Analytics":

        st.title("📈 Activity Analytics")
        st.write(
            "Track lesson views, lesson completions, and student "
            "engagement across your courses."
        )

        response = api_request(
            "GET",
            "/api/instructor/activity-analytics"
        )

        if response is not None and response.status_code == 200:

            analytics = response.json()

            st.subheader("📌 Overall Activity")

            col1, col2, col3, col4, col5 = st.columns(5)

            col1.metric(
                "My Courses",
                analytics.get("total_courses", 0)
            )
            col2.metric(
                "Lesson Views",
                analytics.get("total_lesson_views", 0)
            )
            col3.metric(
                "Lesson Completions",
                analytics.get("total_lesson_completions", 0)
            )
            col4.metric(
                "Activity Events",
                analytics.get("total_activity_events", 0)
            )
            col5.metric(
                "Active Students",
                analytics.get("active_students", 0)
            )

            st.divider()
            st.subheader("📚 Course-wise Activity")

            courses = analytics.get("courses", [])

            if courses:

                for course in courses:

                    with st.expander(
                        f'📘 {course.get("course_title", "Untitled Course")}'
                    ):

                        c1, c2, c3, c4 = st.columns(4)

                        c1.metric(
                            "Enrolled Students",
                            course.get("enrolled_students", 0)
                        )
                        c2.metric(
                            "Active Students",
                            course.get("active_students", 0)
                        )
                        c3.metric(
                            "Lesson Views",
                            course.get("total_views", 0)
                        )
                        c4.metric(
                            "Lesson Completions",
                            course.get("total_completions", 0)
                        )

                        st.caption(
                            f'Total lessons: {course.get("total_lessons", 0)}'
                        )

                        most_viewed = course.get("most_viewed_lesson")

                        if most_viewed:
                            st.success(
                                "Most viewed lesson: "
                                f'{most_viewed.get("lesson_title", "N/A")} '
                                f'({most_viewed.get("views", 0)} views)'
                            )
                        else:
                            st.info(
                                "No lesson views recorded for this course yet."
                            )

                        lesson_rows = course.get("lessons", [])

                        st.markdown("**Lesson-level activity**")

                        if lesson_rows:
                            st.dataframe(
                                [
                                    {
                                        "Lesson": item.get("lesson_title", ""),
                                        "Views": item.get("views", 0),
                                        "Completions": item.get("completions", 0)
                                    }
                                    for item in lesson_rows
                                ],
                                use_container_width=True,
                                hide_index=True
                            )
                        else:
                            st.info("No lessons are available in this course.")

            else:
                st.info(
                    "You have not created any courses yet, "
                    "so course activity will appear here later."
                )

            st.divider()
            st.subheader("👥 Student Activity")

            student_rows = analytics.get("student_activity", [])

            if student_rows:

                st.dataframe(
                    [
                        {
                            "Student": item.get("student_name", ""),
                            "Lesson Views": item.get("lesson_views", 0),
                            "Lesson Completions": item.get(
                                "lesson_completions", 0
                            ),
                            "Active Courses": item.get("active_courses", 0),
                            "Last Activity": item.get("last_activity") or "N/A"
                        }
                        for item in student_rows
                    ],
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Only students with at least one recorded lesson view "
                    "or completion are listed."
                )

            else:
                st.info(
                    "No student activity has been recorded yet. "
                    "When an enrolled student opens or completes a lesson, "
                    "their activity will appear here."
                )

        elif response is not None:

            show_api_error(
                response,
                "Could not load activity analytics"
            )


# =====================================================
# UNKNOWN ROLE
# =====================================================

else:

    st.error(
        "Unknown user role. Please contact the administrator."
    )


# =====================================================
# FOOTER
# =====================================================

st.sidebar.divider()

st.sidebar.caption(
    "LearnMate AI | Capstone Project"
)
