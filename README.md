# LearnMate AI – Intelligent Learning Management System

LearnMate AI is a role-based Learning Management System (LMS) that combines course management, student progress tracking, activity analytics, and machine-learning-based student withdrawal risk prediction.

## Key Features

### Student Features
- Student registration and login
- Student dashboard
- Browse available courses
- Enroll in courses
- Access course lessons
- Track lesson completion and learning progress
- View AI-based student risk predictions

### Instructor Features
- Instructor dashboard
- Create and manage courses
- Create and manage lessons
- Monitor student analytics
- Track student learning activities
- View course and activity statistics

### Machine Learning Features
- Early student withdrawal risk prediction
- OULAD dataset-based model development
- Prediction checkpoints at Weeks 2, 4, 6, and 8
- Logistic Regression and Random Forest models
- Model comparison and evaluation
- SHAP-based explainability
- Ablation, bootstrap, and calibration analysis

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI |
| Database | SQLite |
| ORM | SQLAlchemy |
| Authentication | JWT, Argon2 |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Explainable AI | SHAP |
| Model Storage | Joblib |
| API Server | Uvicorn |

## Project Structure

```text
LearnMate-AI/
├── backend/
│   ├── auth.py
│   ├── create_instructor.py
│   ├── database.py
│   ├── main.py
│   ├── manage_accounts.py
│   └── models.py
├── frontend/
│   └── app.py
├── ml/
│   ├── build_features.py
│   ├── prepare_training_data.py
│   ├── train_baseline.py
│   ├── train_advanced_models.py
│   ├── predictor.py
│   ├── explain_advanced_models.py
│   ├── ablation_study.py
│   ├── bootstrap_comparison.py
│   ├── calibration_analysis.py
│   ├── models/
│   └── results/
├── data/
├── docs/
├── .env.example
├── .gitignore
└── requirements.txt
```

## Installation and Setup


## Docker Setup

Make sure Docker Desktop is installed and running.

### Build and start the application

```bash
docker compose up --build -d
```

### Access the application

- Frontend: http://localhost:8501
- Backend: http://localhost:8000
- API Documentation: http://localhost:8000/docs

### Check running containers

```bash
docker compose ps
```

### View backend logs

```bash
docker compose logs -f backend
```

### Stop the application

```bash
docker compose down
```

The SQLite database is stored in a Docker named volume to preserve data across container restarts.

**Note:** Configure the required environment variables in `.env` before starting the application.



### 1. Clone the repository

```bash
git clone git@github.com:Monira2029/LMS.git
cd LMS
```

Alternatively, use the HTTPS repository URL:

`https://github.com/Monira2029/LMS`

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a template.

```env
SECRET_KEY=your_random_secret_key
```

Use a secure random secret key. Never commit the real `.env` file to GitHub.

### 5. Prepare the database

The application uses SQLite and SQLAlchemy. Database initialization is handled by the backend application.

### 6. Run the backend

Open a terminal and execute:

```bash
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Backend URL:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 7. Run the frontend

Open another terminal, activate the virtual environment, and execute:

```bash
streamlit run frontend/app.py
```

The Streamlit application will open in your browser.

## API Overview

The backend provides REST API endpoints for authentication, course management, enrollment, lesson progress, analytics, and ML predictions.

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | API status |
| `/api/dashboard` | GET | Dashboard data |
| `/api/courses` | GET | List courses |
| `/api/register` | POST | Register a user |
| `/api/login` | POST | User login |
| `/api/me` | GET | Current user information |
| `/api/ml/predict` | POST | Student risk prediction |
| `/api/instructor/analytics` | GET | Instructor analytics |
| `/api/instructor/activity-analytics` | GET | Activity analytics |

For complete request and response schemas, run the backend and visit `/docs`.

## Machine Learning Workflow

The ML component uses the Open University Learning Analytics Dataset (OULAD) to develop early student withdrawal prediction models.

Main workflow:

1. Inspect and prepare the dataset.
2. Generate behavioral and temporal features.
3. Prepare training and testing datasets.
4. Train baseline and advanced models.
5. Compare model performance.
6. Evaluate calibration and prediction reliability.
7. Analyze feature contributions using SHAP.

The experiments include student-level separation between training and testing data to reduce leakage.

**Important:** The OULAD dataset and trained model artifacts are not included in this GitHub repository. Download the dataset separately and regenerate the required model artifacts before running ML prediction functionality in a fresh clone.

## Model Evaluation

The experiments compare Logistic Regression and Random Forest using metrics such as:

- F1-score
- ROC-AUC
- PR-AUC
- Brier Score
- Expected Calibration Error (ECE)

The experimental results show small performance differences between baseline and advanced models. The results should not be interpreted as proof of a statistically significant improvement.

## Privacy and Responsible Use

- Passwords are hashed before storage.
- JWT-based authentication is used for protected endpoints.
- Environment secrets must remain outside version control.
- Student risk predictions are intended as decision-support information, not as a basis for automatic academic decisions.
- The OULAD dataset represents a different educational context; results should not be assumed to generalize to every university.

## Future Improvements

- Deploy the application publicly.
- Add automated testing and CI/CD.
- Improve model validation on additional student populations.
- Expand API documentation.
- Add further privacy and security controls.

## Author

**LearnMate AI – AI Engineering Capstone Project**

GitHub Repository: https://github.com/Monira2029/LMS
