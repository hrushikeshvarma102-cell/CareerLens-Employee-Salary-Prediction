
# CareerLens | Employee Salary Prediction & Career Analytics Dashboard

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-ANN-orange)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-green)

## Project Overview

CareerLens is an educational machine learning application designed to estimate employee salaries using Artificial Neural Networks (ANN) and provide interactive career analytics.

The application combines historical salary data, data preprocessing, exploratory data analysis, neural network training, model evaluation, job-listing collection and an interactive Streamlit dashboard.

## Dashboard Preview

![Salary Prediction Dashboard](reports/screenshots/salary-dashboard.png)

## Project Objectives

- Understand the end-to-end ANN workflow.
- Collect and analyze publicly available salary data.
- Perform data cleaning and feature engineering.
- Develop an ANN regression model.
- Evaluate and optimize model performance.
- Build an interactive career analytics dashboard.

## Key Features

- Annual and monthly salary prediction in INR.
- Adjustable USD-to-INR currency conversion.
- Interactive career analytics dashboard.
- Experience-level and job-role analysis.
- Location-based salary comparison.
- Remote-work analysis.
- Correlation heatmap.
- CSV dataset upload and exploration.
- Missing value and duplicate detection.
- Web scraping module for authorized HTML job pages.
- Model performance visualization.
- Downloadable salary predictions.
- Professional dark-themed interface.

## Dataset Information

| Data Source | Records | Purpose |
|---|---:|---|
| Kaggle Salary Dataset | 3,755 | Historical salary data |
| Prepared Dataset | 2,583 | ANN development |
| BLS Salary Dataset | 831 | Occupational benchmarking |
| Remote OK API | 100 | Job-listing analytics |

### Data Sources

- [Kaggle Data Science Salaries](https://www.kaggle.com/datasets/arnabchaki/data-science-salaries-2023)
- [U.S. Bureau of Labor Statistics](https://www.bls.gov/oes/2023/may/oes_nat.htm)
- [Remote OK API](https://remoteok.com/api)

The prepared historical dataset includes 93 job roles. BLS and Remote OK data provide contextual analytics and are kept separate from individual salary training observations.

## Input Features

| Feature | Description |
|---|---|
| Job Title | Employee job role |
| Experience Level | Entry, Mid, Senior or Executive |
| Company Size | Small, Medium or Large |
| Location | Company location |
| Employment Type | Full-time, Part-time, Contract or Freelance |
| Work Year | Historical salary year |
| Remote Ratio | Percentage of remote work |

Target variable: Annual salary in USD.

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Data Collection] --> B[Data Cleaning]
    B --> C[Exploratory Data Analysis]
    C --> D[Train Validation Test Split]
    D --> E[Feature Encoding and Scaling]
    E --> F[ANN Model Training]
    F --> G[Hyperparameter Tuning]
    G --> H[Model Evaluation]
    H --> I[Save Trained Model]
    I --> J[Streamlit Application]
    K[Job Listing Collection] --> L[Contextual Role Matching]
    M[BLS Benchmarks] --> L
    L --> J
```

## Exploratory Data Analysis

### Salary Distribution

![Salary Distribution](reports/graphs/salary_distribution.png)

### Experience Level Distribution

![Experience Distribution](reports/graphs/experience_distribution.png)

### Job Role vs Salary

![Job Role Analysis](reports/graphs/job_title_salary.png)

### Location vs Salary

![Location Analysis](reports/graphs/location_salary.png)

### Experience Level vs Salary

![Experience Level Analysis](reports/graphs/experience_level_salary.png)

### Correlation Heatmap

![Correlation Heatmap](reports/graphs/correlation.png)

## ANN Architecture

| Parameter | Configuration |
|---|---|
| Model Type | Artificial Neural Network |
| Hidden Layer | Dense layer with 32 neurons |
| Activation Function | ReLU |
| Output Layer | Linear |
| Optimizer | Adam |
| Learning Rate | 0.003 |
| Batch Size | 64 |
| Recorded Epochs | 9 |
| Loss Function | Mean Squared Error |
| Saved Training Backend | Keras with PyTorch |

### Dataset Split

| Dataset | Records |
|---|---:|
| Training | 1,652 |
| Validation | 414 |
| Testing | 517 |

## Model Performance

| Evaluation Metric | ANN Result | Mean Baseline |
|---|---:|---:|
| MAE (USD) | 41,347.32 | 52,542.73 |
| MSE (USD²) | 2,954,158,848.00 | 4,506,306,861.07 |
| RMSE (USD) | 54,352.17 | 67,129.03 |
| R² Score | 0.3395 | -0.0075 |

The ANN performs better than the mean salary baseline. However, prediction errors remain substantial, and R² should not be interpreted as classification accuracy.

### Training and Validation Loss

![Training Loss](reports/graphs/training_loss.png)

### Model Performance Dashboard

![Model Performance](reports/screenshots/model-performance.png)

## Application Screenshots

### Salary Prediction

![Salary Prediction](reports/screenshots/salary-prediction.png)

### Career Analytics Dashboard

![Career Analytics](reports/screenshots/career-analytics.png)

### Interactive Correlation Heatmap

![Interactive Heatmap](reports/screenshots/correlation-heatmap.png)

### Dataset Explorer

![Dataset Explorer](reports/screenshots/dataset-explorer.png)

### Web Scraping Interface

![Web Scraping](reports/screenshots/web-scraping.png)

The web scraping interface supports extraction from authorized HTML job pages. Actual HTML collection must be demonstrated separately.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing and evaluation |
| Keras | ANN development |
| TensorFlow / PyTorch | Deep learning backends |
| Matplotlib | Data visualization |
| Plotly | Interactive charts |
| Streamlit | Web application |
| BeautifulSoup | HTML extraction |
| Requests | API collection |
| Joblib | Preprocessing artifact storage |
| ReportLab | PDF report generation |
| GitHub | Version control |

## Installation and Setup

Python 3.12 is recommended.

### Step 1: Clone Repository

```powershell
git clone https://github.com/hrushikeshvarma102-cell/CareerLens-Employee-Salary-Prediction.git
cd CareerLens-Employee-Salary-Prediction
```

### Step 2: Create Virtual Environment

```powershell
py -3.12 -m venv .venv
```

### Step 3: Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 4: Run Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

The packaged model and preprocessing artifacts allow prediction without retraining.

## Project Structure

```text
CareerLens-Employee-Salary-Prediction/
|
|-- app.py
|-- README.md
|-- requirements.txt
|
|-- assets/
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- models/
|   |-- salary_ann.keras
|   |-- preprocessor.joblib
|   |-- target_scaler.joblib
|   |-- metadata.json
|   |-- history.csv
|   |-- tuning.csv
|   |-- test_predictions.csv
|
|-- src/
|   |-- data_collection.py
|   |-- web_scraping.py
|   |-- html_scraping.py
|   |-- job_html_scraping.py
|   |-- integration.py
|   |-- eda.py
|   |-- train_model.py
|   |-- predict.py
|   |-- report.py
|
|-- notebooks/
|-- reports/
|   |-- Project_Report.pdf
|   |-- graphs/
|   |-- screenshots/
|   |-- test_results.txt
|
|-- tests/
```

## Real-World Applications

- HR Analytics
- Salary Benchmarking
- Career Planning
- Workforce Analytics
- Recruitment Research
- Compensation Analysis

## Project Documentation

- [Project Report PDF](reports/Project_Report.pdf)
- [Model Metadata](models/metadata.json)
- [Hyperparameter Tuning Results](models/tuning.csv)
- [Training History](models/history.csv)
- [Test Results](reports/test_results.txt)

## Limitations

- The model uses historical salary records from 2020 to 2023.
- INR predictions are currency conversions, not India-specific salary forecasts.
- Individual employee skills, education and exact experience years are unavailable in the training dataset.
- Prediction accuracy varies across job roles and locations.
- Actual HTML scraping and related dataset integration require further demonstration.
- The existing PDF report predates the HTML scraping module.
- This project is intended for educational use, not automated hiring or compensation decisions.

## Future Enhancements

- India-specific salary prediction.
- Real-time salary data integration.
- Skill gap analysis.
- Advanced model optimization.
- Career recommendation system.
- Expanded salary benchmarking.
- Cloud deployment.

## Academic Project

Developed as an assisted educational project for the Employee Salary Prediction and Career Analytics Dashboard using ANN assignment.

## Acknowledgments

- Cambridge Infotech
- Project Trainer
- Kaggle Dataset Contributors
- U.S. Bureau of Labor Statistics
- Remote OK

## Author

**Hrushikesh Varma**

[GitHub Profile](https://github.com/hrushikeshvarma102-cell)

---

**CareerLens — Exploring Career Opportunities Through Data and Artificial Intelligence.**
