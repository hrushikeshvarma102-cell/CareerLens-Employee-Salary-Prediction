
# CareerLens — Employee Salary Prediction & Career Analytics Dashboard

![Python](https://img.shields.io/badge/Python-3.12-blue)
![ANN](https://img.shields.io/badge/Deep%20Learning-ANN-orange)
![Keras](https://img.shields.io/badge/Keras-Neural%20Network-red)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-green)

## Project Overview

CareerLens is an end-to-end educational machine learning project that predicts employee salaries using Artificial Neural Networks (ANN) and provides an interactive career analytics dashboard.

The project combines historical salary datasets, data preprocessing, exploratory data analysis, neural network training, hyperparameter tuning, model evaluation, web scraping functionality and Streamlit deployment.

## Dashboard Preview

![CareerLens Dashboard](reports/screenshots/Dashboard.png)

## Project Objectives

- Understand the end-to-end ANN workflow.
- Collect and analyze publicly available salary data.
- Perform data cleaning and feature engineering.
- Develop an ANN regression model.
- Evaluate and optimize model performance.
- Build an interactive career analytics dashboard.
- Develop a portfolio-level machine learning project.

## Key Features

- Employee salary prediction using ANN.
- Annual and monthly salary estimation in INR.
- Adjustable USD-to-INR exchange rate.
- Interactive career analytics dashboard.
- Experience-level salary analysis.
- Job-role and location-based salary comparison.
- Company-size and employment-type analysis.
- Remote-work analysis.
- Salary distribution visualization.
- Numeric correlation heatmap.
- CSV dataset upload and exploration.
- Missing value and duplicate detection.
- Authorized HTML web scraping module.
- Model performance visualization.
- Downloadable salary prediction results.
- Professional dark-themed user interface.

## Dataset Information

| Dataset | Records | Purpose |
|---|---:|---|
| Kaggle Salary Dataset | 3,755 | Historical salary observations |
| Prepared Dataset | 2,583 | ANN development |
| BLS Salary Dataset | 831 | Occupational salary benchmarking |
| Remote OK API | 100 | Job-listing analytics |

The prepared dataset contains 93 different job roles.

### Data Sources

- [Kaggle Data Science Salaries 2023](https://www.kaggle.com/datasets/arnabchaki/data-science-salaries-2023)
- [U.S. Bureau of Labor Statistics](https://www.bls.gov/oes/2023/may/oes_nat.htm)
- [Remote OK API](https://remoteok.com/api)

BLS and Remote OK data are used for contextual career analytics and benchmarking rather than being treated as individual employee salary observations.

## Input Features

| Feature | Description |
|---|---|
| Job Title | Employee professional role |
| Experience Level | Entry, Mid, Senior or Executive |
| Company Size | Small, Medium or Large |
| Location | Company country |
| Employment Type | Full-time, Part-time, Contract or Freelance |
| Work Year | Historical salary year |
| Remote Ratio | Percentage of remote work |

**Target Variable:** Annual salary in USD.

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Data Collection] --> B[Data Cleaning]
    B --> C[Exploratory Data Analysis]
    C --> D[Feature Engineering]
    D --> E[Train Validation Test Split]
    E --> F[Encoding and Scaling]
    F --> G[ANN Model Training]
    G --> H[Hyperparameter Tuning]
    H --> I[Model Evaluation]
    I --> J[Save Trained Model]
    J --> K[Streamlit Application]
    L[Job Listing Collection] --> M[Contextual Role Matching]
    N[BLS Salary Benchmarks] --> M
    M --> K
```

## Data Preprocessing

The preprocessing pipeline includes:

- Missing value handling.
- Duplicate removal.
- Data type conversion.
- Salary validation and standardization.
- Outlier identification.
- Categorical feature encoding.
- Numerical feature scaling.
- Train, validation and test splitting.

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

![Experience Salary Analysis](reports/graphs/experience_level_salary.png)

### Correlation Heatmap

![Correlation Heatmap](reports/graphs/correlation.png)

## ANN Architecture

The salary prediction model uses a dense Artificial Neural Network designed for regression.

| Parameter | Configuration |
|---|---|
| Model | Artificial Neural Network |
| Hidden Layer | Dense layer with 32 neurons |
| Activation Function | ReLU |
| Output Layer | Linear |
| Optimizer | Adam |
| Learning Rate | 0.003 |
| Batch Size | 64 |
| Recorded Epochs | 9 |
| Loss Function | Mean Squared Error |
| Training Backend | Keras with PyTorch |

### Dataset Split

| Dataset | Records |
|---|---:|
| Training Dataset | 1,652 |
| Validation Dataset | 414 |
| Testing Dataset | 517 |
| Total | 2,583 |

## Model Evaluation

The ANN model is evaluated using standard regression performance metrics.

| Evaluation Metric | ANN Result | Mean Baseline |
|---|---:|---:|
| MAE (USD) | 41,347.32 | 52,542.73 |
| MSE (USD²) | 2,954,158,848.00 | 4,506,306,861.07 |
| RMSE (USD) | 54,352.17 | 67,129.03 |
| R² Score | 0.3395 | -0.0075 |

The ANN performs better than the mean salary baseline. However, prediction errors remain substantial, and further optimization is required.

R² is a regression evaluation metric and should not be interpreted as percentage accuracy.

### Training and Validation Loss

![Training and Validation Loss](reports/graphs/training_loss.png)

## Application Screenshots

### 1. Salary Prediction Dashboard

![Salary Prediction Dashboard](reports/screenshots/Dashboard.png)

### 2. Career Analytics and Graphs

![Career Analytics Dashboard](reports/screenshots/graphs.png)

### 3. Dataset Explorer

![Dataset Explorer](reports/screenshots/data_preview.png)

### 4. Web Scraping Interface

![Web Scraping Interface](reports/screenshots/web_scraping.png)

The module supports structured job information extraction from authorized HTML pages. Actual HTML collection and integration results require separate verification.

### 5. Python Source Code

![Python Source Code](reports/screenshots/code.png)

### 6. Development Environment

![Development Environment](reports/screenshots/code_environment.png)

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Core programming |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Preprocessing and evaluation |
| Keras | ANN development |
| TensorFlow / PyTorch | Deep learning backends |
| Matplotlib | Data visualization |
| Plotly | Interactive analytics |
| Streamlit | Web application |
| BeautifulSoup | HTML extraction |
| Requests | Web data collection |
| Joblib | Model preprocessing artifacts |
| ReportLab | PDF report generation |
| Git and GitHub | Version control |

## Installation and Setup

Python 3.12 is recommended.

### Step 1 — Clone the Repository

```powershell
git clone https://github.com/hrushikeshvarma102-cell/CareerLens-Employee-Salary-Prediction.git
cd CareerLens-Employee-Salary-Prediction
```

### Step 2 — Create Virtual Environment

```powershell
py -3.12 -m venv .venv
```

### Step 3 — Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 4 — Run the Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

The project includes a saved ANN model, so retraining is not required to launch the application.

## Application Modules

### Salary Prediction

Allows users to enter professional information and estimate annual and monthly salaries.

### Career Analytics Dashboard

Provides interactive visualizations and salary comparisons across professional categories.

### Dataset Explorer

Allows users to inspect, upload, filter and download salary datasets.

### Model Performance

Displays regression metrics, training history, hyperparameter comparisons and model evaluation results.

### Web Scraping

Supports authorized HTML job-page extraction, dataset inspection and contextual career analytics.

### About Project

Provides information about the project objectives, methodology, model and limitations.

## Project Structure

```text
CareerLens-Employee-Salary-Prediction/
|
|-- app.py
|-- README.md
|-- requirements.txt
|
|-- assets/
|
|-- data/
|   |-- raw/
|   |-- processed/
|   |-- bls_salary_benchmarks.csv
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
|
|-- reports/
|   |-- Project_Report.pdf
|   |-- test_results.txt
|   |-- graphs/
|   |-- screenshots/
|       |-- Dashboard.png
|       |-- graphs.png
|       |-- data_preview.png
|       |-- web_scraping.png
|       |-- code.png
|       |-- code_environment.png
```

## Project Documentation

- [Project Report PDF](reports/Project_Report.pdf)
- [Model Metadata](models/metadata.json)
- [Hyperparameter Tuning Results](models/tuning.csv)
- [Training History](models/history.csv)
- [Automated Test Results](reports/test_results.txt)

## Real-World Applications

- HR Analytics
- Salary Benchmarking
- Career Planning
- Recruitment Research
- Workforce Analytics
- Employee Compensation Analysis

## Project Limitations

- The ANN uses historical salary data from 2020 to 2023.
- INR estimates are currency conversions, not India-specific salary forecasts.
- Education, individual employee skills and exact experience years are unavailable in the historical training dataset.
- Prediction performance varies across job roles and locations.
- Actual HTML scraping results and dataset integration require further verification.
- The existing PDF report predates the HTML scraping module.
- Salary predictions are educational estimates and are not guaranteed employment offers.

## Future Enhancements

- India-specific salary prediction.
- Current salary dataset integration.
- Advanced feature engineering.
- Skill gap analysis.
- Career recommendation system.
- Improved ANN model performance.
- Cloud deployment.

## Academic Project

This assisted educational project was developed for the Employee Salary Prediction and Career Analytics Dashboard using Artificial Neural Networks assignment.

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
