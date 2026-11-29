# CareerLens — Employee Salary Prediction & Career Analytics Dashboard

**Artificial Neural Network (ANN) regression | Python 3.12 | Keras | Streamlit**

CareerLens is an educational, end-to-end machine learning project that estimates annual employee salaries from historical data-science salary records and provides interactive career analytics. It combines a trained dense neural network, data preprocessing, model evaluation, public job-listing collection and a dark-themed Streamlit dashboard.

> Predictions are educational estimates, not guaranteed compensation or current market quotes. The model predicts annual USD salary; INR amounts are conversions using a manually selected exchange rate, not India-specific salary forecasts.

## Dashboard preview

![CareerLens salary prediction dashboard](reports/screenshots/salary-dashboard.png)

## Features

- Annual and monthly salary prediction in INR, with adjustable USD-to-INR conversion and CSV download.
- Interactive career analytics: salary distribution, experience levels, job roles, company sizes, locations, employment types, work years and remote work.
- Numeric correlation heatmap and role-based salary comparison.
- Dataset Explorer: search, filter, upload and inspect CSV files, check missing values and duplicates, save raw data and download filtered records.
- Model Performance: MAE, MSE, RMSE, R², baseline comparison, hyperparameter trials, learning curves and actual-versus-predicted salary.
- BLS occupational salary benchmarks and Remote OK job-listing context.
- Web Scraping module: extract structured job postings from permitted saved HTML pages; save source information and related-role analytics.
- Saved ANN model, preprocessing pipeline, EDA charts and PDF project report.

## Dataset and data sources

| Source | Records | Purpose |
| --- | ---: | --- |
| [Data Science Salaries 2023 (Kaggle)](https://www.kaggle.com/datasets/arnabchaki/data-science-salaries-2023) | 3,755 raw; 2,583 prepared | Individual historical salary observations, 2020–2023 |
| [BLS May 2023 Occupational Employment and Wage Statistics](https://www.bls.gov/oes/2023/may/oes_nat.htm) | 831 detailed occupations | US occupational wage benchmarks |
| [Remote OK public API](https://remoteok.com/api) | 100 job listings | Related job titles and skill tags for contextual analytics |

The prepared salary dataset contains 93 job titles. The ANN uses seven inputs: job title, company size, company location, employment type, experience level, work year and remote-work ratio. The target is annual salary in USD. Education, individual employee skills and exact experience years are not available in the historical dataset and are not fabricated.

BLS benchmarks are matched through occupation codes, year and country; Remote OK data are matched by related job-title families. These contextual tables are separate from the ANN training dataset. Posted wages and employee salaries are not treated as interchangeable. Verify data licensing and reuse permissions before publishing raw source files.

## Machine learning workflow

```mermaid
flowchart TD
    A[Kaggle historical salary data] --> B[Normalize and clean]
    B --> C[Train / validation / test split]
    C --> D[Fit encoders and scalers on training data]
    D --> E[Train dense ANN and tune on validation set]
    E --> F[Evaluate on held-out test data]
    F --> G[Save model and preprocessing artifacts]
    G --> H[Streamlit salary prediction]
    B --> I[EDA and career analytics]
    J[BLS benchmarks and Remote OK API data] --> K[Contextual role matching]
    B --> K
    K --> I
    L[Authorized HTML job pages] --> M[HTML extraction and provenance]
    M --> K
```

Preprocessing includes duplicate removal, positive finite salary validation, missing-value handling, categorical one-hot encoding and numerical scaling. The target is also scaled during training and converted back to USD for evaluation. Three configurations are compared using validation MAE; early stopping monitors validation loss. Test data are not used to choose the architecture.

### ANN architecture and training

| Parameter | Selected configuration |
| --- | --- |
| Hidden layers | One dense layer, 32 neurons |
| Activation | ReLU |
| Output | One linear neuron |
| Optimizer | Adam |
| Learning rate | 0.003 |
| Batch size | 64 |
| Loss | Mean squared error on scaled target |
| Recorded training epochs | 9 |
| Data split | 1,652 train / 414 validation / 517 test |
| Saved training backend | Keras with PyTorch |

### Model evaluation

Metrics below are from the packaged `models/metadata.json`, on the held-out test set; the comparison baseline predicts the training-set mean salary.

| Metric | ANN | Mean baseline |
| --- | ---: | ---: |
| MAE (USD) | 41,347.32 | 52,542.73 |
| MSE (USD²) | 2,954,158,848.00 | 4,506,306,861.07 |
| RMSE (USD) | 54,352.17 | 67,129.03 |
| R² | 0.3395 | -0.0075 |

The ANN improves on the mean baseline, but prediction errors remain substantial. R² is a regression statistic, not a percentage accuracy score.

![Model evaluation dashboard and training curves](reports/screenshots/model-performance.png)

## Application screenshots

### Salary prediction

![Annual and monthly INR salary prediction](reports/screenshots/salary-prediction.png)

Example output captured from the preceding dashboard build using the same saved model. INR values are converted estimates.

### Career analytics dashboard

![Experience-level distribution and dashboard metrics](reports/screenshots/career-analytics.png)

![Correlation heatmap showing work year, remote ratio and salary](reports/screenshots/correlation-heatmap.png)

The heatmap screenshot is from the preceding dashboard build; it uses the same prepared salary dataset.

### Dataset Explorer

![Prepared salary dataset preview](reports/screenshots/dataset-explorer.png)

### Web Scraping

![Web scraping HTML upload interface](reports/screenshots/web-scraping.png)

The screenshot shows the implemented interface before a genuine HTML extraction was saved. It is not evidence of a completed HTML scrape. The existing Remote OK API snapshot is a separate collection.

<details>
<summary>Source code and development environment</summary>

![Python source code in VS Code](reports/screenshots/source-code.png)

![Project files and development environment](reports/screenshots/development-environment.png)

</details>

## Technologies used

| Technology | Purpose |
| --- | --- |
| Python 3.12 | Application and data pipeline |
| Pandas, NumPy | Data processing and numerical operations |
| scikit-learn, Joblib | Preprocessing, regression evaluation and saved artifacts |
| Keras, TensorFlow / PyTorch backend | ANN training and inference |
| Matplotlib, Plotly | EDA and interactive visualizations |
| Streamlit | Dashboard |
| Requests, BeautifulSoup, lxml | API and HTML extraction |
| ReportLab | PDF report generation |
| Git / GitHub | Version control and portfolio sharing |

## Installation and running locally (Windows)

Open the project folder containing `app.py` in VS Code and use its PowerShell terminal. Python 3.12 is recommended; Python 3.14 is not suitable for the TensorFlow version range pinned in this project.

**1. Create a virtual environment** (only if you do not already have a working one in this folder):

```powershell
py -3.12 -m venv .venv
```

If the installed Python 3.12 is registered under the Astral launcher tag, select it explicitly instead:

```powershell
py -V:Astral/CPython3.12.13 -m venv .venv
```

**2. Install dependencies:**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**3. Launch the application:**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) or the local URL printed in the terminal. Stop the server with `Ctrl+C`. Using the environment's Python executable directly avoids changing PowerShell execution policies.

The saved model uses standard Keras layers and was trained with the PyTorch backend. The default environment in `requirements.txt` uses TensorFlow. Local screenshots show the app running; the archived automated tests were run with the PyTorch backend, not TensorFlow. Load model and Joblib files only from trusted sources.

## Reproduce training and reports

The repository already includes prepared data and trained artifacts, so retraining is not required to launch the app. Run from the project root with the same Python 3.12 environment:

```powershell
.\.venv\Scripts\python.exe -m src.data_collection --kaggle data/raw/kaggle_salary.csv
.\.venv\Scripts\python.exe -m src.integration
.\.venv\Scripts\python.exe -m src.eda
.\.venv\Scripts\python.exe -m src.train_model
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m src.report
```

The packaged test log records eight passing tests, including HTML parser fixture tests. Those fixtures do not demonstrate real website collection. Retraining may change the metrics; regenerate the report and restart the app afterward.

## Web scraping workflow

1. Select a genuine job page whose terms permit collection and reuse. Save its HTML using the browser.
2. Open **Web Scraping** in the dashboard. Enter the original source URL and confirm permission.
3. Upload the saved HTML. The parser supports embedded `JobPosting` JSON-LD; provide CSS selectors if necessary.
4. Click **Extract HTML and integrate**. Inspect and download the scraped dataset and contextual analytics.

For live extraction on an authorized page, replace the example placeholder URL with that page's actual URL:

```powershell
.\.venv\Scripts\python.exe -m src.job_html_scraping --url "https://YOUR-AUTHORIZED-JOB-PAGE" --permission-confirmed
```

The CLI checks robots.txt and stops on access errors. Do not bypass access controls. Raw HTML, source URLs, collection timestamps and extracted observations are stored separately. Missing salary values are not invented, and uploading new data does not automatically retrain the ANN.

## Project structure

```text
Employee_Salary_Prediction/
├── .streamlit/config.toml
├── app.py
├── README.md
├── requirements.txt
├── run.ps1
├── assets/
├── data/
│   ├── raw/                 # Original datasets and job listings
│   ├── processed/           # ANN dataset and enriched analytics
│   └── bls_salary_benchmarks.csv
├── models/
│   ├── salary_ann.keras
│   ├── preprocessor.joblib
│   ├── target_scaler.joblib
│   ├── metadata.json
│   ├── history.csv
│   ├── tuning.csv
│   └── test_predictions.csv
├── src/
│   ├── data_collection.py
│   ├── web_scraping.py
│   ├── job_html_scraping.py
│   ├── html_scraping.py
│   ├── integration.py
│   ├── eda.py
│   ├── train_model.py
│   ├── predict.py
│   └── report.py
├── reports/
│   ├── Project_Report.pdf
│   ├── graphs/
│   ├── screenshots/
│   └── test_results.txt
└── tests/
```

## Report and limitations

- [Project report (PDF)](reports/Project_Report.pdf)
- [Saved model metadata](models/metadata.json)
- [Hyperparameter comparison](models/tuning.csv)
- [Automated test log](reports/test_results.txt)

The existing PDF covers the historical salary experiment and predates the new HTML module. Genuine HTML collection and its integration demonstration remain pending in the supplied project snapshot. Skills-versus-salary and education analysis require compatible real employee-level data. The model reflects 2020–2023 historical records; it does not guarantee a current salary, and predictions for sparsely represented profiles can be unreliable.

## Academic submission and acknowledgment

Developed as an assisted educational project for the Employee Salary Prediction & Career Analytics Dashboard using ANN assignment. Review and personalize the code and report, demonstrate your own implementation and disclose assistance according to your institution's academic integrity rules. Complete the required real scraping demonstration, capture evidence of actual training, and verify all remaining requirements before submission. Keep virtual environments, cache folders and secrets out of GitHub and the submission ZIP.

**Acknowledgments:** Cambridge Infotech, the project trainer, Kaggle dataset contributors, the U.S. Bureau of Labor Statistics and Remote OK.
