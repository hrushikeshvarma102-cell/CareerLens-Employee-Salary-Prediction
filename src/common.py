from pathlib import Path
import os
os.environ.setdefault('KERAS_BACKEND','tensorflow')
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw'; DATA=ROOT/'data/processed/salaries.csv'; MODELS=ROOT/'models'; GRAPHS=ROOT/'reports/graphs'
NUM=['experience_years','skill_count','work_year','remote_ratio']; CAT=['job_title','education','company_size','location','employment_type','skills']; FEATURES=['experience_years','skill_count']+CAT; TARGET='salary_usd'
