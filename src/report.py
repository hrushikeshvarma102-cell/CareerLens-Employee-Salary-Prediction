"""Generate the report from current historical data, metrics, and graphs."""
import json
import pandas as pd
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from src.common import ROOT, MODELS, GRAPHS, DATA, TARGET


def generate():
    meta=json.loads((MODELS/'metadata.json').read_text()); d=pd.read_csv(DATA)
    raw=pd.read_csv(ROOT/'data/raw/kaggle_salary.csv'); e=pd.read_csv(ROOT/'data/processed/enriched_salary_analytics.csv')
    jobs=pd.read_csv(ROOT/'data/raw/remoteok_jobs.csv'); b=pd.read_csv(ROOT/'data/bls_salary_benchmarks.csv')
    styles=getSampleStyleSheet(); flow=[]
    def p(t): flow.extend([Paragraph(t,styles['BodyText']),Spacer(1,8)])
    def h(t): flow.append(Paragraph(t,styles['Heading2']))
    def table(rows,widths):
        t=Table(rows,colWidths=widths); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#17324d')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eef4f7'),colors.white]),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7)])); flow.extend([t,Spacer(1,9)])
    def graph(name):
        path=GRAPHS/(name+'.png'); flow.append(Image(str(path),width=410,height=245,kind='proportional'))
    def page(): flow.append(PageBreak())
    flow.append(Paragraph('Employee Salary Prediction &amp; Career Analytics Dashboard',styles['Title']))
    p('CareerLens | Artificial Neural Networks | Historical data experiment')
    h('1. Objective'); p('Estimate historical annual salary from professional attributes using a dense ANN; explore salary patterns and provide a Streamlit interface with annual and monthly INR conversion. The project is educational, not a guaranteed salary offer or hiring tool.')
    h('2. Dataset information and data collection')
    table([['Source','Records','Use'],['Kaggle ds_salaries.csv',str(len(raw)),'Individual salary observations'],['BLS May 2023',str(len(b)),'US occupation benchmarks'],['Remote OK JSON API',str(len(jobs)),'Current job listing context']],[164,80,245])
    p('Kaggle source is the CSV supplied by the student; data cover 2020–2023. BLS national wage file is a downloaded government dataset, not individual salaries. Remote OK data were collected through the public API in the supplied project. Direct BLS HTML requests returned HTTP 403. HTML extraction code is included for a permitted saved page, but no real HTML scraping run is claimed.')
    p(f'An analytical left join uses a conservative occupation crosswalk, exact US location and matching year: {e.annual_mean_wage_usd.notna().sum():,} rows have a BLS wage benchmark. Remote listing counts and tags are matched by broad title families: {(e.remote_listing_count>0).sum():,} historical rows have related listings. Unmatched values remain missing. These contextual fields are excluded from ANN training because aggregate wage estimates and contemporary listings are not equivalent to individual historical salaries.')
    h('3. Data cleaning and preprocessing')
    p(f'Original rows: {len(raw):,}; raw exact duplicates: {raw.duplicated().sum():,}; final normalized rows: {len(d):,}. Identical observations after selecting model fields are removed conservatively to limit repeated records across splits. Nonpositive or nonfinite targets are rejected. Salary is standardized to the source annual USD column; original salary and currency are excluded from predictors to avoid leakage. Work year and remote ratio are retained. High but plausible salaries are retained rather than automatically removed using IQR.')
    page(); h('4. Features and exploratory analysis')
    p('Features: '+escape(', '.join(meta['features']))+'. Education, personal skills and exact years of experience are absent in the Kaggle source; no values are fabricated. Experience level is used instead. Job listing tags are contextual, not employee skill measurements.')
    table([['Split','Records'],['Training',str(meta['train'])],['Validation',str(meta['validation'])],['Held-out test',str(meta['test'])]],[245,120])
    p(f'Median annual salary: USD {d[TARGET].median():,.0f}; minimum {d[TARGET].min():,.0f}; maximum {d[TARGET].max():,.0f}. The dataset is dominated by full-time and senior-level profiles, limiting conclusions for underrepresented groups.')
    graph('salary_distribution'); graph('correlation')
    page(); h('Experience and job roles'); graph('experience_distribution'); graph('experience_scatter')
    p('Experience levels are ordered categories; the graph shows groups rather than claiming exact years. Salary differences are associations, not causal effects.')
    page(); h('Location and role analysis'); graph('job_title_salary'); graph('location_salary')
    page(); h('5. ANN architecture and training'); p('Training-only one-hot encoding and standard scaling are fitted using scikit-learn. Numeric missing values use median imputation; categorical values use most-frequent imputation. A separate training-only target scaler standardizes annual USD and is inverted at prediction. Dense ReLU hidden layers and a single linear output are optimized with MSE. Early stopping monitors validation loss; three architectures and learning-rate, batch-size and optimizer settings are compared using validation MAE. The held-out test is used only for evaluation.')
    p('Selected configuration: '+escape(str(meta['best_config']))+'. Keras backend used for this updated experiment: '+escape(meta['backend'])+'. TensorFlow is the configured local default; TensorFlow execution of the new model is not verified here.')
    graph('training_loss')
    h('6. Evaluation'); table([['Metric','ANN test','Mean baseline']]+[[k,f'{v:,.4f}',f"{meta['mean_baseline'][k]:,.4f}"] for k,v in meta['metrics'].items()],[120,170,170]); p('MAE/RMSE are in USD, MSE in squared USD, R2 is unitless. The held-out results beat the mean baseline but prediction error remains substantial. Do not compare scores from different splits as a controlled improvement.')
    page(); h('7. Results and application'); p('The saved Keras model, scaler and encoder passed local prediction tests with the PyTorch backend. The five Streamlit sections provide salary prediction, analytics, dataset inspection/upload, model metrics and project information. INR uses a manually selected conversion rate rather than a separate Indian market model. Full live Streamlit testing of this revision remains pending because Streamlit could not be installed in the build environment.')
    h('8. Challenges faced'); p('The BLS site rejected automated requests. API and file download data are available, but a permitted HTML scraping demonstration is still required if the trainer insists on HTML extraction. Education and exact skill data are not available from the individual salary source. Salary distributions vary by location, time and role; the model does not guarantee salary offers.')
    h('9. Conclusion and submission tasks'); p('The updated experiment replaces the old synthetic report and graphs with results from the actual Kaggle file. Test the updated dashboard locally, capture genuine screenshots, demonstrate the workflow, confirm the web-scraping and ANN/CNN rubric requirements with the trainer, and upload your own reviewed work to GitHub and LinkedIn. No screenshots of the updated application were fabricated.')
    h('References'); p('Kaggle: https://www.kaggle.com/datasets/arnabchaki/data-science-salaries-2023. BLS: https://www.bls.gov/oes/2023/may/oes_nat.htm. Remote OK public feed: https://remoteok.com/api. Confirm source permissions and attribution before public redistribution.')
    p('Academic integrity: this is an assisted educational revision. Review, understand and adapt it yourself; do not submit copied work as original.')
    def footer(canvas,doc):
        canvas.setFont('Helvetica',9); canvas.setFillColor(colors.HexColor('#526476')); canvas.drawString(45,28,'CareerLens | Historical salary experiment'); canvas.drawRightString(550,28,str(doc.page))
    SimpleDocTemplate(str(ROOT/'reports/Project_Report.pdf'),pagesize=A4,rightMargin=45,leftMargin=45,topMargin=42,bottomMargin=48).build(flow,onFirstPage=footer,onLaterPages=footer)

if __name__=='__main__': generate()
