"""Streamlit application. Run from the project root: streamlit run app.py."""

from pathlib import Path
import json

import streamlit as st
import pandas as pd
import plotly.express as px
from src.common import DATA, MODELS, TARGET, ROOT
from src.predict import load, predict

st.set_page_config(page_title='CareerLens | Salary Analytics', page_icon='📊', layout='wide')


@st.cache_resource
def artifacts():
    return load()


@st.cache_data
def dataset():
    return pd.read_csv(DATA)


def format_inr(value):
    """Format rupees using the Indian numbering system."""
    number = str(round(abs(float(value))))
    tail, head = number[-3:], number[:-3]
    groups = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    formatted = ','.join(groups + [tail])
    return ('-₹' if value < 0 else '₹') + formatted


try:
    a = artifacts()
    d = dataset()
    meta = a[3]
except Exception as e:
    st.error(f'Unable to load model or dataset: {e}')
    st.stop()

st.sidebar.title('CareerLens')
st.sidebar.caption('SALARY INTELLIGENCE / ANN')
COUNTRIES = json.loads((ROOT/'assets/countries.json').read_text(encoding='utf-8'))
LEVELS = {'EN': 'Entry level', 'MI': 'Mid level', 'SE': 'Senior level', 'EX': 'Executive level'}
def display_option(feature, value):
    if feature == 'experience_level':
        return LEVELS.get(value, value)
    if feature == 'location':
        return COUNTRIES.get(value, value)
    return value

page = st.sidebar.radio('Navigation', [
    'Salary Prediction', 'Career Analytics Dashboard', 'Dataset Explorer',
    'Model Performance', 'Web Scraping', 'About Project'
])

usd_to_inr = st.sidebar.number_input(
    'USD to INR exchange rate', min_value=0.01, value=93.00,
    step=0.10, format='%.2f'
)
st.sidebar.caption('Manual exchange rate. Not a live market rate.')
st.sidebar.caption('The model predicts USD. INR values are converted estimates.')

INR_TARGET = 'annual_salary_inr'
d = d.copy()
d[INR_TARGET] = d[TARGET] * usd_to_inr

st.caption('CAREERLENS  /  HISTORICAL SALARY ANALYTICS')
st.title(page)
if meta['source'] == 'synthetic_demo':
    st.warning('DEMO ONLY — the active model and analytics use synthetic data, not real market salary observations.')
else:
    st.info('Historical salary dataset; not a guaranteed offer or current market quote.')

if page == 'Salary Prediction':
    st.write('Enter a professional profile to estimate annual and monthly salary in Indian Rupees.')
    with st.form('profile'):
        cols = st.columns(2)
        values = {}
        for i, f in enumerate(meta['features']):
            with cols[i % 2]:
                label = f.replace('_', ' ').title()
                if f == 'skill_count':
                    continue
                if f in meta['options']:
                    values[f] = st.selectbox(label, meta['options'][f], format_func=lambda v, f=f: display_option(f,v))
                elif f == 'remote_ratio':
                    values[f] = st.selectbox('Remote work (%)', sorted(d.remote_ratio.dropna().unique().tolist()))
                else:
                    lo, hi = meta['ranges'][f]
                    values[f] = (
                        st.slider(label, int(lo), int(hi), int((lo + hi) / 2))
                        if hi > lo else st.number_input(label, value=float(lo), disabled=True)
                    )
        submitted = st.form_submit_button('Predict salary', type='primary')

    if submitted:
        if 'skill_count' in meta['features']:
            values['skill_count'] = len(values['skills'].split(',')) if values['skills'] != 'Unknown' else 0
        amount = predict(values, a)
        st.session_state['prediction'] = (values, amount)

    if 'prediction' in st.session_state:
        values, amount = st.session_state['prediction']
        annual_inr = float(amount) * usd_to_inr
        monthly_inr = annual_inr / 12
        c1, c2 = st.columns(2)
        c1.metric('Estimated annual salary (INR)', format_inr(annual_inr))
        c2.metric('Estimated monthly salary (INR)', format_inr(monthly_inr))
        st.caption(f'Original model estimate: ${float(amount):,.0f} USD per year. Conversion rate: ₹{usd_to_inr:.2f} per USD.')
        st.caption('Illustrative currency conversion, not an Indian market salary prediction or guaranteed offer.')
        prediction_csv = pd.DataFrame([{
            **values,
            'estimated_salary_usd': amount,
            'estimated_annual_salary_inr': round(annual_inr, 2),
            'estimated_monthly_salary_inr': round(monthly_inr, 2),
            'usd_to_inr_rate': usd_to_inr,
            'data_source': meta['source'],
        }]).to_csv(index=False)
        st.download_button('Download prediction CSV', prediction_csv, 'salary_prediction.csv', 'text/csv')
        if 'skills' in values and 'skills' in d:
            st.caption('Explore skill-associated salary patterns on the analytics page. Correlation does not establish a causal salary increase.')

elif page == 'Career Analytics Dashboard':
    locations = sorted(d.location.unique())
    loc = st.multiselect('Company location', locations, default=locations)
    f = d[d.location.isin(loc)]
    if f.empty:
        st.info('Select at least one location.')
        st.stop()
    c = st.columns(3)
    c[0].metric('Records', len(f))
    c[1].metric('Median annual salary (INR)', format_inr(f[INR_TARGET].median()))
    c[2].metric('Job roles', f.job_title.nunique())
    labels = {INR_TARGET: 'Annual salary (INR)'}
    if 'experience_level' in f:
        f = f.assign(experience_level=f.experience_level.map(LEVELS).fillna(f.experience_level))
        st.plotly_chart(px.histogram(f,x='experience_level',title='Experience level distribution',category_orders={'experience_level':list(LEVELS.values())}),use_container_width=True)
        st.plotly_chart(px.box(f,x='experience_level',y=INR_TARGET,labels=labels,title='Experience level vs salary'),use_container_width=True)
    st.plotly_chart(px.histogram(f, x=INR_TARGET, labels=labels, title='Salary distribution (INR)'), use_container_width=True)
    for k in ['job_title', 'location', 'experience_years', 'experience_level', 'skills', 'company_size', 'employment_type', 'remote_ratio', 'work_year']:
        if k in f:
            q = f.groupby(k)[INR_TARGET].agg(['median', 'count']).reset_index().sort_values('median', ascending=False).head(20)
            st.plotly_chart(px.bar(q, x=k, y='median', hover_data=['count'], labels={'median': 'Median annual salary (INR)'}, title=f'Median annual salary (INR) by {k}'), use_container_width=True)
    if 'experience_years' in f:
        st.plotly_chart(px.scatter(f, x='experience_years', y=INR_TARGET, color='job_title', labels=labels, title='Experience vs salary (INR)'), use_container_width=True)
    # Exclude the derived INR column to avoid duplicating the USD target in correlations.
    numeric = f.drop(columns=[INR_TARGET]).select_dtypes('number')
    numeric = numeric.loc[:, numeric.nunique() > 1]
    if numeric.shape[1] >= 2:
        st.plotly_chart(px.imshow(numeric.corr(), text_auto='.2f', zmin=-1, zmax=1, color_continuous_scale='RdBu_r', title='Numeric correlation'), use_container_width=True)
    else:
        st.info('Not enough varying numeric columns in this selection for a meaningful correlation.')
    roles = st.multiselect('Compare roles', sorted(f.job_title.unique()), default=f.job_title.value_counts().head(3).index.tolist())
    comparison = f[f.job_title.isin(roles)].groupby('job_title')[INR_TARGET].agg(['count', 'median', 'mean'])
    st.dataframe(comparison.rename(columns={'median': 'median_inr', 'mean': 'mean_inr'}))

    st.subheader('US occupational salary benchmarks')
    enriched_path = ROOT/'data/processed/enriched_salary_analytics.csv'
    if enriched_path.exists():
        e = pd.read_csv(enriched_path)
        e = e[e.location.isin(loc)]
        matched = e[e.annual_mean_wage_usd.notna()].copy()
        if not matched.empty:
            q = matched.groupby('job_title').agg(employee_median=(TARGET,'median'), bls_mean=('annual_mean_wage_usd','first'), records=(TARGET,'size')).reset_index()
            for col in ['employee_median','bls_mean']:
                q[col] = q[col]*usd_to_inr
            st.plotly_chart(px.bar(q,x='job_title',y=['employee_median','bls_mean'],barmode='group',title='Matched historical salary vs BLS benchmark (INR)',labels={'value':'Annual INR','variable':'Measure'}),use_container_width=True)
        else:
            st.info('No same-year, same-country BLS matches in this selection.')
        st.caption('BLS occupation-level wage estimates are contextual comparisons, not individual training labels. Employee median and occupational mean measure different things.')
        st.download_button('Download enriched analytical dataset', e.to_csv(index=False), 'enriched_salary_analytics.csv','text/csv')
    st.subheader('Remote job listing skill signals')
    jobs = pd.read_csv(ROOT/'data/raw/remoteok_jobs.csv')
    relevant = jobs[jobs.job_title.str.contains(r'data engineer|data scientist|data analyst|machine learning',case=False,na=False)]
    st.dataframe(relevant[['job_title','skills','source_url']],use_container_width=True)
    st.caption('Tags are from current Remote OK listings, not employee skills. Skills vs salary cannot be measured using this Kaggle dataset. Unverified posted salaries are excluded.')
    html_path = ROOT/'data/processed/html_enriched_salary_analytics.csv'
    if html_path.exists():
        st.subheader('HTML job listing context')
        html_context = pd.read_csv(html_path)
        html_context = html_context[html_context.location.isin(loc)]
        matched_html = html_context[html_context.html_listing_count.gt(0)]
        if matched_html.empty:
            st.info('No related HTML listings in the selected historical salary records.')
        else:
            st.dataframe(matched_html[['job_title','html_listing_count','html_listing_skills']].drop_duplicates(), use_container_width=True)
        st.caption('Counts describe saved listing observations matched by broad role, not unique employees or salary training labels.')


elif page == 'Dataset Explorer':
    st.subheader('Upload Salary Dataset')
    st.caption('Upload a raw CSV for inspection and later training. The active model and analytics dataset will not change.')
    uploaded_file = st.file_uploader('Upload a CSV dataset', type=['csv'])
    if uploaded_file is not None:
        try:
            uploaded_data = pd.read_csv(uploaded_file)
        except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
            st.error(f'Unable to read CSV: {exc}')
        else:
            if uploaded_data.empty:
                st.warning('The CSV contains no data rows.')
            else:
                st.success('CSV loaded for inspection.')
                u1, u2, u3, u4 = st.columns(4)
                u1.metric('Records', len(uploaded_data))
                u2.metric('Columns', len(uploaded_data.columns))
                u3.metric('Missing values', int(uploaded_data.isna().sum().sum()))
                u4.metric('Duplicate rows', int(uploaded_data.duplicated().sum()))
                st.subheader('Uploaded Dataset Preview')
                st.dataframe(uploaded_data.head(100), use_container_width=True)
                st.subheader('Column Summary')
                st.dataframe(pd.DataFrame({
                    'Data type': uploaded_data.dtypes.astype(str),
                    'Missing values': uploaded_data.isna().sum(),
                }), use_container_width=True)
                required = {'job_title', 'salary_in_usd', 'experience_level', 'employment_type', 'company_size', 'company_location', 'work_year', 'remote_ratio'}
                missing = sorted(required - set(uploaded_data.columns))
                if missing:
                    st.warning('Expected Kaggle columns missing: ' + ', '.join(missing) + '. Review the schema before training.')
                else:
                    st.info('Expected Kaggle columns are present. Currency, provenance and values still need validation.')
                raw_dir = Path(__file__).resolve().parent / 'data' / 'raw'
                raw_path = raw_dir / 'kaggle_salary.csv'
                if raw_path.exists():
                    st.caption('A raw dataset already exists at data/raw/kaggle_salary.csv.')
                    overwrite = st.checkbox('Replace the existing raw dataset')
                else:
                    overwrite = True
                if st.button('Save Raw Dataset', disabled=not overwrite):
                    try:
                        raw_dir.mkdir(parents=True, exist_ok=True)
                        raw_path.write_bytes(uploaded_file.getvalue())
                    except OSError as exc:
                        st.error(f'Unable to save dataset: {exc}')
                    else:
                        st.success('Saved to data/raw/kaggle_salary.csv. Training is a separate step.')
    st.divider()
    st.subheader('Current Model Dataset')
    st.write(f'{len(d):,} cleaned records · {len(d.columns)} columns (including derived INR salary)')
    st.caption(f'Original salary column is in USD. {INR_TARGET} is calculated using the selected exchange rate.')
    query = st.text_input('Search job title')
    f = d[d.job_title.str.contains(query, case=False, regex=False, na=False)]
    st.dataframe(f, use_container_width=True)
    export = f.assign(usd_to_inr_rate=usd_to_inr)
    st.download_button('Download filtered dataset', export.to_csv(index=False), 'dataset.csv', 'text/csv')
    st.subheader('Missing values')
    st.dataframe(d.isna().sum().rename('missing'))

elif page == 'Web Scraping':
    from src.job_html_scraping import parse_html, save_collection
    st.subheader('HTML job listing extraction')
    st.write('Upload a genuine HTML page saved from a job website that permits collection and reuse. No fabricated listings are supplied.')
    st.caption('For live HTML collection on an authorized website, use the CLI documented in README. This page extracts saved HTML without contacting the website.')
    source = st.text_input('Original public job page URL', placeholder='https://example.org/jobs/...')
    allowed = st.checkbox('I have checked the source terms and have permission to collect and reuse this page.')
    html = st.file_uploader('Upload saved job page (.html)', type=['html','htm'])
    selectors = {}
    with st.expander('Optional CSS selectors for listing pages without JobPosting structured data'):
        for key in ['card','title','company','location','skills','employment','salary','link']:
            selectors[key] = st.text_input(f'{key.title()} selector', key=f'html_selector_{key}')
    if st.button('Extract HTML and integrate', type='primary', disabled=not (allowed and html and source)):
        try:
            raw = html.getvalue()
            jobs = parse_html(raw, source, selectors=selectors)
            all_jobs, enriched = save_collection(raw, jobs)
            st.success(f'Extracted {len(jobs)} listings. Saved raw HTML, CSV and contextual analytics; matched {(enriched.html_listing_count>0).sum()} historical salary rows.')
        except Exception as exc:
            st.error(f'Extraction failed: {exc}')
    path = ROOT/'data/raw/html_job_listings.csv'
    if path.exists():
        j = pd.read_csv(path)
        st.metric('Saved HTML listing observations', len(j))
        st.dataframe(j, use_container_width=True)
        st.download_button('Download scraped job dataset', j.to_csv(index=False), 'html_job_listings.csv', 'text/csv')
        e = pd.read_csv(ROOT/'data/processed/html_enriched_salary_analytics.csv')
        st.metric('Historical salary rows with related HTML listings', int(e.html_listing_count.gt(0).sum()))
        st.download_button('Download integrated analytics', e.to_csv(index=False), 'html_enriched_salary_analytics.csv', 'text/csv')
    else:
        st.info('No genuine HTML extraction has been saved yet. The existing API snapshot is separate.')
    st.caption('Job-title family matching is contextual, not an employee-level join. Posted salary text is unverified and never used as a training target. The ANN is unchanged.')

elif page == 'Model Performance':
    # Keep original training metrics in USD for reproducibility.
    cols = st.columns(4)
    for col, (k, v) in zip(cols, meta['metrics'].items()):
        col.metric(k, f'{v:,.3f}' if k == 'R2' else f'{v:,.2f}')
    st.caption('Original model metrics: MAE/RMSE in USD; MSE in squared USD; R2 is unitless. Test set held out from tuning.')
    st.write('Mean predictor baseline (original model units)', meta['mean_baseline'])
    st.write('Selected architecture', meta['best_config'])
    st.dataframe(pd.read_csv(MODELS / 'tuning.csv'))
    h = pd.read_csv(MODELS / 'history.csv')
    st.line_chart(h[['loss', 'val_loss']])
    p = pd.read_csv(MODELS / 'test_predictions.csv')
    p['actual_inr'] = p['actual'] * usd_to_inr
    p['predicted_inr'] = p['predicted'] * usd_to_inr
    st.plotly_chart(px.scatter(p, x='actual_inr', y='predicted_inr', labels={'actual_inr': 'Actual salary (INR)', 'predicted_inr': 'Predicted salary (INR)'}, title='Held-out test: actual vs predicted (INR)'), use_container_width=True)

else:
    st.markdown('**Objective:** estimate annual salary using a dense artificial neural network and explore salary patterns.\n\n'
                '**Workflow:** collect → clean → encode and scale → train → validate → evaluate → deploy.\n\n'
                '**Currency:** the model predicts USD. INR values are calculated using a manually selected exchange rate. No model retraining is performed.\n\n'
                '**Limitations:** synthetic demo is not market evidence. Kaggle example lacks education, skills and exact years; no invented values are used. Remote OK listings require source attribution and verified currency and salary period before integration. Salary predictions are educational, not hiring or compensation decisions.')
    st.write('Model metadata', meta)
    st.caption('Web data was obtained via Remote OK API and BLS file download. HTML extraction from an authorized saved page remains to be demonstrated. See README for limitations.')
