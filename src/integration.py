"""Create an analytical enrichment table, separate from ANN training data."""
import pandas as pd
from src.common import ROOT, DATA, RAW

# Conservative exact title crosswalk; aggregate wages are not employee labels.
CROSSWALK = {'Data Scientist': '15-2051', 'Statistician': '15-2041',
             'Database Architect': '15-1243', 'Software Developer': '15-1252',
             'Operations Research Analyst': '15-2031'}

def run():
    d = pd.read_csv(DATA)
    b = pd.read_csv(ROOT/'data/bls_salary_benchmarks.csv')
    d['occupation_code'] = d.job_title.map(CROSSWALK)
    d = d.merge(b[['year','country','occupation_code','occupation_title','annual_mean_wage_usd','annual_median_wage_usd']],
                left_on=['work_year','location','occupation_code'], right_on=['year','country','occupation_code'],
                how='left', validate='many_to_one').drop(columns=['year','country'])
    jobs = pd.read_csv(RAW/'remoteok_jobs.csv')
    def role_key(title):
        title = str(title).strip().casefold()
        # Explicit broad role families; not a claim that jobs or employers are identical.
        for key in ('data engineer','data scientist','data analyst','machine learning engineer'):
            if key in title:
                return key
        return title
    jobs['role_key'] = jobs.job_title.map(role_key)
    # Contemporary role-family matches are contextual, not historical wages.
    summary = jobs.groupby('role_key').agg(remote_listing_count=('job_title','size'),
        remote_listing_tags=('skills',lambda s: ', '.join(sorted({t.strip() for v in s.dropna() for t in str(v).split(',') if t.strip()})))).reset_index()
    d['role_key'] = d.job_title.map(role_key)
    d = d.merge(summary,on='role_key',how='left',validate='many_to_one').drop(columns='role_key')
    d['remote_listing_count'] = d.remote_listing_count.fillna(0).astype(int)
    d['benchmark_source'] = d.annual_mean_wage_usd.notna().map({True:'BLS May 2023',False:'No matched benchmark'})
    d.to_csv(ROOT/'data/processed/enriched_salary_analytics.csv',index=False)
    print(f'Enriched rows: {len(d)}; BLS wage matches: {d.annual_mean_wage_usd.notna().sum()}; remote role-family matches: {(d.remote_listing_count>0).sum()}')
    return d

if __name__=='__main__': run()
