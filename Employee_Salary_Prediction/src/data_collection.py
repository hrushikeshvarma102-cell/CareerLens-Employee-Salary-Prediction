"""Generate explicitly synthetic data or import a real Kaggle ds_salaries.csv."""
import argparse
import numpy as np
import pandas as pd
from src.common import *
def demo(n=1600):
    rng=np.random.default_rng(42); roles={'Data Analyst':55000,'Data Scientist':79000,'ML Engineer':90000,'Data Engineer':81000,'Python Developer':65000,'BI Analyst':62000}; skillsets=['Python, SQL','Python, ML','Python, TensorFlow','SQL, Spark','Python, Git','SQL, Power BI']; rows=[]
    for i in range(n):
        role=rng.choice(list(roles)); exp=int(rng.integers(0,16)); edu=rng.choice(['Bachelor','Master','PhD','Diploma']); size=rng.choice(['Small','Medium','Large']); loc=rng.choice(['US','IN','GB','CA','DE']); typ=rng.choice(['Full-time','Contract','Part-time'],p=[.8,.15,.05]); skills=rng.choice(skillsets)+(', Cloud' if rng.random()<.35 else ''); salary=(roles[role]+exp*4200+{'Bachelor':0,'Master':6500,'PhD':13000,'Diploma':-5000}[edu]+{'Small':-4000,'Medium':0,'Large':9000}[size]+(3500 if 'Cloud' in skills else 0))*{'US':1,'IN':.35,'GB':.78,'CA':.83,'DE':.8}[loc]*{'Full-time':1,'Contract':1.06,'Part-time':.55}[typ]+rng.normal(0,8000)
        rows.append([exp,len(skills.split(',')),role,edu,size,loc,typ,skills,round(max(6000,salary),2),'synthetic_demo'])
    d=pd.DataFrame(rows,columns=FEATURES+[TARGET,'source']); d.loc[5:10,'education']=None; d=pd.concat([d,d.iloc[:12]],ignore_index=True); d.to_csv(RAW/'synthetic_demo.csv',index=False); return d

def import_kaggle(path):
    d=pd.read_csv(path); out=pd.DataFrame({'job_title':d.job_title,'company_size':d.company_size.map({'S':'Small','M':'Medium','L':'Large'}),'location':d.company_location,'employment_type':d.employment_type.map({'FT':'Full-time','PT':'Part-time','CT':'Contract','FL':'Freelance'}),'experience_level':d.experience_level,'work_year': d.work_year, 'remote_ratio': d.remote_ratio, 'salary_usd':d.salary_in_usd,'source':'kaggle_ds_salaries'}); out.to_csv(RAW/'kaggle_normalized.csv',index=False); return out

def clean(d):
    d=d.drop_duplicates().copy(); d[TARGET]=pd.to_numeric(d[TARGET],errors='coerce'); d=d[d[TARGET].gt(0)&np.isfinite(d[TARGET])].copy()
    for c in d.columns.intersection(NUM): d[c]=pd.to_numeric(d[c],errors='coerce').where(lambda v:v.ge(0)&np.isfinite(v))
    for c in d.columns.intersection(CAT+['experience_level']): d[c]=d[c].fillna('Unknown').astype(str).str.strip().replace('','Unknown')
    return d.reset_index(drop=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--kaggle'); args=p.parse_args(); d=import_kaggle(args.kaggle) if args.kaggle else demo(); c=clean(d); c.to_csv(DATA,index=False); print(f'Raw {len(d)}; cleaned {len(c)}; source {c.source.iloc[0]}')
