"""Collect job metadata via Remote OK public API, with attribution."""
import json
from datetime import datetime, timezone
import requests
import pandas as pd
from src.common import RAW
URL='https://remoteok.com/api'
def collect():
    r=requests.get(URL,headers={'User-Agent':'SalaryAnalyticsStudentProject/1.0'},timeout=30); r.raise_for_status(); payload=r.json()
    if not isinstance(payload,list): raise ValueError('Unexpected API response')
    (RAW/'remoteok_response.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    rows=[]
    for x in payload:
        if not isinstance(x,dict) or not x.get('position'): continue
        rows.append(dict(job_title=x['position'],company=x.get('company'),location=x.get('location'),skills=', '.join(x.get('tags') or []),salary_min=x.get('salary_min') or None,salary_max=x.get('salary_max') or None,currency='Unverified',posted_date=x.get('date'),source='Remote OK',source_url=x.get('url'),collected_at=datetime.now(timezone.utc).isoformat()))
    df=pd.DataFrame(rows); df.to_csv(RAW/'remoteok_jobs.csv',index=False); print(f'Collected {len(df)} listings. Verify terms, currency and pay period before combining datasets.'); return df
if __name__=='__main__':
    try: collect()
    except (requests.RequestException,ValueError) as e: raise SystemExit(f'Collection failed; no data invented: {e}')
