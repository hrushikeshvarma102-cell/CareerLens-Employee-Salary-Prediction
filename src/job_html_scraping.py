"""Permission-first HTML job extraction. Never invent missing salary or skills."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser
import pandas as pd
import requests
from bs4 import BeautifulSoup
from src.common import RAW, DATA, ROOT

AGENT = 'CareerLensStudentProject/1.0'
MAX_BYTES = 10 * 1024 * 1024
COLS = ['job_title','company','location','skills','employment_type','salary_text','source_url','page_url','collected_at','collection_method','html_sha256']

def validate_url(url):
    u = urlsplit(url)
    if u.scheme not in ('http','https') or not u.hostname or u.username or u.password:
        raise ValueError('Enter a public HTTP(S) source URL.')
    return url

def walk(obj):
    if isinstance(obj, dict):
        types = obj.get('@type', [])
        if isinstance(types, str): types = [types]
        if 'JobPosting' in types: yield obj
        for v in obj.values(): yield from walk(v)
    elif isinstance(obj, list):
        for v in obj: yield from walk(v)

def text_value(v):
    if isinstance(v, list): return ', '.join(filter(None, (text_value(x) for x in v)))
    if isinstance(v, dict): return json.dumps(v, ensure_ascii=False)
    return str(v).strip() if v is not None else ''

def parse_html(raw, source_url, method='saved_html', selectors=None):
    validate_url(source_url)
    if not raw or len(raw)>MAX_BYTES: raise ValueError('HTML must be nonempty and at most 10 MB.')
    soup = BeautifulSoup(raw, 'html.parser')
    stamp = datetime.now(timezone.utc).isoformat()
    digest = hashlib.sha256(raw).hexdigest()
    rows = []
    def add(title, company='', location='', skills='', employment='', salary='', link=''):
        if not title or not str(title).strip(): return
        link = urljoin(source_url, link) if link else source_url
        if urlsplit(link).scheme not in ('http','https'): link = source_url
        rows.append(dict(zip(COLS,[str(title).strip(),text_value(company),text_value(location),text_value(skills),text_value(employment),text_value(salary),link,source_url,stamp,method,digest])))
    for script in soup.find_all('script', type='application/ld+json'):
        try: obj = json.loads(script.string or script.get_text())
        except (TypeError, ValueError): continue
        for j in walk(obj):
            org = j.get('hiringOrganization') or {}
            company = org.get('name','') if isinstance(org,dict) else org
            add(j.get('title'),company,j.get('jobLocation'),j.get('skills'),j.get('employmentType'),j.get('baseSalary'),j.get('url',''))
    if not rows and selectors and selectors.get('card') and selectors.get('title'):
        for card in soup.select(selectors['card']):
            def node(key): return card.select_one(selectors[key]) if selectors.get(key) else None
            def val(key):
                n = node(key)
                return n.get_text(' ',strip=True) if n else ''
            link = node('link')
            add(val('title'),val('company'),val('location'),val('skills'),val('employment'),val('salary'),link.get('href','') if link else '')
    if not rows: raise ValueError('No job postings found. Use a permitted job-detail HTML with JobPosting structured data, or configure CSS selectors for a listing page.')
    return pd.DataFrame(rows,columns=COLS).drop_duplicates(subset=COLS[:8]).reset_index(drop=True)

def role_key(title):
    title = ' '.join(str(title).casefold().split())
    for key in ('data engineer','data scientist','data analyst','machine learning engineer'):
        if key in title: return key
    return title

def enrich(salaries,jobs):
    base = salaries.copy()
    base['html_role_key'] = base.job_title.map(role_key)
    j = jobs.copy(); j['html_role_key'] = j.job_title.map(role_key)
    summary = j.groupby('html_role_key').agg(html_listing_count=('job_title','size'),html_listing_skills=('skills',lambda s:' | '.join(sorted(set(x for x in s.fillna('') if x)))),html_listing_sources=('source_url',lambda s:' | '.join(sorted(set(s))))).reset_index()
    base = base.merge(summary,on='html_role_key',how='left',validate='many_to_one').drop(columns='html_role_key')
    base['html_listing_count'] = base.html_listing_count.fillna(0).astype(int)
    return base

def save_collection(raw,jobs):
    RAW.mkdir(parents=True,exist_ok=True)
    folder = RAW/'job_html_snapshots'; folder.mkdir(exist_ok=True)
    digest = hashlib.sha256(raw).hexdigest()
    if jobs.empty or not jobs.html_sha256.eq(digest).all(): raise ValueError('HTML and extracted rows do not match.')
    file = folder/(digest+'.html'); file.write_bytes(raw)
    csv = RAW/'html_job_listings.csv'
    # Keep distinct snapshots, deduplicate repeated extraction of same posting in same snapshot.
    all_jobs = pd.concat([pd.read_csv(csv).fillna(''),jobs],ignore_index=True) if csv.exists() else jobs
    all_jobs = all_jobs.drop_duplicates(subset=['html_sha256','source_url','job_title','company','location','employment_type','salary_text'])
    base = ROOT/'data/processed/enriched_salary_analytics.csv'
    enriched = enrich(pd.read_csv(base if base.exists() else DATA),all_jobs)
    all_jobs.to_csv(csv,index=False)
    enriched.to_csv(ROOT/'data/processed/html_enriched_salary_analytics.csv',index=False)
    return all_jobs,enriched

def fetch(url):
    validate_url(url)
    u = urlsplit(url); robots_url = f'{u.scheme}://{u.netloc}/robots.txt'
    headers = {'User-Agent': AGENT}
    r = requests.get(robots_url,headers=headers,timeout=15,allow_redirects=False)
    if r.status_code != 200: raise ValueError('Cannot verify robots.txt; use an explicitly permitted saved page instead.')
    rp = RobotFileParser(); rp.parse(r.text.splitlines())
    if not rp.can_fetch(AGENT,url): raise ValueError('robots.txt disallows this request.')
    with requests.get(url,headers=headers,timeout=25,allow_redirects=False,stream=True) as response:
        if response.status_code != 200: raise ValueError(f'HTTP {response.status_code}; stopped without bypassing restrictions.')
        if 'html' not in response.headers.get('Content-Type','').lower(): raise ValueError('Source did not return HTML.')
        raw = bytearray()
        for chunk in response.iter_content(65536):
            raw.extend(chunk)
            if len(raw)>MAX_BYTES: raise ValueError('HTML exceeds 10 MB.')
    return bytes(raw)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',required=True); p.add_argument('--html',type=Path)
    p.add_argument('--permission-confirmed',action='store_true'); p.add_argument('--selectors',type=Path)
    a=p.parse_args()
    if not a.permission_confirmed: p.error('Confirm website terms and reuse permission first.')
    raw=a.html.read_bytes() if a.html else fetch(a.url)
    selectors=json.loads(a.selectors.read_text()) if a.selectors else None
    jobs=parse_html(raw,a.url,'saved_html' if a.html else 'live_html',selectors)
    all_jobs,e=save_collection(raw,jobs)
    print(f'Extracted {len(jobs)} jobs; saved {len(all_jobs)} listing observations; matched {(e.html_listing_count>0).sum()} historical rows by role family.')

if __name__=='__main__': main()
