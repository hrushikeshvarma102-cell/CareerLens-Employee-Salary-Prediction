"""Extract an authorized, saved public HTML wage table; no access-control bypass.

Save a publicly accessible BLS table as HTML after checking site terms, then run
python -m src.html_scraping --html data/raw/bls_salary.html
The saved HTML must be genuine source material, not a generated reconstruction.
"""
import argparse
from pathlib import Path
import pandas as pd
from src.common import RAW

def extract(path):
    tables = pd.read_html(str(path), match='Annual mean wage')
    if not tables:
        raise ValueError('No matching wage table')
    table = tables[0]
    table.to_csv(RAW/'bls_html_extracted.csv',index=False)
    print(f'Extracted {len(table)} table rows from {path}')
    return table

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--html', required=True, type=Path)
    extract(p.parse_args().html)
