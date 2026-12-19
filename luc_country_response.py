"""Explicit country/transition/pool response tables; no implicit global filling.

Rows contain M49_Country_Code, transition, pool, response_json. response_json
uses ResponseSpec fields plus provenance. Age increments/AGC observations must
be converted to the declared normalized carbon-pool response before this input.
"""
import csv
import hashlib
import json
from pathlib import Path

from pasture_luc_accounts import normalize_m49


def load_country_response_table(path):
    path = Path(path).resolve()
    content = path.read_bytes()
    rows = list(csv.DictReader(content.decode('utf-8-sig').splitlines()))
    if not rows:
        raise ValueError('Country LUC response table is empty')
    result = {}
    for row in rows:
        if not {'M49_Country_Code', 'transition', 'pool', 'response_json'} <= set(row):
            raise ValueError('Country LUC response table has an incomplete schema')
        country = normalize_m49(row['M49_Country_Code'])
        transition, pool = row['transition'].strip(), row['pool'].strip()
        if pool not in {'veg', 'soil'} or not transition:
            raise ValueError('Country LUC response requires a transition and veg/soil pool')
        pools = result.setdefault(country, {}).setdefault(transition, {})
        if pool in pools:
            raise ValueError(f'Duplicate country LUC response: {country}/{transition}/{pool}')
        raw = json.loads(row['response_json'])
        if not isinstance(raw, dict):
            raise ValueError('response_json must be an object')
        pools[pool] = raw
    return result, {'path': str(path), 'sha256': hashlib.sha256(content).hexdigest()}


def verify_country_response_table(config):
    declaration = config.get('country_response_table_identity')
    if declaration is None:
        return
    from provenance_paths import resolve_project_source
    rows, current = load_country_response_table(resolve_project_source(declaration['path']))
    if current['sha256'] != declaration['sha256'] or rows != config.get('country_overrides'):
        raise ValueError('Country LUC response table changed after loading')
