"""Annual geological CO2 stock accounting with explicit, source-pinned flows.

This is a separate temporal audit. It never adds a snapshot retention credit to
an annual net stock change, never infers intervening years, and does not alter
AFOLU emissions or the existing independent-snapshot BECCS accounting mode.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd
from bioenergy_carbon_accounting import _finite, _source

VERSION = 'geological_storage_stock_v1'
SITE_KEYS = ['scenario', 'storage_site_id']
YEAR_KEYS = [*SITE_KEYS, 'year']
ORIGINS = ('biogenic', 'fossil')
BOUNDARY = 'independent_dynamic_geological_stock_audit_not_AFOLU_or_snapshot_credit'


@dataclass
class GeologicalStorageAccounts:
    site_year: pd.DataFrame = field(default_factory=pd.DataFrame)
    annual_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    snapshot_reconciliation: pd.DataFrame = field(default_factory=pd.DataFrame)
    source_identity: dict[str, str] = field(default_factory=dict)
    snapshot_injection_signature: str | None = None
    status: str = 'not_configured'
    accounting_boundary: str = BOUNDARY


def _integer(value, name):
    number = _finite(value, name, 1.)
    if int(number) != number:
        raise ValueError('Geological storage ' + name + ' must be integral')
    return int(number)


def _site_key(row):
    values = tuple(row.get(name) for name in SITE_KEYS)
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError('Geological storage needs explicit scenario/site identity')
    return tuple(value.strip() for value in values)


def _within(actual, expected, name):
    tolerance = 1e-6 + 1e-9 * max(abs(actual), abs(expected), 1.)
    if abs(actual - expected) > tolerance:
        raise ValueError('Geological storage snapshot injection differs from annual contract: ' + name)


def build_geological_storage_accounts(contract_path=None):
    """Account every declared year, including explicit zero injection/leakage.

    Capacity is checked after injection and before the year's leakage, an
    explicitly declared conservative within-year ordering. Leakage cannot free
    space for injection in the same year. Site capacity is shared by all CO2
    origins. A fossil stock increment is reported but never labeled CDR.
    """
    if not contract_path:
        return GeologicalStorageAccounts()
    path = Path(contract_path).resolve()
    data = json.loads(path.read_bytes())
    required = dict(version=VERSION, accounting_period='complete_annual_stock_flow',
        flow_unit='tCO2/year', stock_unit='tCO2', within_year_order='injection_then_leakage',
        leakage_boundary='atmosphere_or_seabed',
        injection_scope='all_modeled_bioenergy_plus_explicit_fossil')
    if any(data.get(name) != value for name, value in required.items()):
        raise ValueError('Unsupported geological storage units or accounting boundary')
    start = _integer(data.get('start_year'), 'start_year')
    end = _integer(data.get('end_year'), 'end_year')
    if end < start:
        raise ValueError('Geological storage end year precedes start year')
    identity = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()}
    sites = {}
    for row in data.get('sites', []):
        _source(row, path.parent, identity)
        key = _site_key(row)
        if key in sites:
            raise ValueError('Duplicate geological storage site/scenario')
        if _integer(row.get('initial_stock_year'), 'initial_stock_year') != start - 1:
            raise ValueError('Initial geological stock must precede the first flow year')
        iso3 = row.get('storage_country_iso3')
        if not isinstance(iso3, str) or not re.fullmatch('[A-Z]{3}', iso3):
            raise ValueError('Geological storage host country ISO3 is required')
        for origin in ORIGINS:
            _finite(row.get('initial_' + origin + '_stock_tco2'), 'initial ' + origin + ' stock')
        sites[key] = row
    if not sites:
        raise ValueError('Geological storage contract needs explicit site inventory')
    flows = {}
    for row in data.get('annual_flows', []):
        _source(row, path.parent, identity)
        key = (*_site_key(row), _integer(row.get('year'), 'year'))
        if key[:2] not in sites or key[2] not in range(start, end + 1):
            raise ValueError('Geological storage annual flow outside declared sites/years')
        if key in flows:
            raise ValueError('Duplicate geological storage annual flow')
        # Retention is not another annual loss: using both would double deduct.
        if 'storage_retention_fraction' in row or 'retention_horizon_years' in row:
            raise ValueError('Annual geological leakage cannot be mixed with snapshot retention')
        for origin in ORIGINS:
            for flow in ('injection', 'leakage'):
                _finite(row.get(origin + '_' + flow + '_tco2'), origin + ' ' + flow)
        for name in ('annual_injection_capacity_tco2', 'total_storage_capacity_tco2'):
            _finite(row.get(name), name)
        flows[key] = row
    expected = {(*key, year) for key in sites for year in range(start, end + 1)}
    if set(flows) != expected:
        raise ValueError('Geological storage requires every annual flow; missing years are unknown, not zero')
    records = []
    for key, site in sorted(sites.items()):
        stock = {origin: float(site['initial_' + origin + '_stock_tco2']) for origin in ORIGINS}
        initial = stock.copy()
        cumulative_injection = {origin: 0. for origin in ORIGINS}
        cumulative_leakage = {origin: 0. for origin in ORIGINS}
        for year in range(start, end + 1):
            row = flows[(*key, year)]
            injected = {origin: float(row[origin + '_injection_tco2']) for origin in ORIGINS}
            leakage = {origin: float(row[origin + '_leakage_tco2']) for origin in ORIGINS}
            total_injected = sum(injected.values())
            capacity = float(row['total_storage_capacity_tco2'])
            peak = sum(stock.values()) + total_injected
            if total_injected > float(row['annual_injection_capacity_tco2']) + 1e-6:
                raise ValueError('Shared annual geological injection capacity exceeded: ' + str((*key, year)))
            if peak > capacity + 1e-6:
                raise ValueError('Cumulative geological storage capacity exceeded: ' + str((*key, year)))
            result = dict(zip(YEAR_KEYS, (*key, year)), storage_country_iso3=site['storage_country_iso3'],
                total_injection_tco2=total_injected, total_leakage_tco2=sum(leakage.values()),
                pre_leakage_stock_tco2=peak, total_storage_capacity_tco2=capacity,
                annual_injection_capacity_tco2=float(row['annual_injection_capacity_tco2']),
                source_id=row['source_id'], source_locator=row['source_locator'],
                source_sha256=row['source_sha256'], accounting_boundary=BOUNDARY)
            for origin in ORIGINS:
                available = stock[origin] + injected[origin]
                if leakage[origin] > available:
                    raise ValueError('Geological leakage exceeds the matching origin stock: ' + origin)
                ending = available - leakage[origin]
                cumulative_injection[origin] += injected[origin]
                cumulative_leakage[origin] += leakage[origin]
                fields = dict(stock_start_tco2=stock[origin], injection_tco2=injected[origin],
                    leakage_tco2=leakage[origin], stock_end_tco2=ending,
                    net_stock_change_tco2=injected[origin]-leakage[origin],
                    cumulative_injection_tco2=cumulative_injection[origin],
                    cumulative_leakage_tco2=cumulative_leakage[origin],
                    cumulative_closure_residual_tco2=ending-(initial[origin]+cumulative_injection[origin]-cumulative_leakage[origin]))
                result.update({origin + '_' + name: value for name, value in fields.items()})
                stock[origin] = ending
            result['total_stock_end_tco2'] = sum(stock.values())
            result['biogenic_net_removal_ktco2'] = result['biogenic_net_stock_change_tco2']/1000.
            result['fossil_geological_emissions_ktco2'] = leakage['fossil']/1000.
            records.append(result)
    ledger = pd.DataFrame(records)
    if not np.isfinite(ledger.select_dtypes(include=np.number).to_numpy()).all():
        raise ValueError('Nonfinite geological stock/flow accounting result')
    totals = ['total_injection_tco2', 'total_leakage_tco2', 'total_stock_end_tco2',
        'biogenic_net_removal_ktco2', 'fossil_geological_emissions_ktco2',
        *[origin + '_' + name for origin in ORIGINS for name in
          ('stock_start_tco2','injection_tco2','leakage_tco2','stock_end_tco2','net_stock_change_tco2')]]
    summary = ledger.groupby(['scenario','year'],as_index=False)[totals].sum()
    if not np.isfinite(summary.select_dtypes(include=np.number).to_numpy()).all():
        raise ValueError('Nonfinite geological stock/flow aggregate')
    summary['accounting_boundary'] = BOUNDARY
    return GeologicalStorageAccounts(ledger, summary, source_identity=identity, status='source_pinned_stock_flow_audit')


def reconcile_snapshot_injections(accounts, snapshot_ledger, *, scenario, target_years):
    """Verify all modeled bioenergy injections at the selected snapshot years.

    Only injected mass is compared. Snapshot-horizon retained mass must never
    be added to this stock-flow ledger's annual net removal. No current-year
    injection is required for legacy biogenic stocks to incur leakage liability.
    """
    if accounts.status != 'source_pinned_stock_flow_audit':
        raise ValueError('Dynamic geological storage contract is not configured')
    years = {_integer(year,'snapshot year') for year in target_years}
    if not years:
        raise ValueError('At least one explicit snapshot year is required')
    all_rows = accounts.site_year
    selected = all_rows.loc[all_rows.scenario.eq(scenario) & all_rows.year.isin(years)].copy()
    if set(selected.year) != years:
        raise ValueError('Dynamic geological contract does not cover scenario/snapshot years')
    observed = {}
    if not snapshot_ledger.empty:
        needed = {*YEAR_KEYS, 'injected_tco2'}
        if not needed <= set(snapshot_ledger):
            raise ValueError('Snapshot storage ledger lacks injection identity')
        for row in snapshot_ledger.to_dict('records'):
            key = (*_site_key(row), _integer(row.get('year'),'snapshot year'))
            if key[0] != scenario or key[2] not in years:
                raise ValueError('Unexpected scenario/year in snapshot storage ledger')
            observed[key] = observed.get(key,0.) + _finite(row.get('injected_tco2'),'snapshot injection')
    expected = {tuple(row[name] for name in YEAR_KEYS): float(row.biogenic_injection_tco2)
                for _,row in selected.iterrows()}
    if set(observed) - set(expected):
        raise ValueError('Snapshot injects into a site missing from the dynamic contract')
    audit = []
    for key, expected_value in expected.items():
        actual = observed.get(key,0.)
        _within(actual,expected_value,str(key))
        audit.append(dict(zip(YEAR_KEYS,key),snapshot_injected_tco2=actual,
            declared_annual_biogenic_injection_tco2=expected_value,
            difference_tco2=actual-expected_value,status='matched_injection_only'))
    accounts.snapshot_injection_signature = hashlib.sha256(
        json.dumps(sorted(observed.items()),allow_nan=False).encode()).hexdigest()
    accounts.snapshot_reconciliation = pd.DataFrame(audit)
    return accounts.snapshot_reconciliation


def geological_storage_signature(path):
    if not path:
        return None
    accounts = build_geological_storage_accounts(path)
    return hashlib.sha256(json.dumps(accounts.source_identity,sort_keys=True).encode()).hexdigest()


def write_geological_storage_accounts(accounts, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    accounts.site_year.to_csv(output/'bioenergy_geological_stock_by_site_year.csv',index=False)
    accounts.annual_summary.to_csv(output/'bioenergy_geological_stock_annual_summary.csv',index=False)
    accounts.snapshot_reconciliation.to_csv(output/'bioenergy_geological_snapshot_reconciliation.csv',index=False)
    (output/'bioenergy_geological_storage_identity.json').write_text(json.dumps(dict(version=VERSION,
        status=accounts.status,accounting_boundary=BOUNDARY,source_identity=accounts.source_identity,
        snapshot_injection_signature=accounts.snapshot_injection_signature),indent=2))


def cli(argv=None):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract',type=Path,required=True)
    parser.add_argument('--snapshot-ledger',type=Path,required=True)
    parser.add_argument('--scenario',required=True)
    parser.add_argument('--years',type=int,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    if args.output.exists():
        raise ValueError('Use a new output directory for a geological storage audit')
    accounts=build_geological_storage_accounts(args.contract)
    snapshot=pd.read_csv(args.snapshot_ledger)
    reconcile_snapshot_injections(accounts,snapshot,scenario=args.scenario,target_years=args.years)
    write_geological_storage_accounts(accounts,args.output)
    print(json.dumps(dict(status=accounts.status,accounting_boundary=BOUNDARY,
        site_year_rows=len(accounts.site_year),formal_global_accepted=False)))
    return 0


if __name__=='__main__':
    raise SystemExit(cli())
