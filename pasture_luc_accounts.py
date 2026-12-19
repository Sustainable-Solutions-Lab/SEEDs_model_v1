"""Conserved SEEDS endpoint land accounts (ha); no demand-based land creation.

The six gross flows refer to disjoint parcels in the reference-year stock.
They are retained unchanged through carbon accounting, including small flows.
"""
from pathlib import Path
import hashlib
import json
import math
import pandas as pd

VERSION = 'pasture_luc_20261020_v1'
CLASSES = ('C', 'G', 'F')
FLOWS = {
    'cropland_to_grassland': ('C', 'G'),
    'grassland_to_cropland': ('G', 'C'),
    'cropland_to_forest': ('C', 'F'),
    'grassland_to_forest': ('G', 'F'),
    'forest_to_cropland': ('F', 'C'),
    'forest_to_grassland': ('F', 'G'),
}
BUFFER_FLOWS = {
    'nonforest_to_cropland': ('O', 'C'),
    'nonforest_to_grassland': ('O', 'G'),
    'cropland_to_othernat': ('C', 'O'),
    'grassland_to_othernat': ('G', 'O'),
}
OUT_NAMES = {k: k for k in FLOWS}
OUT_NAMES.update(grassland_to_forest='pasture_to_forest', forest_to_grassland='forest_to_pasture')
BUFFER_OUT_NAMES = {k:k for k in BUFFER_FLOWS}
BUFFER_OUT_NAMES['grassland_to_othernat'] = 'pasture_to_othernat'
ALL_OUT_NAMES = OUT_NAMES | BUFFER_OUT_NAMES
OTHER_FOREST = 'nonforest_to_forest'
ALL_OUT_NAMES[OTHER_FOREST] = OTHER_FOREST
BASE_KEYS = dict(C='base_cropland_area', G='base_grassland_area', F='base_forest_area', O='base_other_land_area')
STATE_KEYS = dict(C='cropland_actual_by_region_year', G='grassland_actual_by_region_year', F='forest_actual_by_region_year', O='other_land_actual_by_region_year')
FORBIDDEN = ('cropland_to_othernat', 'grassland_to_othernat', 'pasture_to_othernat',
             'nonforest_to_cropland', 'nonforest_to_grassland')
ATOL_HA = 1e-4
RTOL = 1e-9


def gross_flows(buffer_enabled, other_afforestation=False):
    if not buffer_enabled:
        return FLOWS
    flows = FLOWS | BUFFER_FLOWS
    if other_afforestation:
        flows[OTHER_FOREST] = ('O', 'F')
    return flows


def number(value, label, *, nonnegative=True):
    if isinstance(value, bool):
        raise ValueError(f'{label}: boolean is not an area or parameter')
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'{label}: missing or nonnumeric value') from exc
    if not math.isfinite(result) or (nonnegative and result < 0):
        raise ValueError(f'{label}: invalid value {result}')
    return result


def tolerance(a, b, atol=ATOL_HA, rtol=RTOL):
    return atol + rtol * max(abs(a), abs(b))


def normalize_m49(value):
    s = str(value).strip().lstrip("'")
    try:
        f = float(s)
    except ValueError as exc:
        raise ValueError(f'Invalid M49: {value!r}') from exc
    if not math.isfinite(f) or f != int(f) or not 0 < f < 1000:
        raise ValueError(f'Invalid M49: {value!r}')
    return f"'{int(f):03d}"


def validate_options(options=None):
    out = dict(options or {})
    out.setdefault('version', VERSION)
    out.setdefault('afforestation_cap_basis', 'source_specific_area')
    out.setdefault('atol_ha', ATOL_HA)
    out.setdefault('rtol', RTOL)
    out.setdefault('other_natural_land_buffer_enabled', False)
    out.setdefault('other_natural_land_buffer_priority', 'fixed_market')
    # Direct S3 callers retain the historical joint contract; S4 declares its default.
    out.setdefault('land_cost_coupling', 'joint')
    if out['land_cost_coupling'] not in {'sequential', 'joint'}:
        raise ValueError('land_cost_coupling must be sequential or joint')
    if out['land_cost_coupling'] == 'sequential' and out['other_natural_land_buffer_priority'] != 'fixed_market':
        raise ValueError('Sequential land costs require fixed_market land-source ordering')
    if out['other_natural_land_buffer_priority'] not in {'fixed_market', 'before_market'}:
        raise ValueError('other_natural_land_buffer_priority must be fixed_market or before_market')
    if not isinstance(out['other_natural_land_buffer_enabled'], bool):
        raise ValueError('other_natural_land_buffer_enabled must be boolean')
    if out['other_natural_land_buffer_enabled']:
        if not out.get('national_land_area_ha'):
            raise ValueError('Other-land buffer requires national land area, not extra stock multipliers')
        out['national_land_area_ha'] = {k:number(v, f'{k}/national land area')
                                         for k,v in out['national_land_area_ha'].items()}
    if out['version'] != VERSION:
        raise ValueError('Land-account version mismatch; invalidate legacy cached results')
    if out['afforestation_cap_basis'] not in {'source_specific_area', 'disabled'}:
        raise ValueError('Afforestation requires source-specific areas, not a fraction of baseline forest')
    for k in ('atol_ha', 'rtol'):
        number(out[k], k)
    return out


def land_source_selection_stages(cache):
    """One land-source order shared by the LP, native and affine solvers."""
    groups = [('forest', ('forest_to_cropland', 'forest_to_grassland')),
              ('pasture_to_crop', ('grassland_to_cropland',))]
    if (cache.get('other_natural_land_buffer_enabled')
            and cache.get('land_accounting_options', {}).get(
                'other_natural_land_buffer_priority', 'fixed_market') == 'fixed_market'):
        groups.insert(0, ('other_land_buffer', (
            'nonforest_to_cropland', 'nonforest_to_grassland',
            'cropland_to_othernat', 'grassland_to_othernat', OTHER_FOREST)))
    stages = [(label, [v for name in names for v in (cache.get(name) or {}).values()])
              for label, names in groups]
    if cache.get('land_tiebreak_variables'):
        stages.insert(0, ('conversion_tiebreak', list(cache['land_tiebreak_variables'])))
    if cache.get('land_accounting_options', {}).get('land_cost_coupling') == 'sequential':
        cost = cache.get('objective_land_cost')
        if cost is not None and (cost.size() or cost.getConstant()):
            stages.insert(0, ('land_cost', [cost / float(cache.get('land_scale', 1.))]))
    return stages


def baseline_check(crop, grass, forest, crop_need=None, grass_need=None, *, output_dir=None,
                   atol=ATOL_HA, rtol=RTOL):
    """Validate the supplied reference; never move forest to repair feed estimates."""
    maps = dict(C=crop, G=grass, F=forest)
    countries = set(crop) | set(grass) | set(forest)
    rows = []
    for country in sorted(countries):
        for land in CLASSES:
            if country not in maps[land]:
                raise ValueError(f'Missing reference land {country}/{land}; missing is not zero')
            area = number(maps[land][country], f'{country}/{land} reference')
            need = number(((crop_need or {}) if land == 'C' else (grass_need or {})).get(country, 0),
                          f'{country}/{land} demand') if land != 'F' else 0.0
            rows.append(dict(country=country, land_class=land, reference_ha=area,
                             demand_ha=need, deficit_ha=max(0., need-area),
                             passed=need <= area+tolerance(area, need, atol, rtol)))
    frame = pd.DataFrame(rows)
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        frame.to_csv(Path(output_dir)/'land_baseline_checks.csv', index=False)
    if not frame.empty and not frame.passed.all():
        bad = frame.loc[~frame.passed, ['country','land_class','deficit_ha']]
        raise ValueError('Reference land/feed inconsistency; no artificial reserve or forest transfer: '
                         + bad.head(15).to_json(orient='records'))
    return frame


def source_cap(options, country, land, stock_ha):
    """A declared zero is valid; an absent eligibility entry is not."""
    if options['afforestation_cap_basis'] == 'disabled':
        return 0.0
    caps = options.get('afforestation_caps_ha', {})
    if (country, land) not in caps:
        raise ValueError(f'Missing source-specific afforestation area: {country}/{land}')
    cap = number(caps[country, land], f'afforestation {country}/{land}')
    if cap > stock_ha + tolerance(cap, stock_ha):
        raise ValueError(f'Afforestation eligibility exceeds reference {country}/{land} stock')
    return cap


def final_gross_ledger(result, *, output_dir=None, atol=ATOL_HA, rtol=RTOL):
    """Validate stocks, each direction, source budgets and demand after the FINAL solve."""
    if result.get('land_accounting_version') != VERSION:
        raise ValueError('Gross handoff requires a result from the conserved land-account version')
    buffer_enabled = result.get('other_natural_land_buffer_enabled', False)
    classes = CLASSES + (('O',) if buffer_enabled else ())
    other_afforestation = result.get('afforestation_other_natural_enabled', False)
    flows = gross_flows(buffer_enabled, other_afforestation)
    if OTHER_FOREST not in flows and any((result.get(OTHER_FOREST) or {}).values()):
        raise ValueError('Other-land afforestation outside its declared source boundary')
    if not buffer_enabled:
        for key in FORBIDDEN:
            for ident, value in (result.get(key) or {}).items():
                if number(value, f'{key}/{ident}', nonnegative=False) != 0:
                    raise ValueError(f'Out-of-boundary conversion {key}/{ident}')
    expected = set(result.get(STATE_KEYS['C'], {}))
    for land in classes:
        if set(result.get(STATE_KEYS[land], {})) != expected:
            raise ValueError(f'Incomplete country/year endpoint stock for {land}')
    for flow in flows:
        if flow not in result or set(result[flow]) != expected:
            raise ValueError(f'Missing direction keys in final solver result: {flow}')
    ledger, checks, roundoff = [], [], []
    for country, year in sorted(expected):
        base, end, incoming, outgoing = {}, {}, dict.fromkeys(classes, 0.), dict.fromkeys(classes, 0.)
        for land in classes:
            if country not in result.get(BASE_KEYS[land], {}):
                raise ValueError(f'Missing baseline {country}/{land}')
            base[land] = number(result[BASE_KEYS[land]][country], f'{country}/{land}/base')
            end[land] = number(result[STATE_KEYS[land]][country,year], f'{country}/{land}/end', nonnegative=False)
        for flow, (source, target) in flows.items():
            area = number(result[flow][country, year], f'{country}/{year}/{flow}', nonnegative=False)
            # Do not silently truncate solver residuals: negative physical flow must be re-solved.
            if area < 0:
                raise ValueError(f'Negative final gross flow: {country}/{flow}={area}')
            background = number((result.get('background_'+flow) or {}).get((country,year), 0), 'background '+flow)
            total = area + background
            incoming[target] += total
            outgoing[source] += total
            ledger.append(dict(country=country,year=int(year),direction=flow,source=source,
                               target=target,solver_area_ha=area,background_area_ha=background,area_ha=total))
        for land in classes:
            solver_endpoint=end[land]
            reconstructed = base[land] + incoming[land] - outgoing[land]
            operand = max(1., abs(base[land]), abs(incoming[land]), abs(outgoing[land]))
            roundoff_tol = min(atol, 8. * math.ulp(operand))
            if land == 'O' and abs(reconstructed) <= atol:
                # This endpoint is the residual of the three optimized national stocks.
                # A solved binding source budget may leave a sub-square-metre negative
                # residue. Both independent accounts must agree within the absolute area
                # reporting precision before this residual can be published as zero.
                roundoff_tol = atol
            if -roundoff_tol <= end[land] < 0.:
                end[land]=0.
                roundoff.append(dict(country=country,year=int(year),land_class=land,
                    solver_endpoint_ha=solver_endpoint,reported_endpoint_ha=0.,
                    correction_ha=-solver_endpoint,roundoff_tolerance_ha=roundoff_tol))
            demand_key = {'C':'cropland_demand_effective_by_region_year','G':'grassland_demand_effective_by_region_year'}.get(land)
            demand = number((result.get(demand_key) or {}).get((country,year), 0), 'endpoint demand') if demand_key else 0
            tol = tolerance(end[land], reconstructed, atol, rtol)
            passed = (abs(end[land]-reconstructed) <= tol and end[land] >= 0.
                      and outgoing[land] <= base[land]+tolerance(outgoing[land],base[land],atol,rtol)
                      and demand <= end[land]+tolerance(demand,end[land],atol,rtol))
            checks.append(dict(country=country, year=int(year), land_class=land,
                               baseline_ha=base[land],incoming_ha=incoming[land],outgoing_ha=outgoing[land],
                               endpoint_ha=end[land],solver_endpoint_ha=solver_endpoint,
                               roundoff_normalization_ha=end[land]-solver_endpoint,roundoff_tolerance_ha=roundoff_tol,
                               reconstructed_ha=reconstructed,demand_ha=demand,
                               residual_ha=end[land]-reconstructed,tolerance_ha=tol,passed=passed))
        if buffer_enabled:
            national = number(result['national_land_area_ha'][country], f'{country}/national land area')
            if abs(sum(base.values())-national) > tolerance(sum(base.values()),national,atol,rtol):
                raise ValueError(f'Baseline land differs from national land area: {country}')
            if sum(end.values()) > national+tolerance(sum(end.values()),national,atol,rtol):
                raise ValueError(f'Endpoint land exceeds national land area: {country}/{year}')
        if abs(sum(end.values())-sum(base.values())) > tolerance(sum(end.values()),sum(base.values()),atol,rtol):
            raise ValueError(f'National land total changed: {country}/{year}')
    ledger = pd.DataFrame(ledger,columns=['country','year','direction','source','target','solver_area_ha','background_area_ha','area_ha'])
    checks = pd.DataFrame(checks)
    if output_dir:
        Path(output_dir).mkdir(parents=True,exist_ok=True)
        ledger.to_csv(Path(output_dir)/'land_final_gross_ledger.csv',index=False)
        checks.to_csv(Path(output_dir)/'land_balance_by_country_class.csv',index=False)
    if not checks.empty and not checks.passed.all():
        raise ValueError('Final land allocation failed country/class conservation, source budgets or demand coverage: '
                         +checks.loc[~checks.passed].head(10).to_json(orient='records'))
    # Publish normalized endpoints only after all original conservation,
    # source and demand checks pass. Gross flows and solver variables stay intact.
    for row in roundoff:
        result[STATE_KEYS[row['land_class']]][row['country'],row['year']]=row['reported_endpoint_ha']
    result['land_endpoint_roundoff']=roundoff
    if output_dir:
        pd.DataFrame(roundoff,columns=['country','year','land_class','solver_endpoint_ha',
            'reported_endpoint_ha','correction_ha','roundoff_tolerance_ha']).to_csv(
                Path(output_dir)/'land_endpoint_roundoff.csv',index=False)
    return ledger, checks


def build_transition_frames(result, universe):
    ledger, _ = final_gross_ledger(result)
    rows = []
    country_by_code = getattr(universe,'country_by_m49',{}) or {}
    code_by_country = getattr(universe,'m49_by_country',{}) or {}
    iso_by_country = getattr(universe,'iso3_by_country',{}) or {}
    for (region,year), group in ledger.groupby(['country','year'],sort=True):
        code = normalize_m49(code_by_country.get(region, region))
        country = country_by_code.get(code, country_by_code.get(code.lstrip("'"),region))
        row = dict(M49_Country_Code=code,country=country,iso3=iso_by_country.get(country,''),year=int(year))
        for entry in group.itertuples():
            name = ALL_OUT_NAMES[entry.direction]
            row[name] = entry.area_ha
            row['solver_'+name] = entry.solver_area_ha
            row['background_'+name] = entry.background_area_ha
        for name in FORBIDDEN: row.setdefault(name, 0.)
        row['grassland_to_othernat'] = row['pasture_to_othernat']
        rows.append(row)
    full = pd.DataFrame(rows)
    meta = ['M49_Country_Code','country','iso3','year']
    flows = gross_flows(result.get('other_natural_land_buffer_enabled', False),
                       result.get('afforestation_other_natural_enabled', False))
    names = [ALL_OUT_NAMES[k] for k in flows]
    if full.empty:
        full = pd.DataFrame(columns=meta+names+list(FORBIDDEN))
    if full.duplicated(['M49_Country_Code','year']).any():
        raise ValueError('Distinct solver regions map to one country; country gross flows cannot be merged implicitly')
    coarse = full[list(dict.fromkeys(meta+names+['cropland_to_othernat','pasture_to_othernat']))].copy()
    deltas = full[meta].copy()
    for land,label in [('C','cropland'),('G','grassland'),('F','forest')]:
        deltas['d_'+label+'_ha'] = sum((full[ALL_OUT_NAMES[k]]*((b==land)-(a==land)) for k,(a,b) in flows.items()))
    deltas['nonforest_to_cropland_ha'] = full['nonforest_to_cropland']
    deltas['nonforest_to_grassland_ha'] = full['nonforest_to_grassland']
    if OTHER_FOREST in flows:
        deltas[OTHER_FOREST+'_ha'] = full[OTHER_FOREST]
    return coarse,deltas,full


def check_schedule(endpoint, annual, *, output_dir=None, atol=ATOL_HA, rtol=RTOL):
    """Every endpoint gross direction must survive temporal disaggregation."""
    keys=['M49_Country_Code']
    cols=[OUT_NAMES[k] for k in FLOWS]
    cols += [BUFFER_OUT_NAMES[k] for k in BUFFER_FLOWS if BUFFER_OUT_NAMES[k] in endpoint]
    if OTHER_FOREST in endpoint:
        cols.append(OTHER_FOREST)
    if endpoint.empty and annual.empty:return pd.DataFrame()
    for label, frame in [('endpoint',endpoint),('annual',annual)]:
        missing=set(keys+cols)-set(frame)
        if missing:raise ValueError(f'{label} missing gross columns: {sorted(missing)}')
        if frame[cols].isna().any().any():raise ValueError(f'{label} gross flows contain NaN')
    a=endpoint.groupby(keys)[cols].sum(); b=annual.groupby(keys)[cols].sum()
    if set(a.index)!=set(b.index):raise ValueError('Country coverage changed during LUC disaggregation')
    records=[]
    for country in a.index:
        for flow in cols:
            lhs=number(a.loc[country,flow],flow);rhs=number(b.loc[country,flow],flow)
            tol=tolerance(lhs,rhs,atol,rtol)
            records.append(dict(M49_Country_Code=country,direction=flow,endpoint_ha=lhs,
                                annual_sum_ha=rhs,residual_ha=rhs-lhs,tolerance_ha=tol,passed=abs(lhs-rhs)<=tol))
    frame=pd.DataFrame(records)
    if output_dir:frame.to_csv(Path(output_dir)/'luc_schedule_area_checks.csv',index=False)
    if not frame.passed.all():raise ValueError('LUC annual schedule changed gross conversion areas')
    return frame


def split_existing_forest(forest_frame, base_by_m49, gross_frame, *, base_year=2020):
    """Surviving original forest excludes gross clearing even when net F is unchanged."""
    out=forest_frame.copy()
    base={normalize_m49(k):number(v,'baseline forest') for k,v in base_by_m49.items()}
    g=gross_frame.copy()
    cols=['forest_to_cropland','forest_to_pasture','cropland_to_forest','pasture_to_forest']
    if not g.empty:
        if OTHER_FOREST in g:
            cols.append(OTHER_FOREST)
        g['M49_Country_Code']=g.M49_Country_Code.map(normalize_m49)
        if not set(cols).issubset(g):raise ValueError('Forest split requires four gross directions')
        g=g.groupby(['M49_Country_Code','year'])[cols].sum()
    totals=[];existing=[];restored=[];bases=[]
    for row in out.itertuples(index=False):
        code=normalize_m49(row.M49_Country_Code);year=int(row.year)
        if code not in base:raise ValueError(f'Missing baseline forest for {code}; no terminal-area fallback')
        f0=base[code]
        if year>base_year:
            if g.empty or (code,year) not in g.index:raise ValueError(f'Missing gross forest ledger for {code}/{year}')
            v=g.loc[code,year]
            loss=number(v.forest_to_cropland+v.forest_to_pasture,'forest clearing',nonnegative=False)
            gain=number(v.cropland_to_forest+v.pasture_to_forest+v.get(OTHER_FOREST, 0.),
                        'forest restoration',nonnegative=False)
        else:loss=gain=0.
        surviving=f0-loss;total=number(row.forest_ha,'terminal forest',nonnegative=False)
        if min(total,surviving,loss,gain) < -ATOL_HA or abs(total-surviving-gain)>tolerance(total,surviving+gain):
            raise ValueError(f'Forest split inconsistent with final gross account {code}/{year}')
        # Validate the raw signed stocks first. Solver roundoff near zero is
        # normalized only within the existing absolute area tolerance; it must
        # not become negative forest sink activity in the emissions module.
        totals.append(max(0.,total));existing.append(max(0.,surviving));restored.append(max(0.,gain));bases.append(f0)
    out['forest_total_ha']=totals;out['forest_base_ha']=bases
    out['forest_existing_ha']=existing;out['forest_restored_ha']=restored
    out['forest_ha']=existing
    return out


def input_fingerprint(directory):
    p=Path(directory)
    if not p.is_dir():return {'version':VERSION,'directory':str(p),'status':'missing'}
    names={'intake.csv','feed_sources.csv','commodity_feed.csv','pasture_yield.csv',
           'land.csv','afforestation.csv','nonmarket_supply.csv','feed_origin_land.csv','manifest.json'}
    if (p/'manifest.json').is_file():
        manifest = json.loads((p/'manifest.json').read_text(encoding='utf-8-sig'))
        names.update(manifest[k] for k in ('other_natural_afforestation_table','forest_target_afforestation_table') if manifest.get(k))
    if (p/'future_recipe').is_dir():
        names.update(str(f.relative_to(p)) for f in (p/'future_recipe').rglob('*')
                     if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc')
    from dmi_reference import reference_fingerprint, file_hash
    from crop_yield_reference import yield_reference_source_files
    return {'version':VERSION,'dmi':reference_fingerprint(p),
            'crop_yield_reference':{str(path):file_hash(path) for path in yield_reference_source_files(p)},
            'files':{name:(hashlib.sha256((p/name).read_bytes()).hexdigest()
            if (p/name).is_file() else 'missing') for name in sorted(names)}}
