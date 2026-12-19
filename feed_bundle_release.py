"""Fail-closed release of a source-backed feed bundle into a NEW directory.

This is the only preparation step that writes ``status=reviewed``. It does not
trust summary pass flags: source masses, nutrients, resources and land are
recomputed, and the current S2 loader is run against the staged reference.
Failed staging trees retain their completed audits and last attempted step;
the source candidate is never changed.
"""
from config_paths import get_data_path
from pathlib import Path
from datetime import datetime,timezone
import contextlib,hashlib,json,os,shutil,tempfile,zipfile
import numpy as np
import pandas as pd

VERSION='feed_bundle_release_20261027_v4'
KEYS=['M49_Country_Code','livestock_commodity']
ROOT=Path(__file__).resolve().parent
CODE_FILES=['feed_bundle_release.py','pasture_feed_contract.py','dmi_reference.py',
    'feed_origin_land.py','feed_product_accounts.py','future_feed_recipe.py','future_feed_physical_policy.py','S2_0_load_data.py',
    'S3_2_feed_demand.py','livestock_reference.py','species_feed_quality.py',
    'product_source_scope.py','product_scope_adapter.py','production_scope.py',
    'nonresident_livestock.py','resident_parent_activity.py','processing_output_reference.py','pasture_luc_accounts.py','config_paths.py',
    'S1_0_schema.py','oilcrop_accounts.py','commodity_reference.py',
    'physical_recipe_calibration.py','physiological_feed_reference.py',
    'monogastric_energy_reference.py','porcine_energy_reference.py',
    'poultry_product_activity.py','poultry_inventory_scope.py',
    'porcine_herd_activity.py','chicken_flock_reference.py','source_feed_quality.py',
    'feed_material_pools.py','feed_recipe_calibration.py','dmi_energy_calibration.py',
    'dmi_herd_completion.py','feed_land_preparation.py','provenance_paths.py',
    'small_ruminant_energy_reference.py','model_scaffold_scope.py',
    'poultry_stage_nutrients.py','forage_origin_accounting.py','feed_material_identity.py',
    'feed_market_balance.py','grazing_reference_sync.py','ruminant_joint_energy.py',
    'donor_supplement_scope.py','historical_supplement_reference.py',
    'feed_residue_production_link.py','feed_cereal_straw_trade.py',
    'crop_production_recovery.py','crop_yield_reference.py']
EVIDENCE_FILES=['recipe.csv','account_groups.csv','nutrient_coefficients.csv',
                'nutrition_requirements.csv','resource_capacities.csv']
OPTIONAL_EVIDENCE_FILES=['poultry_stage_policy.json','market_feed_links.csv',
                         'source_parameter_reviews.json','ruminant_joint_energy_requirements.csv']


def sha256(path):
    p=Path(path)
    if not p.is_file():raise ValueError('Missing pinned file: '+str(p))
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def _json(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False))


def _input_state(paths):
    # Optional inputs are pinned as absent, so appearing during replay is also
    # a generation change rather than silently escaping the hash boundary.
    return {str(Path(p).resolve()):sha256(p) if Path(p).is_file() else None for p in paths}


def bundle_pins(root):
    from pasture_feed_contract import SCHEMAS
    from dmi_reference import FILES
    names=list(SCHEMAS)+['manifest.json','feed_origin_land.csv','required_data_gaps.csv']+['dmi_2020/'+n for n in FILES]
    pins={n:sha256(Path(root)/n) for n in names}
    recovery=Path(root)/'crop_production_recovery.csv'
    pins[recovery.name]=sha256(recovery) if recovery.is_file() else None
    for name in ('crop_yield_reference.csv','crop_yield_reference_donors.csv',
                 'crop_yield_reference_provenance.json','cropland_partition_reference.csv',
                 'cropland_partition_provenance.json','cropland_partition_source_rows.csv'):
        path=Path(root)/name
        pins[name]=sha256(path) if path.is_file() else None
    if (Path(root)/'future_recipe').is_dir():
        pins.update({str(p.relative_to(root)):sha256(p) for p in (Path(root)/'future_recipe').rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'})
    return pins


def create_evidence_pins(candidate,evidence,source_files):
    """Freeze inputs for review; this writes no approval or readiness assertion."""
    evidence=Path(evidence)
    if not source_files:raise ValueError('Independent source files must be pinned')
    proof=dict(version=VERSION,bundle_hashes=bundle_pins(candidate),
        code_hashes={n:sha256(ROOT/n) for n in CODE_FILES},
        evidence_hashes={**{n:sha256(evidence/n) for n in EVIDENCE_FILES},
            **{n:sha256(evidence/n) if (evidence/n).is_file() else None for n in OPTIONAL_EVIDENCE_FILES}},
        source_hashes={str(Path(p).resolve()):sha256(p) for p in source_files})
    target=evidence/'release_input_pins.json'
    if target.exists():raise FileExistsError('Preserve the previous review pin set: '+str(target))
    _write_json(target,proof)
    return proof


def _verify_pins(candidate,evidence,proof):
    if proof.get('version')!=VERSION:raise ValueError('Missing or incompatible release evidence pins')
    actual=bundle_pins(candidate)
    if actual!=proof.get('bundle_hashes'):raise ValueError('Candidate inputs changed or pin coverage incomplete')
    if {n:sha256(ROOT/n) for n in CODE_FILES}!=proof.get('code_hashes'):
        raise ValueError('Release implementation changed after evidence preparation')
    if {**{n:sha256(evidence/n) for n in EVIDENCE_FILES},
        **{n:sha256(evidence/n) if (evidence/n).is_file() else None for n in OPTIONAL_EVIDENCE_FILES}}!=proof.get('evidence_hashes'):
        raise ValueError('Nutrition evidence changed or pin coverage incomplete')
    sources=proof.get('source_hashes',{})
    if not sources or any(sha256(p)!=h for p,h in sources.items()):
        raise ValueError('Independent source evidence missing or changed')
    # Diagnostic ledgers may have complete group coverage while explicitly
    # lacking scientific publication/release clearance. Never reinterpret that
    # provenance as approved merely because the arithmetic happens to close.
    def has_nonpublishable(value):
        if isinstance(value,dict):
            if 'publishable' in value and value['publishable'] is not True:return True
            return any(has_nonpublishable(v) for v in value.values())
        if isinstance(value,list):return any(has_nonpublishable(v) for v in value)
        return False
    stage_policy=Path(evidence)/'poultry_stage_policy.json'
    stage_proof=None
    if stage_policy.is_file():
        policy=_json(stage_policy)
        if policy.get('reviewed_use')!='source_ration_parameter_only' or not str(policy.get('assumptions','')).strip():
            raise ValueError('Stage-ration parameter use needs explicit assumptions and review scope')
        stage_proof=(Path(policy['directory'])/'provenance.json').resolve()
        from poultry_stage_nutrients import POLICY
        if _json(stage_proof).get('policy')!=POLICY:
            raise ValueError('Unsupported stage-ration parameter policy')
    for p in sources:
        # This specific source-ration estimate is recomputed below, including
        # every physical stage and its independent annual ME. Its standalone
        # publication flag is not an assertion that a recipe fails physics.
        if Path(p).resolve()==stage_proof:continue
        if Path(p).suffix.lower()=='.json' and has_nonpublishable(_json(p)):
            review_path=Path(evidence)/'source_parameter_reviews.json'
            review=_json(review_path) if review_path.is_file() else {}
            if (review.get('reviewed_use')!='parameters_only'
                or not str(review.get('sources',{}).get(sources[p],'')).strip()):
                raise ValueError('Diagnostic or unreviewed source is explicitly nonpublishable: '+p)


def _read(path,columns,keys):
    from pasture_luc_accounts import normalize_m49
    f=pd.read_csv(path,dtype={'M49_Country_Code':str})
    if not set(columns)<=set(f):raise ValueError(Path(path).name+' lacks required evidence columns')
    if f.empty or f[keys].isna().any().any() or f.duplicated(keys).any():
        raise ValueError(Path(path).name+' has missing or duplicate evidence keys')
    if 'M49_Country_Code' in f:f['M49_Country_Code']=f.M49_Country_Code.map(normalize_m49)
    if f.duplicated(keys).any():raise ValueError('Duplicate normalized evidence keys')
    return f


def _nonnegative(frame,cols):
    v=frame[cols].to_numpy(float)
    if (~np.isfinite(v)|(v<0)).any():raise ValueError('Nonfinite or negative physical quantities: '+str(cols))


def _same_series(actual,expected,label):
    if set(actual.index)!=set(expected.index):raise ValueError(label+' coverage differs')
    if not np.allclose(actual.reindex(expected.index),expected,rtol=1e-9,atol=.001,equal_nan=False):
        raise ValueError(label+' quantities do not close')


def load_cropland_partition_reference(directory,source_hashes):
    """Validate optional national crop reservations against original FAO rows.

    source_hashes has already passed _verify_pins. Released recipes must leave
    the sourced temporary/permanent crop area available; fallow is an explicit
    upper-bound allowance for forage, not an observed forage allocation.
    """
    root=Path(directory)
    names=['cropland_partition_reference.csv','cropland_partition_provenance.json',
           'cropland_partition_source_rows.csv']
    present=[(root/n).is_file() for n in names]
    if not any(present):return pd.DataFrame()
    if not all(present):raise ValueError('Incomplete cropland partition source contract')
    fields={6620:'cropland_ha',6630:'temporary_crops_ha',6633:'temporary_meadows_and_pastures_ha',
            6640:'temporary_fallow_ha',6650:'permanent_crops_ha'}
    columns=['M49_Country_Code','reference_year','reference_id','policy','source_archive',
             'source_member','source_sha256','source_flag','source_unit',
             'protected_primary_crop_area_ha','dedicated_forage_area_cap_ha']+list(fields.values())
    columns += [f'source_data_row_{code}' for code in fields]
    refs=_read(root/names[0],columns,['M49_Country_Code','reference_year'])
    policy='preserve_temporary_and_permanent_crop_area_allow_all_temporary_fallow_for_forage'
    proof=_json(root/names[1])
    if (proof.get('reference_sha256')!=sha256(root/names[0]) or
        proof.get('source_rows_sha256')!=sha256(root/names[2]) or proof.get('method')!=policy or
        not refs.policy.eq(policy).all() or not refs.reference_year.eq(2020).all() or
        not refs.source_unit.eq('1000 ha').all()):
        raise ValueError('Cropland partition provenance, year or unit differs')
    _nonnegative(refs,list(fields.values())+['protected_primary_crop_area_ha','dedicated_forage_area_cap_ha'])
    if (not np.allclose(refs.protected_primary_crop_area_ha,refs.temporary_crops_ha+refs.permanent_crops_ha,rtol=0,atol=1e-6) or
        not np.allclose(refs.dedicated_forage_area_cap_ha,refs.temporary_meadows_and_pastures_ha+refs.temporary_fallow_ha,rtol=0,atol=1e-6) or
        not np.allclose(refs.cropland_ha,refs.protected_primary_crop_area_ha+refs.dedicated_forage_area_cap_ha,rtol=0,atol=1e-6)):
        raise ValueError('Cropland source partition does not conserve national area')
    checks={}
    for row in refs.to_dict('records'):
        archive=Path(row['source_archive'])
        archive=(archive if archive.is_absolute() else root/archive).resolve()
        if (source_hashes.get(str(archive))!=row['source_sha256'] or
                proof.get('source_archive_sha256')!=row['source_sha256']):
            raise ValueError('Cropland original archive is not pinned')
        group=checks.setdefault((archive,row['source_member']),{})
        for code,field in fields.items():
            number=float(row[f'source_data_row_{code}'])
            if not np.isfinite(number) or number<1 or not number.is_integer():
                raise ValueError('Invalid cropland source row locator')
            group.setdefault(int(number),[]).append((row['M49_Country_Code'],code,float(row[field]),row['source_flag']))
    from pasture_luc_accounts import normalize_m49
    for (archive,member),wanted in checks.items():
        with zipfile.ZipFile(archive) as source:
            offset=0
            for part in pd.read_csv(source.open(member),chunksize=200000,low_memory=False):
                selected=[n for n in wanted if offset<n<=offset+len(part)]
                for number in selected:
                    actual=part.iloc[number-offset-1]
                    for country,code,area,flag in wanted.pop(number):
                        if (normalize_m49(actual['Area Code (M49)'])!=country or
                            actual['Item Code']!=code or actual.Year!=2020 or actual.Element!='Area' or
                            actual.Unit!='1000 ha' or str(actual.Flag)!=str(flag) or
                            not np.isfinite(float(actual.Value)) or
                            not np.isclose(float(actual.Value)*1000,area,rtol=0,atol=1e-6)):
                            raise ValueError('Cropland partition differs from original country/item/year/unit/value/flag/row')
                offset+=len(part)
                if not wanted:break
        if wanted:raise ValueError('Cropland original source row missing')
    return refs.set_index('M49_Country_Code')


def audit_recipe_and_nutrition(bundle,reference,evidence,source_hashes):
    """Recompute actual ingredient masses and every declared nutrient constraint."""
    evidence=Path(evidence)
    recipe=_read(evidence/'recipe.csv',KEYS+['source_kind','source_item','material',
        'feed_commodity','resource_pool','dm_kg','source_id','source_sha256'],KEYS+['source_kind','source_item','material','feed_commodity'])
    mapping=_read(evidence/'account_groups.csv',KEYS+['group','species'],KEYS)
    coefficient_keys=['species','material','nutrient']
    country_coefficients='M49_Country_Code' in pd.read_csv(evidence/'nutrient_coefficients.csv',nrows=0).columns
    if country_coefficients:coefficient_keys=['M49_Country_Code']+coefficient_keys
    coefficients=_read(evidence/'nutrient_coefficients.csv',
        coefficient_keys+['value_per_kg_DM','source_id','source_sha256'],coefficient_keys)
    requirements=_read(evidence/'nutrition_requirements.csv',
        ['M49_Country_Code','group','nutrient','basis','lower','upper','coverage','source_id','source_sha256'],
        ['M49_Country_Code','group','nutrient','basis'])
    for frame in [recipe,coefficients,requirements]:
        if (frame.source_id.isna().any() or frame.source_id.astype(str).str.strip().eq('').any()
            or not set(frame.source_sha256)<=set(source_hashes.values())):
            raise ValueError('Every recipe/nutrition parameter needs a pinned source receipt')
    _nonnegative(recipe,['dm_kg']);_nonnegative(coefficients,['value_per_kg_DM'])
    if not requirements.basis.isin(['per_kg_DM','per_kg_basal_DM','annual_total']).all():raise ValueError('Unknown nutrition units')
    _nonnegative(requirements,['lower'])
    upper=requirements.upper.to_numpy(float)
    unbounded=requirements.basis.eq('annual_total').to_numpy()&np.isposinf(upper)
    if ((~np.isfinite(upper)&~unbounded)|(upper<0)).any() or (requirements.lower>requirements.upper).any():
        raise ValueError('Invalid nutrient interval')
    if not requirements.coverage.eq('whole_group').all():raise ValueError('Partial or proxy-only activity proof cannot release a whole group')
    stage_cp=None
    stage_policy=evidence/'poultry_stage_policy.json'
    if stage_policy.is_file():
        from poultry_stage_nutrients import read_stage_reference_bundle
        policy=_json(stage_policy)
        physical_me=requirements[requirements.nutrient.eq('chicken_ME')&requirements.basis.eq('annual_total')]
        physical_me=physical_me[['M49_Country_Code','group','lower','coverage']].rename(columns={'lower':'lower_MJ'})
        stage=read_stage_reference_bundle(policy['directory'],physical_me,scenario=policy['scenario'])
        pinned={str(Path(p).resolve()):h for p,h in source_hashes.items()}
        if any(pinned.get(str(Path(p).resolve()))!=sha256(p) for p in stage['verified_inputs'].values()):
            raise ValueError('Stage physical profiles, allocation and primary sources must be release-pinned')
        stage_cp=stage['ledger'].set_index(['M49_Country_Code','group']).reference_CP_kg
    active=reference.intake.set_index(KEYS).reference_total_dm_kg
    _same_series(recipe.groupby(KEYS).dm_kg.sum(),active,'Recipe/DMI')
    if set(pd.MultiIndex.from_frame(mapping[KEYS]))!=set(active.index):raise ValueError('Nutrition group map must cover every active account exactly once')
    src=bundle.frames['feed_sources.csv'].merge(active.rename('total_dm_kg'),left_on=KEYS,right_index=True,validate='many_to_one')
    src['expected_dm_kg']=src.dm_share*src.total_dm_kg
    if 'annual_dm_kg' in src:
        _nonnegative(src,['annual_dm_kg'])
        if not np.allclose(src.annual_dm_kg,src.expected_dm_kg,rtol=1e-9,atol=.001):
            raise ValueError('Stored source mass differs from frozen DMI times share')
    sk=KEYS+['source_kind','source_item']
    actual_source=recipe.groupby(sk).dm_kg.sum();expected_source=src.groupby(sk).expected_dm_kg.sum()
    _same_series(actual_source[actual_source.gt(0)],expected_source[expected_source.gt(0)],'Recipe/source partition')
    grain=recipe[recipe.source_kind.eq('commodity_feed')]
    comm=bundle.frames['commodity_feed.csv'].copy()
    grain_total=src[src.source_kind.eq('commodity_feed')].groupby(KEYS).expected_dm_kg.sum()
    comm=comm.merge(grain_total.rename('grain_total'),left_on=KEYS,right_index=True,validate='many_to_one')
    comm['expected_dm_kg']=comm.dm_share*comm.grain_total
    actual_market=grain.groupby(KEYS+['feed_commodity']).dm_kg.sum()
    expected_market=comm.groupby(KEYS+['feed_commodity']).expected_dm_kg.sum()
    _same_series(actual_market[actual_market.gt(0)],expected_market[expected_market.gt(0)],'Recipe/market commodity partition')
    mapped=recipe.merge(mapping,on=KEYS,validate='many_to_one')
    group_keys=['M49_Country_Code','group']
    if mapping.groupby(group_keys).species.nunique().gt(1).any():raise ValueError('A physical group mixes species')
    groups=set(pd.MultiIndex.from_frame(mapping[group_keys]))
    if set(pd.MultiIndex.from_frame(requirements[group_keys]))!=groups:raise ValueError('Nutrition requirements omit an active group')
    joint_budget=None
    joint_path=evidence/'ruminant_joint_energy_requirements.csv'
    if joint_path.is_file():
        from ruminant_joint_energy import NE_KEYS,audit_actual_ration_energy
        joint_budget=_read(joint_path,group_keys+list(NE_KEYS)+['source_id','source_sha256'],group_keys)
        _nonnegative(joint_budget,list(NE_KEYS))
        if (not set(joint_budget.source_sha256)<=set(source_hashes.values())
            or joint_budget.source_id.isna().any() or joint_budget.source_id.astype(str).str.strip().eq('').any()
            or not set(pd.MultiIndex.from_frame(joint_budget[group_keys]))<=groups):
            raise ValueError('Joint net-energy requirements need complete group keys and pinned physical sources')
        joint_budget=joint_budget.set_index(group_keys)
    from species_feed_quality import quality_bounds,HERBIVORES,SUPPLEMENTS
    audits=[]
    for key,g in mapped.groupby(group_keys):
        country,group=key;species=g.species.iloc[0]
        co_group=coefficients[coefficients.species.eq(species)]
        if country_coefficients:co_group=co_group[co_group.M49_Country_Code.eq(country)]
        req=requirements[requirements.M49_Country_Code.eq(country)&requirements.group.eq(group)]
        quality=quality_bounds(species,group)
        minimum={x['nutrient'] for x in quality}
        energy='gross_energy' if species in HERBIVORES else 'pig_ME' if species=='Pigs' else 'chicken_ME'
        physical_energy=bool(((req.nutrient==energy)&(req.basis=='annual_total')&(req.lower>0)).any())
        source_dmi=req[req.nutrient.eq('source_DMI_reference')]
        fixed_source_dm=(len(source_dmi)==1 and source_dmi.basis.iloc[0]=='annual_total'
            and source_dmi.lower.iloc[0]>0 and source_dmi.lower.iloc[0]==source_dmi.upper.iloc[0]
            and np.isclose(source_dmi.lower.iloc[0],g.dm_kg.sum(),rtol=1e-9,atol=.001))
        # Existing whole-group source DMI remains an explicit proxy option;
        # it must retain every species concentration screen, including energy.
        # It is not relabelled as an independently measured energy requirement.
        if not minimum<=set(req.nutrient) or not (physical_energy or fixed_source_dm):
            raise ValueError('Nutrition policy lacks mandatory quality or whole-group physical energy requirements: '+str(key))
        for q in quality:
            # Annual physical ME replaces the commercial energy-concentration
            # transfer. Every other default quality constraint remains intact;
            # neither changing its units nor widening an interval can pass.
            if q['nutrient']==energy and physical_energy:continue
            if species=='Chicken' and q['nutrient']=='protein_monogastric' and stage_cp is not None and key in stage_cp.index:
                row=req[req.nutrient.eq(q['nutrient'])]
                if (len(row)!=1 or row.basis.iloc[0]!='annual_total'
                    or not np.isclose(row.lower.iloc[0],stage_cp.loc[key],rtol=2e-11,atol=1e-4)):
                    raise ValueError('Stage protein requirement differs from recomputed whole-flock source reference: '+str(key))
                continue
            row=req[req.nutrient.eq(q['nutrient'])&req.basis.isin(['per_kg_DM','per_kg_basal_DM'])]
            if len(row)!=1 or row.lower.iloc[0]<q['lower']-1e-12 or row.upper.iloc[0]>q['upper']+1e-12:
                raise ValueError('Mandatory species quality policy was omitted, rescaled or relaxed: '+str(key)+'/'+q['nutrient'])
        for r in req.itertuples(index=False):
            if r.nutrient=='source_DMI_reference':
                if not fixed_source_dm:raise ValueError('Source DMI reference differs from actual whole-group dry matter')
                audits.append(dict(M49_Country_Code=country,group=group,nutrient=r.nutrient,
                    basis=r.basis,value=float(g.dm_kg.sum()),lower=r.lower,upper=r.upper,passes=True))
                continue
            co=co_group[co_group.nutrient.eq(r.nutrient)].set_index('material').value_per_kg_DM
            v=g.material.map(co)
            if v.isna().any():raise ValueError('Missing actual recipe nutrient measurement: '+str(key)+'/'+r.nutrient)
            value=float((v*g.dm_kg).sum())
            if r.basis=='per_kg_DM':value/=float(g.dm_kg.sum())
            elif r.basis=='per_kg_basal_DM':
                supplement=g.source_kind.eq('external_supplement')&g.material.isin(SUPPLEMENTS)
                if (v[supplement]!=0).any():raise ValueError('Reserved supplements cannot add unverified basal nutrient credit')
                denominator=float(g.loc[~supplement,'dm_kg'].sum())
                if denominator<=0:raise ValueError('Positive basal food DM is required')
                value/=denominator
            tol=1e-6+1e-9*max(abs(value),abs(r.lower),abs(r.upper) if np.isfinite(r.upper) else 0.)
            passed=bool(value>=r.lower-tol and value<=r.upper+tol)
            audits.append(dict(M49_Country_Code=country,group=group,nutrient=r.nutrient,
                basis=r.basis,value=value,lower=r.lower,upper=r.upper,passes=passed))
        if joint_budget is not None and key in joint_budget.index:
            if species not in HERBIVORES:raise ValueError('IPCC ruminant net-energy requirements cannot apply to monogastrics')
            diet=g[['material','dm_kg']].assign(group=group)
            for nutrient in ['gross_energy','digestible_energy']:
                diet[nutrient]=diet.material.map(co_group[co_group.nutrient.eq(nutrient)].set_index('material').value_per_kg_DM)
                if diet[nutrient].isna().any():raise ValueError('Joint energy audit requires actual material GE and DE')
            replay=audit_actual_ration_energy(diet,joint_budget.loc[key],group=group)
            audits.append(dict(M49_Country_Code=country,group=group,nutrient='IPCC_original_GE_at_actual_DI',
                basis='annual_total',value=replay['supplied_GE_MJ'],lower=replay['required_GE_at_actual_DI_MJ'],
                upper=np.inf,actual_DI=replay['actual_DI'],passes=replay['passes']))
    result=pd.DataFrame(audits)
    if result.empty or not result.passes.all():raise ValueError('Actual recipe fails nutrient constraints')
    return recipe,result


def audit_all_resource_pools(recipe,evidence,source_hashes,*,bundle=None):
    """Check shared finite pools and explicit primary-market demand handoffs.

    Nonmarket production-linked caps are additionally recomputed from the main
    bundle. Primary crops explicitly linked to model commodities are cleared by
    the global production/trade/food/feed/land equations, not a historical Feed
    allocation ceiling. This audit creates no supply and does not certify that
    future market clearing succeeds. All other pools retain finite bounds.
    """
    c=_read(Path(evidence)/'resource_capacities.csv',
        ['M49_Country_Code','resource_pool','capacity_dm_kg','capacity_basis','source_id','source_sha256'],
        ['M49_Country_Code','resource_pool'])
    _nonnegative(c,['capacity_dm_kg'])
    if (c.source_id.isna().any() or c.source_id.astype(str).str.strip().eq('').any()
        or not set(c.source_sha256)<=set(source_hashes.values())):raise ValueError('Every resource pool needs pinned independent source evidence')
    if not c.capacity_basis.isin(['independent_source_quantity','documented_upper_bound','historical_fixed_reference']).all():
        raise ValueError('Resource capacity cannot be inferred from recipe demand')
    if recipe.resource_pool.isna().any() or recipe.resource_pool.astype(str).str.strip().eq('').any():raise ValueError('Every feed material needs a shared physical resource pool')
    keys=['M49_Country_Code','resource_pool'];need=recipe.groupby(keys).dm_kg.sum()
    market=pd.DataFrame()
    links_path=Path(evidence)/'market_feed_links.csv'
    if links_path.is_file():
        from feed_market_balance import validate_market_links
        links=_read(links_path,['M49_Country_Code','pool','model_commodity','dm_fraction',
            'source_id','source_sha256','policy'],['M49_Country_Code','pool'])
        links=pd.concat([validate_market_links(g) for _,g in links.groupby('M49_Country_Code')])
        if not set(links.source_sha256)<=set(source_hashes.values()):
            raise ValueError('Primary market conversions need pinned independent sources')
        if bundle is None:raise ValueError('Primary market handoff requires the actual commodity feed bundle')
        linked=recipe.merge(links.rename(columns={'pool':'resource_pool'}),on=keys,
            how='inner',validate='many_to_one',suffixes=('','_market'))
        if (not linked.source_kind.eq('commodity_feed').all()
            or not linked.feed_commodity.eq(linked.model_commodity).all()):
            raise ValueError('Only matching primary commodity feed can use joint market clearance')
        comm=bundle.frames['commodity_feed.csv'][KEYS+['feed_commodity','dm_fraction']]
        check=linked.merge(comm,on=KEYS+['feed_commodity'],how='left',
            validate='many_to_one',suffixes=('_market','_bundle'))
        if not np.allclose(check.dm_fraction_market,check.dm_fraction_bundle,rtol=1e-12,atol=1e-12):
            raise ValueError('Primary market dry matter differs from actual model feed conversion')
        market=linked.groupby(keys,as_index=False).dm_kg.sum().rename(columns={'dm_kg':'required_dm_kg'})
        market=market.merge(links.rename(columns={'pool':'resource_pool'}),on=keys,validate='one_to_one')
        market['required_feed_t']=market.required_dm_kg/(1000*market.dm_fraction)
        market['clearance_status']='requires_joint_market_clearance'
        market['supply_created_t']=0.
        need=need.drop(pd.MultiIndex.from_frame(market[keys]))
    cap=c.set_index(keys).capacity_dm_kg
    if set(need.index)-set(cap.index):raise ValueError('Active feed resource lacks a finite independent capacity')
    for r in c[c.capacity_basis.eq('historical_fixed_reference')].itertuples(index=False):
        used=recipe[recipe.M49_Country_Code.eq(r.M49_Country_Code)&recipe.resource_pool.eq(r.resource_pool)]
        if not set(used.source_kind)<={'external_supplement','food_waste'}:
            raise ValueError('Historical intake is not a supply bound for primary feed or grazing')
    result=need.rename('required_dm_kg').to_frame().join(cap)
    result['residual_dm_kg']=result.required_dm_kg-result.capacity_dm_kg
    if (result.residual_dm_kg>np.maximum(.001,1e-9*result.required_dm_kg)).any():
        raise ValueError('Shared baseline feed resource capacity exceeded')
    result=result.reset_index();result['clearance_status']='finite_resource_capacity_verified'
    return pd.concat([result,market],ignore_index=True)


def _species_allocation_stock_coverage(reference,physical):
    """Prove stock-only subgroups are already inside a whole-species allocation.

    GLEAM allocates a complete species diet to its products. A zero-output
    physical subgroup needs no second copy of that diet, but a readiness label
    alone cannot establish this: source rows, allocations, physical parent and
    actual S2 stock identities must all close.
    """
    a=reference.accounts
    if 'readiness' not in a:return set()
    claimed=a[a.readiness.eq('covered_by_species_product_feed_allocation')]
    if claimed.empty:return set()
    needed=set(KEYS+['species','activity_type','output_t_2020','annual_total_dmi_kg',
        'dm_kg_2015','parent_stock2020','stock2020','stock_source2020','stock_method2020'])
    if not needed<=set(a) or not hasattr(reference,'root'):
        raise ValueError('Species allocation coverage lacks independent source/physical proof')
    source=pd.read_csv(Path(reference.root)/'gleam_allocation_2015.csv',dtype={'M49_Country_Code':str})
    sk=['M49_Country_Code','species','production_system','source_intake_row']
    if not set(sk+['source_dm_kg','allocation_fraction','dm_kg_2015','livestock_commodity'])<=set(source):
        raise ValueError('Species allocation source rows are incomplete')
    allowed=set(reference.intake[KEYS].itertuples(index=False,name=None))
    actual=physical.set_index(['M49_Country_Code','commodity']).stock_head
    prepared=reference.stock.set_index(KEYS).stock2020
    covered=set()
    for (country,species),g in claimed.groupby(['M49_Country_Code','species'],dropna=False):
        peers=a[a.M49_Country_Code.eq(country)&a.species.eq(species)]
        if (g.activity_type.ne('physical_group_only').any() or g.output_t_2020.gt(0).any()
            or g.annual_total_dmi_kg.fillna(0).ne(0).any() or g.dm_kg_2015.fillna(0).ne(0).any()):
            raise ValueError('Species stock-only exemption overlaps product or allocated feed')
        values=peers[['stock2020','parent_stock2020']].to_numpy(float)
        if (not np.isfinite(values).all() or (values<0).any()
            or not peers.parent_stock2020.gt(0).all()
            or not np.allclose(peers.parent_stock2020,peers.parent_stock2020.iloc[0],rtol=1e-10,atol=1e-6)
            or not np.isclose(peers.stock2020.sum(),peers.parent_stock2020.iloc[0],rtol=1e-10,atol=1e-6)):
            raise ValueError('Species stock-only coverage does not conserve the physical parent')
        for r in peers.itertuples(index=False):
            key=(r.M49_Country_Code,r.livestock_commodity)
            if (any(pd.isna(v) or not str(v).strip() for v in [r.stock_source2020,r.stock_method2020])
                or not np.isclose(actual.get(key,np.nan),r.stock2020,rtol=1e-10,atol=1e-6)
                or not np.isclose(prepared.get(key,np.nan),r.stock2020,rtol=1e-10,atol=1e-6)):
                raise ValueError('Species stock-only physical source or S2 identity is missing')
        rows=source[source.M49_Country_Code.eq(country)&source.species.eq(species)]
        if rows.empty or rows.duplicated(sk+['livestock_commodity']).any():
            raise ValueError('Species source allocation is absent or duplicated')
        _nonnegative(rows,['source_dm_kg','allocation_fraction','dm_kg_2015'])
        totals=rows.groupby(sk).agg(source_min=('source_dm_kg','min'),source_max=('source_dm_kg','max'),
            fraction=('allocation_fraction','sum'),allocated=('dm_kg_2015','sum'))
        if (totals.source_max.sum()<=0 or not np.allclose(totals.source_min,totals.source_max,rtol=1e-10,atol=.001)
            or not np.allclose(totals.fraction,1.,rtol=1e-10,atol=1e-10)
            or not np.allclose(totals.allocated,totals.source_max,rtol=1e-9,atol=.001)
            or not np.allclose(rows.dm_kg_2015,rows.source_dm_kg*rows.allocation_fraction,rtol=1e-9,atol=.001)):
            raise ValueError('Whole-species source allocation fails mass closure')
        recipients=rows.groupby(KEYS).dm_kg_2015.sum()
        if set(recipients[recipients.gt(0)].index)-allowed:
            raise ValueError('Species source feed is allocated to an inactive recipient')
        declared=peers.set_index(KEYS).dm_kg_2015.fillna(0).astype(float)
        if not set(recipients.index)<=set(declared.index) or not np.allclose(
                recipients.reindex(declared.index,fill_value=0),declared,rtol=1e-9,atol=.001):
            raise ValueError('Species source allocation differs from prepared account masses')
        covered.update(g[KEYS].itertuples(index=False,name=None))
    return covered


def audit_active_coverage(reference,stats,livestock_commodities):
    """Find all activity in S2 and require independent resident physical stock.

    An account name or a positive product-based DMI is not proof of a resident
    herd. Products absent from the candidate must still enter this audit, using
    the full input dictionary supplied by the real S2 replay.
    """
    from nonresident_livestock import nonresident_scope_mask
    from resident_parent_activity import resident_parent_scope_mask
    from pasture_luc_accounts import normalize_m49
    allowed=set(reference.intake[KEYS].itertuples(index=False,name=None))
    nonresident=reference.accounts.loc[nonresident_scope_mask(reference.accounts)]
    secondary=reference.accounts.loc[resident_parent_scope_mask(reference.accounts)]
    exemptions=set(nonresident[KEYS].itertuples(index=False,name=None))|set(secondary[KEYS].itertuples(index=False,name=None))
    output_allowed=allowed|exemptions
    stocks=stats['stock'].copy();production=stats['production'].copy()
    stocks['M49_Country_Code']=stocks.M49_Country_Code.map(normalize_m49)
    production['M49_Country_Code']=production.M49_Country_Code.map(normalize_m49)
    physical=stocks[stocks.year.eq(2020)]
    if physical.duplicated(['M49_Country_Code','commodity']).any():
        raise ValueError('Duplicate physical S2 stock keys cannot establish coverage')
    stock=physical[np.isfinite(physical.stock_head)&physical.stock_head.gt(0)]
    livestock_commodities=set(livestock_commodities)|set(reference.accounts.livestock_commodity)|set(stocks.commodity)
    product=production[production.year.eq(2020)&production.commodity.isin(livestock_commodities)&production.production_t.gt(0)]
    stock_keys=set(stock[['M49_Country_Code','commodity']].itertuples(index=False,name=None))
    product_keys=set(product[['M49_Country_Code','commodity']].itertuples(index=False,name=None))
    missing=product_keys-exemptions-stock_keys
    if missing:
        raise ValueError(f'{len(missing)} positive resident livestock outputs lack finite positive physical S2 stock: '+str(sorted(missing)[:12]))
    stock_only=_species_allocation_stock_coverage(reference,physical)
    if stock_keys-allowed-stock_only:raise ValueError('Positive actual resident stock omitted from feed coverage: '+str(sorted(stock_keys-allowed-stock_only)[:8]))
    if product_keys-output_allowed:raise ValueError('Positive actual livestock output omitted from feed coverage: '+str(sorted(product_keys-output_allowed)[:8]))
    prepared=reference.stock.copy()
    prepared['M49_Country_Code']=prepared.M49_Country_Code.map(normalize_m49)
    if prepared.duplicated(KEYS).any():raise ValueError('Duplicate prepared physical stock keys')
    prepared=prepared[np.isfinite(prepared.stock2020)&prepared.stock2020.gt(0)]
    prepared_keys=set(prepared[KEYS].itertuples(index=False,name=None))
    missing=product_keys-exemptions-prepared_keys
    if missing:
        raise ValueError(f'{len(missing)} positive resident livestock outputs lack independently prepared physical stock: '+str(sorted(missing)[:12]))
    # The secondary-product exemption is narrowly linked to a sourced positive
    # egg parent, and both identities/quantities must survive actual S2 replay.
    physical_index=physical.set_index(['M49_Country_Code','commodity'])
    for r in secondary.itertuples(index=False):
        parent=(r.M49_Country_Code,r.resident_parent_commodity)
        child=(r.M49_Country_Code,r.livestock_commodity)
        if parent not in allowed or parent not in stock_keys or parent not in prepared_keys or child not in physical_index.index:
            raise ValueError('Resident secondary product lacks its complete active physical egg parent in S2')
        if physical_index.loc[child,'stock_head']!=0 or not np.isclose(physical_index.loc[parent,'stock_head'],r.resident_parent_physical_stock_head,rtol=1e-10,atol=1e-6):
            raise ValueError('Resident secondary physical stock identity changed in S2')
    return dict(positive_stock_accounts=len(stock_keys),positive_product_accounts=len(product_keys),
                resident_feed_accounts=len(allowed),nonresident_output_accounts=len(nonresident),
                resident_secondary_output_accounts=len(secondary),
                physical_stock_only_accounts_with_species_allocation=len(stock_only),
                independently_stock_supported_products=len(product_keys-exemptions),
                uncovered_positive_product_accounts=0,missing_positive_physical_stock_accounts=0)


def audit_s2_outputs(reference,stats,livestock_commodities=None):
    """Check real S2 values, ignoring any existing `matches`/`passed` columns."""
    from dmi_reference import evaluate_total_intake
    from nonresident_livestock import nonresident_scope_mask,META
    from product_source_scope import validated_excluded_product_keys
    if livestock_commodities is None:
        livestock_commodities=set(reference.accounts.livestock_commodity)|set(stats['stock'].commodity)
    audit_active_coverage(reference,stats,livestock_commodities)
    keys=['M49_Country_Code','commodity','year']
    p=stats['production']
    if p.duplicated(keys).any() or stats['stock'].duplicated(keys).any():raise ValueError('Duplicate S2 activity keys')
    expected=reference.production.set_index(keys).production_t
    actual=p.set_index(keys).production_t
    wanted=reference.production.production_t.notna()|reference.production.model_original_production_t.notna()
    index=pd.MultiIndex.from_frame(reference.production.loc[wanted,keys])
    if not set(index)<=set(actual.index) or not np.allclose(actual.reindex(index),expected.reindex(index),rtol=1e-9,atol=1e-6,equal_nan=True):
        raise ValueError('Prepared product values did not survive real S2 replay')
    physical=stats['stock'].set_index(keys).stock_head
    for r in reference.stock.itertuples(index=False):
        for y in (2015,2020):
            heads=getattr(r,'stock'+str(y))
            if pd.notna(heads) and heads>0:
                a=physical.get((r.M49_Country_Code,r.livestock_commodity,y),np.nan)
                if not np.isclose(a,heads,rtol=1e-10,atol=1e-6):raise ValueError('Positive physical population lost in S2')
    for r in reference.accounts.loc[nonresident_scope_mask(reference.accounts)].to_dict('records'):
        row=stats['stock'].set_index(keys).loc[(r['M49_Country_Code'],r['livestock_commodity'],2020)]
        if row.stock_head!=0 or any(row[k]!=r[k] for k in META):raise ValueError('Nonresident slaughter scope lost in S2')
    excluded=validated_excluded_product_keys(reference.production)
    for country,commodity in excluded:
        if pd.notna(actual.get((country,commodity,2020),np.nan)):raise ValueError('Withdrawn unknown production resurrected in S2')
    dm=evaluate_total_intake(reference.intake,stats['production'],stats['stock'],[2020])
    _same_series(dm.set_index(['country','livestock_commodity']).dm_total_kg,
        reference.intake.set_index(KEYS).reference_total_dm_kg,'S2/DMI')
    if 'feed_requirement' in stats and not stats['feed_requirement'].empty:raise ValueError('Legacy head-DMI feed entered verified S2 replay')
    return dm


def _fresh_s2(stage,reference,out):
    import S2_0_load_data as loader
    from S1_0_schema import ScenarioConfig
    from pasture_feed_contract import configure_paths
    paths=loader.DataPaths()
    configure_paths(paths,dict(pasture_feed_input_mode='verified',pasture_feed_bundle=str(stage),dmi_reference_mode='prepared_2020'))
    paths.feed_coeff_xlsx='NO_LEGACY_HEAD_DMI_INPUT.xlsx'
    # Pin only this loader's real input boundary, not unrelated multi-gigabyte
    # climate/transition files that DataPaths also exposes.
    from config_paths import get_input_base,get_src_base
    used=[paths.dict_v3_path,paths.production_faostat_csv,paths.fbs_csv,
          paths.manure_stock_with_ratio_csv,paths.fertilizer_efficiency_xlsx,
          Path(get_data_path('dict_v3_path')),
          Path(get_data_path('fish_panel'))]
    from crop_production_recovery import recovery_source_files
    # The optional table itself is in bundle_pins; retain the original crop
    # archives in the external S2 identity before and after the real replay.
    used.extend(recovery_source_files(stage)[1:])
    from crop_yield_reference import yield_reference_source_files
    used.extend(yield_reference_source_files(stage))
    inputs=_input_state(used)
    if not any(inputs.values()):raise ValueError('No actual S2 data inputs were identified')
    universe=loader.build_universe_from_dict_v3(paths.dict_v3_path,
        ScenarioConfig(years_hist_start=2015,years_hist_end=2020,years_future=[2080]))
    with (out/'S2.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        stats=loader.load_production_statistics(paths,universe)
    if _input_state(inputs)!=inputs:raise ValueError('S2 source changed during replay')
    maps=loader.load_emis_item_mappings(Path(get_data_path('dict_v3_path')))
    livestock_commodities=set(maps.feed_item_to_comm.values())|set(stats['stock'].commodity)
    coverage=audit_active_coverage(reference,stats,livestock_commodities)
    _write_json(out/'S2_active_coverage.json',coverage)
    dm=audit_s2_outputs(reference,stats,livestock_commodities)
    for k in ['production','stock']:stats[k].to_csv(out/('S2_'+k+'.csv'),index=False)
    if 'crop_yield_reference_audit' in stats:
        stats['crop_yield_reference_audit'].to_csv(out/'S2_crop_yield_reference_audit.csv',index=False)
    dm.to_csv(out/'S2_DMI.csv',index=False)
    _write_json(out/'S2_input_pins.json',dict(inputs=inputs,
        bundle_hashes=bundle_pins(stage),code_hashes={n:sha256(ROOT/n) for n in CODE_FILES}))
    return stats,dm,inputs


def audit_resources_and_land(bundle,production,detail,*,cropland_partition=None):
    from pasture_feed_contract import source_requirements_contract,NONMARKET_KINDS,validate_external_capacity
    from feed_origin_land import validate_origin_accounts
    for r in bundle.frames['nonmarket_supply.csv'].itertuples(index=False):validate_external_capacity(r,require_ready=True)
    contract=source_requirements_contract(detail,production,bundle,years=[2020])
    audit=pd.DataFrame(contract['reference_resource_audit'])
    src=bundle.frames['feed_sources.csv'];sup=bundle.frames['nonmarket_supply.csv']
    needed=set(src.loc[src.source_kind.isin(NONMARKET_KINDS)&src.dm_share.gt(0),
        ['M49_Country_Code','source_kind','source_item']].itertuples(index=False,name=None))
    seen=set() if audit.empty else set(audit[['country','kind','pool']].itertuples(index=False,name=None))
    if needed!=seen:raise ValueError('Every active nonmarket source needs an independent finite BASE capacity')
    if not audit.empty:
        _nonnegative(audit,['required_dm_kg','available_dm_kg','shortfall_dm_kg'])
        if (audit.shortfall_dm_kg>np.maximum(.001,1e-9*audit.required_dm_kg)).any():raise ValueError('BASE nonmarket resource demand exceeds independent capacity')
    land=bundle.frames['land.csv'].set_index('M49_Country_Code')
    origins=bundle.frames.get('feed_origin_land.csv')
    if origins is None:raise ValueError('Origin-land responsibilities are mandatory for release')
    validate_origin_accounts(origins,bundle.frames['land.csv'])
    active_countries=set(bundle.manifest['required_country_codes'])
    fixed=contract['other_primary_cropland_base_ha']
    links=set(origins[['M49_Country_Code','source_kind','source_item']].itertuples(index=False,name=None))
    if {(c,k,p) for c,k,p in needed if k=='nonpasture_grazing'}-links:raise ValueError('Outside-G resources lack retained-cover responsibility')
    dm=detail.set_index(['country','livestock_commodity']).dm_total_kg
    amounts=src.merge(dm.rename('total'),left_on=KEYS,right_index=True,validate='many_to_one')
    amounts['dm_kg']=amounts.dm_share*amounts.total
    pasture=amounts[amounts.source_kind.eq('pasture')].groupby('M49_Country_Code').dm_kg.sum()
    y=bundle.frames['pasture_yield.csv'].set_index('M49_Country_Code').pasture_yield_kg_per_ha
    rows=[]
    for c in active_countries:
        pasture_area=float(pasture.get(c,0.)/y[c]) if pasture.get(c,0.)>0 else 0.
        forage=float(contract['forage_base_ha'].get(c,0.));reserved=float(fixed.get(c,0.))
        g=float(land.at[c,'grassland_ha']);crop=float(land.at[c,'cropland_ha'])
        if pasture_area>g+max(.001,g*1e-9) or forage+reserved>crop+max(.001,crop*1e-9):
            raise ValueError('BASE pasture/forage and reserved origin land exceed national stocks: '+c)
        row=dict(M49_Country_Code=c,pasture_area_ha=pasture_area,grassland_ha=g,
            dedicated_forage_and_exports_ha=forage,origin_cropland_ha=reserved,cropland_ha=crop,
            other_pulses_in_crop_production_reference_ha=float(contract['other_pulses_reference_area_ha'].get(c,0.)),
            other_pulses_land_policy=contract['other_pulses_land_policy'])
        if cropland_partition is not None and c in cropland_partition.index:
            partition=cropland_partition.loc[c]
            protected=float(partition.protected_primary_crop_area_ha)
            cap=float(partition.dedicated_forage_area_cap_ha)
            if (not np.isclose(crop,partition.cropland_ha,rtol=0,atol=.001) or reserved>protected+.001 or
                forage>cap+max(.001,cap*1e-9) or protected+forage>crop+max(.001,crop*1e-9)):
                raise ValueError('BASE forage consumes independently reserved primary-crop land: '+c)
            row.update(protected_primary_crop_area_ha=protected,dedicated_forage_area_cap_ha=cap,
                represented_crop_reservation_ha=protected-reserved,
                crop_partition_reference_id=partition.reference_id)
        rows.append(row)
    return audit,pd.DataFrame(rows)


def release_feed_bundle(candidate,output,evidence,*,scenarios=('BASE','DEEP100_CDR500')):
    """Validate and atomically create a new reviewed bundle; never overwrite one."""
    from pasture_feed_contract import load_bundle
    from dmi_reference import load_reference
    candidate=Path(candidate).resolve();output=Path(output).resolve();evidence=Path(evidence).resolve()
    if output.exists():raise FileExistsError('Release destination must be new: '+str(output))
    if output==candidate or candidate in output.parents:raise ValueError('Release destination must be outside the candidate tree')
    if not scenarios or not {'BASE','DEEP100_CDR500'}<=set(scenarios):raise ValueError('BASE and deep-abatement contract scenarios are mandatory')
    output.parent.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='.feed_release_',dir=output.parent))
    state=dict(status='unpublished',candidate=str(candidate),output=str(output),evidence=str(evidence),
        last_attempted_step='copy_candidate')
    _write_json(work/'release_state.json',state)
    stage=work/'bundle';shutil.copytree(candidate,stage,symlinks=False)
    # Real loading precedes evidence processing; a forged status cannot
    # bypass schema, scope, shares, source or origin-land validation.
    state['last_attempted_step']='load_and_verify_inputs';_write_json(work/'release_state.json',state)
    bundles=[load_bundle(stage,scenario=s,require_ready=False) for s in scenarios]
    reference=load_reference(stage,require_complete=True)
    gaps=pd.read_csv(stage/'required_data_gaps.csv')
    if 'blocking' not in gaps:raise ValueError('Source review gaps need an explicit blocking disposition')
    blocking=gaps.blocking.astype(str).str.lower()
    if not blocking.isin(['true','false']).all() or blocking.eq('true').any():
        raise ValueError('Unresolved blocking source/scientific review gaps remain')
    proof=_json(evidence/'release_input_pins.json')
    _verify_pins(candidate,evidence,proof)
    if bundle_pins(stage)!=proof['bundle_hashes']:raise ValueError('Staged candidate differs from reviewed inputs')
    cropland_partition=load_cropland_partition_reference(stage,proof['source_hashes'])
    if not cropland_partition.empty and not set(cropland_partition.index)<=set(bundles[0].manifest['required_country_codes']):
        raise ValueError('Cropland partition target is outside the released country scope')
    audit_dir=stage/'release_audit';audit_dir.mkdir(exist_ok=False)
    state['last_attempted_step']='recipe_nutrition_and_resources';_write_json(work/'release_state.json',state)
    recipe,nutrition=audit_recipe_and_nutrition(bundles[0],reference,evidence,proof['source_hashes'])
    nutrition.to_csv(audit_dir/'nutrition_recomputed.csv',index=False)
    pool_audit=audit_all_resource_pools(recipe,evidence,proof['source_hashes'],bundle=bundles[0])
    pool_audit.to_csv(audit_dir/'shared_resource_recomputed.csv',index=False)
    state['last_attempted_step']='fresh_S2';_write_json(work/'release_state.json',state)
    stats,dm,s2_inputs=_fresh_s2(stage,reference,audit_dir)
    state['last_attempted_step']='resource_and_land_closure';_write_json(work/'release_state.json',state)
    resources,land=audit_resources_and_land(bundles[0],stats['production'],dm,cropland_partition=cropland_partition)
    resources.to_csv(audit_dir/'resource_recomputed.csv',index=False)
    land.to_csv(audit_dir/'land_recomputed.csv',index=False)
    # Review sources/code must remain identical throughout all calculations.
    _verify_pins(candidate,evidence,proof)
    manifest=_json(stage/'manifest.json')
    manifest.update(status='reviewed',require_base_resource_closure=True,require_origin_land_account=True)
    manifest['release_receipt']='release_audit/receipt.json'
    receipt=dict(version=VERSION,created_utc=datetime.now(timezone.utc).isoformat(),
        reference_year=2020,active_accounts=len(reference.intake),nutrition_constraints=len(nutrition),
        contract_scenarios=list(scenarios),input_proof=proof,
        audit_hashes={p.name:sha256(p) for p in audit_dir.iterdir() if p.is_file()},
        pending_joint_market_clearance=bool(pool_audit.clearance_status.eq('requires_joint_market_clearance').any()),
        scope='Input-method review, BASE nonmarket resources/nutrition/land and real S2 replay; primary market demand requires actual global commodity clearing; not future global optimization or net-zero validation')
    _write_json(audit_dir/'receipt.json',receipt);_write_json(stage/'manifest.json',manifest)
    readiness=stage/'readiness.json'
    if readiness.is_file():shutil.copy2(readiness,audit_dir/'candidate_readiness_before_release.json')
    _write_json(readiness,dict(status='reviewed',release_receipt='release_audit/receipt.json',
        active_accounts=len(reference.intake),blocking_gaps=0,
        validation_scope=receipt['scope']))
    state['last_attempted_step']='final_ready_load';_write_json(work/'release_state.json',state)
    for scenario in scenarios:load_bundle(stage,scenario=scenario,require_ready=True)
    _verify_pins(candidate,evidence,proof)
    if not s2_inputs or _input_state(s2_inputs)!=s2_inputs:raise ValueError('S2 inputs changed before final release')
    # os.rename within the same parent/filesystem exposes only the complete
    # successful tree. The original candidate is retained for sensitivity.
    if output.exists():raise FileExistsError('Release destination appeared during review')
    os.rename(stage,output)
    (work/'release_state.json').unlink()
    work.rmdir()
    return output


def main(argv=None):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    pin=commands.add_parser('pin',help='Freeze reviewed source/evidence inputs without approving a bundle')
    pin.add_argument('--candidate',required=True);pin.add_argument('--evidence',required=True)
    pin.add_argument('--source',action='append',required=True,help='Exact local source file; repeat for every source')
    release=commands.add_parser('release',help='Recompute all gates and atomically create a NEW reviewed directory')
    release.add_argument('--candidate',required=True);release.add_argument('--evidence',required=True)
    release.add_argument('--output',required=True)
    args=parser.parse_args(argv)
    if args.command=='pin':
        create_evidence_pins(args.candidate,args.evidence,args.source)
        print(str(Path(args.evidence)/'release_input_pins.json'))
    else:print(release_feed_bundle(args.candidate,args.output,args.evidence))


if __name__=='__main__':main()
