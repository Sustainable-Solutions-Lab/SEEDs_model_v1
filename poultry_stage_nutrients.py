"""Stage-complete reference CP budgets coupled to independent chicken ME.

This is a source-ration transfer, not a factorial amino-acid requirement or a
complete feeding certification. FAO (2013), Poultry Development Review, p.61
Table 1 supplies commercial broiler paired CP/ME points. University of Maine
Extension Bulletin 2222 Table 1 supplies paired stage ration intervals for
pullets, laying/breeding hens and dual-purpose birds. The uniform midpoint,
low-ratio and high-ratio scenarios are declared before resource optimisation.

Each occupied physical cohort, including mortality and replacements, retains
its full independent GLEAM ME budget. CP = stage ME * ration CP/ration ME.
CP and ME use the SAME complete-feed mass basis, so their ratio does not
require an assumed dry-matter fraction. This is not evidence of amino-acid,
mineral or vitamin adequacy, nor permission to reduce a physical ME budget.
"""
import math
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from monogastric_energy_reference import poultry_energy_budget

POLICY='whole_chicken_stages_paired_reference_CP_per_ME_transfer_v1'
FAO_URL='https://www.fao.org/4/i3531e/i3531e.pdf'
MAINE_URL='https://extension.umaine.edu/publications/2222e/'
SCENARIOS=('midpoint','low_ratio','high_ratio')
KCAL_LB_TO_MJ_KG=.004184/.45359237
SOURCE_SNAPSHOTS={
    'source_FAO':'4425ccf3a2a10ff15e8cd1905220b63b42278d8c7367d027aaa1f8642538112b',
    'source_Maine':'61d2382ed04a0bf625a5d2b1ce20d017275c4768dbd5f2ebebaade346ecfeb21'}


def reference_ration_catalog():
    """Return source numerical cells, with explicit source-age extensions."""
    rows=[]
    def add(key,age0,age1,cp0,cp1,me0,me1,source,locator,unit='kcal/lb',extension=False):
        factor=KCAL_LB_TO_MJ_KG if unit=='kcal/lb' else .004184
        rows.append(dict(stage=key,age_start_days=age0,age_end_days=age1,
            CP_low_kg_per_kg=cp0/100.,CP_high_kg_per_kg=cp1/100.,
            ME_low_MJ_per_kg=me0*factor,ME_high_MJ_per_kg=me1*factor,
            source_CP_low_pct=cp0,source_CP_high_pct=cp1,
            source_ME_low=me0,source_ME_high=me1,source_ME_unit=unit,
            source_url=source,source_locator=locator,age_extension=extension))
    for key,a,b,cp in [('commercial_growout_starter',0,21,23),('commercial_growout_grower',21,42,20),('commercial_growout_finisher',42,56,18)]:
        add(key,a,b,cp,cp,3200,3200,FAO_URL,'PDF67/printed61 Table1; NRC1994 adapted','kcal/kg')
    add('commercial_growout_older_transfer',56,math.inf,18,18,3200,3200,FAO_URL,
        'PDF67/printed61 Table1 6-8week finisher retained after8weeks; explicit age extension','kcal/kg',True)
    for key,a,b,cp0,cp1,me0,me1 in [
        ('egg_pullet_starter',0,42,20,22,1290,1315),
        ('egg_pullet_grower',42,98,16,18,1290,1315),
        ('egg_pullet_developer',98,140,14,16,1250,1290),
        ('egg_pullet_older_transfer',140,math.inf,14,16,1250,1290),
        ('dual_pullet_starter',0,28,18,19,1275,1300),
        ('dual_pullet_grower',28,84,17,18,1275,1300),
        ('dual_pullet_developer',84,154,15,16,1260,1280),
        ('dual_pullet_older_transfer',154,math.inf,15,16,1260,1280),
        ('dual_growout_starter',0,28,20,23,1350,1385),
        ('dual_growout_grower',28,56,19,20,1385,1405),
        ('dual_growout_finisher',56,math.inf,15,18,1425,1450),
        ('egg_laying',0,math.inf,15,19,1290,1315),
        ('egg_breeding',0,math.inf,14,18,1290,1315),
        ('dual_laying',0,math.inf,14,16,1225,1300),
        ('dual_breeding',0,math.inf,14,16,1290,1300)]:
        add(key,a,b,cp0,cp1,me0,me1,MAINE_URL,'Table1; '+key,
            extension='older_transfer' in key)
    return pd.DataFrame(rows)


def _family(system,role):
    if role=='growout':return 'commercial_growout' if system=='broilers' else 'dual_growout'
    if role=='replacement':return 'egg_pullet' if system=='layers' else 'dual_pullet'
    if role=='laying_female':return 'egg_laying' if system=='layers' else 'dual_laying'
    if role in ['breeding_female','breeding_male']:return 'egg_breeding' if system=='layers' else 'dual_breeding'
    raise ValueError('Unrecognized physical nutrition role: '+str(role))


def stage_protein_budget(profile,*,scenario='midpoint'):
    """Audit every stage and return a whole-flock source-reference CP budget.

    Age intervals are actual occupied ages from the physical trajectory, not
    guessed from body mass or feed availability. A daily integration cell that
    crosses a source phase boundary is split by occupied time; the pre-existing
    within-cell ME quadrature is preserved exactly. Immature birds remain on
    the last developer reference until their actual first-lay age, flagged as
    a source-age transfer. Male replacements/mature males use the respective
    breeding-strain reference ration and are explicitly flagged transfers.
    """
    if scenario not in SCENARIOS:raise ValueError('Unknown predeclared stage-CP scenario')
    required={'nutrition_role','age_start_days','age_end_days'}
    if not required<=set(profile):raise ValueError('Explicit physical stage roles and occupied age intervals are required')
    b=poultry_energy_budget(profile);p=b['cohorts'];catalog=reference_ration_catalog();rows=[]
    families={family:list(catalog[catalog.stage.str.startswith(family+'_') | catalog.stage.eq(family)].itertuples(index=False))
        for family in ['commercial_growout','dual_growout','egg_pullet','dual_pullet','egg_laying','dual_laying','egg_breeding','dual_breeding']}
    for pos,r in enumerate(p.itertuples(index=False)):
        juvenile=r.cohort_class not in ['adult','laying']
        if juvenile != (r.nutrition_role in ['replacement','growout']):raise ValueError('Physical cohort and nutrition role differ')
        if r.cohort_class=='laying' and r.nutrition_role not in ['laying_female','breeding_female']:raise ValueError('Laying cohort requires female laying/breeding role')
        if r.cohort_class=='adult' and r.nutrition_role!='breeding_male':raise ValueError('Adult non-laying cohort requires explicit breeding-male transfer')
        family=_family(r.system,r.nutrition_role)
        choices=families[family]
        if juvenile:
            a=float(r.age_start_days);z=float(r.age_end_days)
            if not np.isfinite([a,z]).all() or a<0 or z<=a:raise ValueError('Invalid occupied physical age interval')
            shares=[(ref,max(0.,min(z,ref.age_end_days)-max(a,ref.age_start_days))/(z-a)) for ref in choices]
        else:shares=[(choices[0],1.)]
        if not np.isclose(sum(w for _,w in shares),1.,rtol=0.,atol=1e-12):raise ValueError('Physical stage not fully covered by the reference catalog')
        for ref,w in shares:
            if w<=0:continue
            ratios=dict(low_ratio=ref.CP_low_kg_per_kg/ref.ME_high_MJ_per_kg,
                midpoint=(ref.CP_low_kg_per_kg+ref.CP_high_kg_per_kg)/(ref.ME_low_MJ_per_kg+ref.ME_high_MJ_per_kg),
                high_ratio=ref.CP_high_kg_per_kg/ref.ME_low_MJ_per_kg)
            energy=float(r.total_ME_MJ)*w
            row=dict(physical_row=pos,system=r.system,cohort_class=r.cohort_class,
                nutrition_role=r.nutrition_role,stage=ref.stage,age_start_days=r.age_start_days,
                age_end_days=r.age_end_days,occupied_interval_fraction=w,
                animal_days=float(r.animal_days)*w,physical_ME_MJ=energy,
                reference_CP_per_ME_kg_MJ=ratios[scenario],reference_CP_kg=energy*ratios[scenario],
                scenario=scenario,age_extension=bool(ref.age_extension),
                male_or_mixed_sex_transfer=r.nutrition_role in ['replacement','breeding_male'],
                source_url=ref.source_url,source_locator=ref.source_locator,
                physical_source_id=r.source_id,policy=POLICY)
            for s,ratio in ratios.items():row['reference_CP_kg_'+s]=energy*ratio
            for key in ['M49_Country_Code','LPS']: 
                if hasattr(r,key):row[key]=getattr(r,key)
            rows.append(row)
    audit=pd.DataFrame(rows)
    if not np.isclose(audit.physical_ME_MJ.sum(),b['metabolizable_energy_MJ'],rtol=2e-12,atol=1e-6):raise ValueError('Stage allocation lost physical energy')
    return dict(reference_CP_kg=float(audit.reference_CP_kg.sum()),physical_ME_MJ=b['metabolizable_energy_MJ'],
        animal_days=b['animal_days'],stages=audit,scenario=scenario,policy=POLICY,
        coverage='whole_flock',publishable=False,complete_amino_acid_certification=False)


def allocate_stage_protein_budget(profiles,components,physical_me,*,scenario='midpoint'):
    """Allocate whole systems once and verify the existing whole-account ME.

    Product bookkeeping shares must partition every country/system. An account
    receives a replacement CP screen only if the sum of ALL its physical stage
    energy equals its independently supplied whole-group ME reference. Missing
    countries do not get a fabricated CP ledger or an implicit zero screen.
    """
    keys=['M49_Country_Code','group'];system_keys=['M49_Country_Code','LPS']
    required={'M49_Country_Code','group','system','allocation_fraction'}
    if not required<=set(components) or not set(system_keys)<=set(profiles):raise ValueError('Complete physical system/account partition is required')
    c=components[list(required)].rename(columns={'system':'LPS'}).copy()
    if c.duplicated(keys+['LPS']).any():raise ValueError('Repeated system/account allocation')
    values=c.allocation_fraction.to_numpy(float)
    if not np.isfinite(values).all() or (values<0).any():raise ValueError('Invalid disjoint physical allocation fractions')
    sums=c.groupby(system_keys).allocation_fraction.sum()
    if not np.allclose(sums,1.,rtol=0.,atol=1e-12):raise ValueError('Every physical system must be allocated exactly once')
    pkeys=pd.MultiIndex.from_frame(profiles[system_keys].drop_duplicates())
    ckeys=pd.MultiIndex.from_frame(c[system_keys].drop_duplicates())
    if set(pkeys)!=set(ckeys):raise ValueError('Stage profiles and system partitions have different physical coverage')
    r=stage_protein_budget(profiles,scenario=scenario);stages=r['stages']
    totals=stages.groupby(system_keys,as_index=False)[['physical_ME_MJ','reference_CP_kg']].sum()
    a=c.merge(totals,on=system_keys,how='left',validate='many_to_one')
    a[['physical_ME_MJ','reference_CP_kg']]=a[['physical_ME_MJ','reference_CP_kg']].mul(a.allocation_fraction,axis=0)
    ledger=a.groupby(keys,as_index=False)[['physical_ME_MJ','reference_CP_kg']].sum()
    if physical_me.duplicated(keys).any():raise ValueError('Duplicate physical account ME')
    check=ledger.merge(physical_me[keys+['lower_MJ','coverage']],on=keys,how='left',validate='one_to_one')
    if not check.coverage.eq('whole_group').all():raise ValueError('Stage CP requires matching complete whole-group ME coverage')
    if not np.allclose(check.physical_ME_MJ,check.lower_MJ,rtol=2e-11,atol=1e-4):raise ValueError('Stage energy differs from the independent whole-group ME ledger')
    ledger['coverage']='whole_group_reference_ration_transfer';ledger['scenario']=scenario
    ledger['source_id']=POLICY+';'+scenario
    ledger['publishable']=False;ledger['complete_amino_acid_certification']=False
    return dict(ledger=ledger,stages=stages,components=a,policy=POLICY,scenario=scenario)


def read_stage_reference_bundle(directory,physical_me,*,scenario='midpoint'):
    """Recompute CP from pinned physical cohorts; never trust external CP cells.

    This API is deliberately diagnostic. The archived primary source version,
    current scientific helper, profile and allocation bytes are verified before
    recomputing every CP bound. Existing release nutrition gates are unchanged.
    """
    d=Path(directory);proof_path=d/'provenance.json';proof=json.loads(proof_path.read_text())
    if proof.get('policy')!=POLICY or proof.get('no_feed_supply_inputs') is not True or proof.get('publishable') is not False:
        raise ValueError('Unsupported stage reference proof policy')
    def verify(record):
        p=Path(record['path'])
        if hashlib.sha256(p.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Pinned stage source bytes changed: '+str(p))
        return p
    verified={'proof':proof_path}
    for key,sha in SOURCE_SNAPSHOTS.items():
        record=proof['inputs'][key]
        if record['sha256']!=sha:raise ValueError('Unexpected primary stage-ration source snapshot')
        verified[key]=verify(record)
    code=proof['inputs']['stage_helper']
    if code['sha256']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():raise ValueError('Stage helper changed since source-budget proof')
    for name in ['cohort_energy_and_animal_days.csv','system_account_window_components.csv']:
        p=verify(proof['outputs'][name])
        if p.resolve()!=(d/name).resolve():raise ValueError('Stage proof points outside its selected physical bundle')
        verified[name]=p
    result=allocate_stage_protein_budget(pd.read_csv(verified['cohort_energy_and_animal_days.csv']),
        pd.read_csv(verified['system_account_window_components.csv']),physical_me,scenario=scenario)
    result['verified_inputs']=verified
    return result
