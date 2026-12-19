"""Verified pasture/feed input contract shared by preprocessing and the main model.

No inferred total intake, blanket country filling, or residue-to-grain conversion
is admitted by this interface. Original workbooks remain diagnostic sources.
"""
from pathlib import Path
import json
import math
from types import SimpleNamespace
import numpy as np
import pandas as pd
from pasture_luc_accounts import VERSION, normalize_m49, number, input_fingerprint
from feed_product_accounts import parameter_value, intensity_multiplier
from forage_origin_accounting import POLICY as FORAGE_ORIGIN_POLICY, forage_pool_origins, add_forage_origin_expressions

SCHEMAS = {
 'intake.csv':['M49_Country_Code','livestock_commodity','annual_dmi_kg_per_head','stock_basis','reference_year','source_id','herd_account_id','activity_type'],
 'feed_sources.csv':['M49_Country_Code','livestock_commodity','source_kind','source_item','dm_share','reference_year','source_id'],
 'commodity_feed.csv':['M49_Country_Code','livestock_commodity','feed_commodity','dm_share','dm_fraction','reference_year','source_id'],
 'pasture_yield.csv':['M49_Country_Code','yield_value_kg_DM_ha','yield_basis','utilization_fraction','reference_year','source_id'],
 'land.csv':['M49_Country_Code','year','cropland_ha','grassland_ha','forest_ha','grassland_definition','source_id'],
 'afforestation.csv':['M49_Country_Code','source_class','eligible_area_ha','scenario','source_id','exclusions'],
 'nonmarket_supply.csv':['M49_Country_Code','source_kind','source_item','parent_commodity','available_dm_kg_per_t_output','exogenous_available_dm_kg','other_uses_dm_kg','yield_kg_DM_ha','reference_year','source_id'],
}
EXTERNAL_BOUNDARIES = {
    'external_supplement': 'industrial_supply_fixed_reference',
    'food_waste': 'recoverable_waste_excluding_existing_feed_and_processing',
    'nonpasture_grazing': 'outside_FAO_G_fixed_land_cover',
    'unrepresented_primary_feed': 'primary_leaf_outside_main_commodity_accounts',
}
NONMARKET_KINDS={'cultivated_forage','crop_residue','coproduct'} | set(EXTERNAL_BOUNDARIES)
KINDS={'pasture','commodity_feed'} | NONMARKET_KINDS
HISTORICAL_FIXED_KINDS={'external_supplement','food_waste'}


def validate_external_capacity(row, *, require_ready: bool = True) -> None:
    """Accept the historical policy only for the two user-specified streams."""
    if getattr(row,'capacity_basis',None)=='historical_fixed_reference' and row.source_kind not in HISTORICAL_FIXED_KINDS:
        raise ValueError('Historical supply policy is limited to supplements and food waste')
    competing=getattr(row,'competing_uses_status',None)
    if require_ready and pd.notna(competing) and competing!='resolved':
        raise ValueError('Feed material competing uses remain unresolved: '+str(row.source_item))
    if row.source_kind not in EXTERNAL_BOUNDARIES:return
    if getattr(row,'resource_boundary',None)!=EXTERNAL_BOUNDARIES[row.source_kind]:
        raise ValueError('Additional feed source requires its explicit resource boundary: '+row.source_kind)
    if str(row.parent_commodity).strip()!='__exogenous__':
        raise ValueError('Additional sources require a bounded external supply')
    basis=getattr(row,'capacity_basis',None)
    if basis=='historical_fixed_reference':
        if row.source_kind not in HISTORICAL_FIXED_KINDS:
            raise ValueError('Historical supply policy is limited to supplements and food waste')
        if getattr(row,'supply_policy',None)!='fixed_2020_quantity' or float(row.reference_year)!=2020:
            raise ValueError('Historical supply must retain the fixed 2020 policy')
        digest=str(getattr(row,'historical_source_sha256',''))
        if len(digest)!=64 or any(x not in '0123456789abcdef' for x in digest.lower()):
            raise ValueError('Historical supply requires a frozen source SHA256')
        frozen=number(getattr(row,'historical_reference_dm_kg',None),'historical reference DM')
        capacity=number(row.exogenous_available_dm_kg,'historical fixed capacity')
        if not math.isclose(frozen,capacity,rel_tol=1e-12,abs_tol=1e-6):
            raise ValueError('Historical supply quantity changed from its frozen reference')
        if number(row.available_dm_kg_per_t_output,'historical production coefficient')!=0 or number(row.other_uses_dm_kg,'historical competing uses')!=0:
            raise ValueError('Historical feed use is already net and cannot grow with output')
    elif basis not in {'independent_source_quantity','documented_upper_bound'}:
        raise ValueError('Additional source capacity needs a source or an authorized historical policy')
    if require_ready and row.source_kind=='unrepresented_primary_feed' and getattr(row,'resource_land_status',None) not in {
            'source_area_reserved_in_CGF_accounts','included_in_crop_production_area',
            'outside_model_domain_with_origin_land_account'}:
        raise ValueError('Unrepresented primary feed requires an explicit origin-land account')


def _read(path, required):
    if not path.exists():raise ValueError(f'Missing verified input {path}')
    df=pd.read_csv(path,dtype={'M49_Country_Code':str},keep_default_na=True)
    missing=set(required)-set(df)
    if missing:raise ValueError(f'{path.name} missing columns {sorted(missing)}')
    if not df.empty:df['M49_Country_Code']=df.M49_Country_Code.map(normalize_m49)
    if not df.empty and df.source_id.fillna('').str.strip().eq('').any():
        raise ValueError(f'{path.name}: every active record needs a traceable source_id')
    return df


def _finite(df, cols, label, *, positive=False):
    for c in cols:
        vals=pd.to_numeric(df[c],errors='coerce')
        if (~np.isfinite(vals) | (vals<=0 if positive else vals<0)).any():
            raise ValueError(f'{label}: invalid or missing {c}')
        df[c]=vals


def _unique(df,keys,label):
    if df.duplicated(keys).any():raise ValueError(f'{label}: duplicate keys {keys}')


def resolve_processing_supply(supply):
    """Bind coproduct coefficients to their actual processing denominator.

    A fixed, sourced processing share is a declared reference scenario. It is
    counted once per parent/route even when that route has several coproducts;
    mutually exclusive routes must together use at most all parent output.
    """
    out=supply.copy()
    out['effective_kg_dm_per_t_parent_output']=pd.to_numeric(
        out.available_dm_kg_per_t_output,errors='coerce')
    routes={}
    for idx,row in out[out.source_kind.eq('coproduct')].iterrows():
        parent=str(row.parent_commodity).strip()
        basis=str(row.get('coefficient_basis','')).strip()
        if parent=='__exogenous__':
            if number(row.available_dm_kg_per_t_output,'exogenous coproduct coefficient')!=0:
                raise ValueError('Exogenous coproduct pool cannot also generate output-linked supply')
            continue
        if basis=='parent_output':
            if pd.isna(row.get('availability_basis_note')) or not str(row.get('availability_basis_note','')).strip():
                raise ValueError('Parent-output coproduct coefficient needs its reconciled processing/uses basis')
            continue
        if basis!='processed_input':
            raise ValueError('Coproduct coefficient_basis must be processed_input or documented parent_output')
        share=number(row.get('processing_share_of_parent_output'),'processing share')
        if share>1:raise ValueError('Processing share exceeds parent output')
        for field in ['processing_route','processing_share_source','availability_basis_note']:
            if pd.isna(row.get(field)) or not str(row.get(field,'')).strip():
                raise ValueError('Processed-input coproduct supply requires '+field)
        key=(row.M49_Country_Code,parent,str(row.processing_route))
        if key in routes and not np.isclose(routes[key],share,atol=1e-12,rtol=0):
            raise ValueError('Coproducts of the same processing route have conflicting throughput shares')
        routes[key]=share
        out.at[idx,'effective_kg_dm_per_t_parent_output']=number(
            row.available_dm_kg_per_t_output,'processed-input coproduct yield')*share
    totals={}
    for (country,parent,route),share in routes.items():
        totals[country,parent]=totals.get((country,parent),0.)+share
    if any(value>1+1e-12 for value in totals.values()):
        raise ValueError('Mutually exclusive processing routes exceed available parent output')
    return out


def load_bundle(directory, *, countries=None, scenario='BASE', require_ready=True, require_afforestation=True,
                future_recipe_policy='provided'):
    if future_recipe_policy not in {'provided', 'historical_reference'}:
        raise ValueError('Unsupported future feed recipe policy: '+str(future_recipe_policy))
    root=Path(directory)
    meta_path=root/'manifest.json'
    if not meta_path.exists():raise ValueError(f'Verified pasture/feed manifest is missing: {meta_path}')
    manifest=json.loads(meta_path.read_text(encoding='utf-8-sig'))
    if manifest.get('schema_version')!=VERSION or manifest.get('reference_year')!=2020:
        raise ValueError('Incompatible pasture/feed input schema or reference year')
    if require_ready and manifest.get('status')!='reviewed':
        raise ValueError(f'Pasture/feed inputs are not reviewed: {root}; see required_data_gaps.csv')
    frames={name:(pd.DataFrame(columns=cols) if name=='afforestation.csv' and not require_afforestation else _read(root/name,cols)) for name,cols in SCHEMAS.items()}
    other_table = manifest.get('other_natural_afforestation_table')
    if require_afforestation and other_table:
        other_path = root/other_table
        other = _read(other_path, SCHEMAS['afforestation.csv'])
        if other.empty or not other.source_class.eq('O').all():
            raise ValueError('afforestation_other.csv must contain other-natural-land eligibility')
        frames['afforestation.csv'] = pd.concat([frames['afforestation.csv'], other], ignore_index=True)
    dmi_reference = None
    if manifest.get('dmi_preparation'):
        from dmi_reference import load_reference
        dmi_reference = load_reference(root, require_complete=require_ready)
        frames['intake.csv'] = dmi_reference.intake.copy()
        wanted_codes = {normalize_m49(c) for c in (countries if countries is not None else
                        manifest.get('required_country_codes', frames['land.csv'].M49_Country_Code))}
        for name, frame in frames.items():
            frames[name] = frame.loc[frame.M49_Country_Code.isin(wanted_codes)].copy()
        active_pairs = set(zip(frames['intake.csv'].M49_Country_Code, frames['intake.csv'].livestock_commodity))
        # Source templates for inactive/unknown accounts are not extra feed demand.
        for name in ('feed_sources.csv', 'commodity_feed.csv'):
            frame = frames[name]
            frames[name] = frame.loc[[(c,l) in active_pairs for c,l in
                zip(frame.M49_Country_Code,frame.livestock_commodity)]].copy()
    inc=frames['intake.csv'];src=frames['feed_sources.csv'];comm=frames['commodity_feed.csv']
    y=frames['pasture_yield.csv'];land=frames['land.csv'];aff=frames['afforestation.csv'];sup=frames['nonmarket_supply.csv']
    # Source years must be explicit. A declared proxy is permitted only with provenance.
    for name,df in frames.items():
        if 'reference_year' in df and not df.empty:
            _finite(df,['reference_year'],name,positive=True)
            if (df.reference_year%1!=0).any():raise ValueError(f'{name}: noninteger source year')
            if (df.reference_year!=2020).any():
                if 'reference_note' not in df or df.loc[df.reference_year!=2020,'reference_note'].fillna('').str.strip().eq('').any():
                    raise ValueError(f'{name}: non-2020 reference requires an explicit reference_note')
    _unique(inc,['M49_Country_Code','livestock_commodity'],'intake')
    _unique(inc,['M49_Country_Code','herd_account_id'],'intake herd allocation')
    if dmi_reference is None:
        _finite(inc,['annual_dmi_kg_per_head'],'intake',positive=True)
        if not inc.stock_basis.eq('annual_mean_inventory').all():
            raise ValueError('Inventory-equivalent DMI needs the frozen product/stock ledger; slaughter counts cannot substitute')
    else:
        resident_basis='source_reviewed_resident_system_reaggregation_of_reported_species_total'
        if not inc.stock_basis.isin(['reported_inventory_equivalent','annual_mean_inventory',resident_basis]).all():
            raise ValueError('Unsupported prepared DMI stock basis')
        reaggregated=inc[inc.stock_basis.eq(resident_basis)]
        if not reaggregated.empty:
            # load_reference already validates each sourced secondary account
            # and its whole resident parent. Accept this basis only there.
            from resident_parent_activity import POLICY
            accounts=dmi_reference.accounts
            linked=accounts[accounts.resident_parent_policy.eq(POLICY)] if 'resident_parent_policy' in accounts else pd.DataFrame()
            parents=set(zip(linked.M49_Country_Code,linked.resident_parent_commodity)) if not linked.empty else set()
            if not set(zip(reaggregated.M49_Country_Code,reaggregated.livestock_commodity))<=parents:
                raise ValueError('Reaggregated stock basis lacks a validated resident parent account')
    if not set(inc.activity_type)<={'product','background'}:raise ValueError('Intake needs explicit product/background activity_type')
    if inc.herd_account_id.fillna('').eq('').any():raise ValueError('Intake needs disjoint herd account identifiers')
    _unique(src,['M49_Country_Code','livestock_commodity','source_kind','source_item'],'feed sources')
    _finite(src,['dm_share'],'feed sources')
    if not set(src.source_kind)<=KINDS:raise ValueError('Unresolved feed sources cannot be silently assigned to pasture or grain')
    shares=src.groupby(['M49_Country_Code','livestock_commodity']).dm_share.sum()
    if not np.allclose(shares,1,atol=1e-9,rtol=0):raise ValueError('Total feed-source DM shares must sum to one')
    pairs=set(zip(inc.M49_Country_Code,inc.livestock_commodity))
    if set(shares.index)!=pairs:raise ValueError('Intake and feed-source livestock coverage differ')
    _unique(comm,['M49_Country_Code','livestock_commodity','feed_commodity'],'commodity feed')
    _finite(comm,['dm_share'],'commodity feed');_finite(comm,['dm_fraction'],'commodity feed',positive=True)
    if (comm.dm_fraction>1).any():raise ValueError('Feed DM fraction exceeds one')
    grain=src[src.source_kind.eq('commodity_feed') & src.dm_share.gt(0)]
    mix=comm.groupby(['M49_Country_Code','livestock_commodity']).dm_share.sum()
    grain_pairs=set(zip(grain.M49_Country_Code,grain.livestock_commodity))
    if not grain_pairs<=set(mix.index):raise ValueError('Commodity-feed profile missing for positive commodity DM')
    if any(abs(mix.loc[k]-1)>1e-9 for k in grain_pairs):raise ValueError('Commodity-feed DM profile must sum to one')
    _unique(y,['M49_Country_Code'],'pasture yield')
    grazing=set(src.loc[src.source_kind.eq('pasture') & src.dm_share.gt(0),'M49_Country_Code'])
    effective=[]
    for row in y.itertuples():
        if row.M49_Country_Code not in grazing and (pd.isna(row.yield_value_kg_DM_ha) or pd.isna(row.utilization_fraction) and row.yield_basis=='gross_agb'):
            effective.append(np.nan);continue
        value=number(row.yield_value_kg_DM_ha,'pasture yield')
        if row.yield_basis=='gross_agb':
            u=number(row.utilization_fraction,'pasture utilization')
            if not 0<u<=1:raise ValueError('Gross AGB requires utilization in (0,1]')
            value*=u
        elif row.yield_basis=='effective_intake':
            if pd.notna(row.utilization_fraction) and float(row.utilization_fraction)!=1:
                raise ValueError('Effective intake yield must not receive a second utilization adjustment')
        else:raise ValueError('pasture yield_basis must be gross_agb or effective_intake')
        effective.append(value)
    y['pasture_yield_kg_per_ha']=effective
    grazing=set(src.loc[src.source_kind.eq('pasture') & src.dm_share.gt(0),'M49_Country_Code'])
    pos_y=set(y.loc[y.pasture_yield_kg_per_ha.gt(0),'M49_Country_Code'])
    if not grazing<=pos_y:raise ValueError('Positive pasture feeding lacks effective yield: '+str(sorted(grazing-pos_y)))
    _unique(land,['M49_Country_Code','year'],'land')
    _finite(land,['cropland_ha','grassland_ha','forest_ha'],'land')
    if not land.grassland_definition.eq('permanent_meadows_and_pastures').all():
        raise ValueError('Grassland must exclude temporary meadows already included in cropland')
    land=land[land.year.eq(2020)].copy();frames['land.csv']=land
    wanted={normalize_m49(c) for c in countries} if countries is not None else {normalize_m49(c) for c in manifest.get('required_country_codes',land.M49_Country_Code)}
    if not wanted:raise ValueError('A reviewed bundle must contain a nonempty national land reference')
    if not wanted<=set(land.M49_Country_Code):raise ValueError('Missing 2020 land accounts: '+str(sorted(wanted-set(land.M49_Country_Code))))
    _unique(aff,['M49_Country_Code','source_class','scenario'],'afforestation')
    if require_afforestation:_finite(aff,['eligible_area_ha'],'afforestation')
    if not set(aff.source_class)<= {'C','G','O'}:raise ValueError('Afforestation source_class must be C, G or O')
    if require_afforestation and not aff.empty and aff.exclusions.fillna('').str.strip().eq('').any():raise ValueError('Afforestation exclusions must be documented, including known-zero areas')
    # Exact scenario overrides All; no fallback to forest fractions.
    chosen=aff[aff.scenario.isin(['All',scenario])].copy()
    chosen['_priority']=chosen.scenario.eq(scenario).astype(int)
    chosen=chosen.sort_values('_priority').drop_duplicates(['M49_Country_Code','source_class'],keep='last')
    keys=set(zip(chosen.M49_Country_Code,chosen.source_class))
    sources = ('C','G','O') if other_table or 'O' in set(chosen.source_class) else ('C','G')
    if require_afforestation and {(c,k) for c in wanted for k in sources}-keys:
        raise ValueError('Missing source-specific afforestation eligibility for requested countries/scenario')
    land_by=land.set_index('M49_Country_Code')
    for row in chosen.itertuples():
        if require_afforestation and row.M49_Country_Code in wanted:
            col={'C':'cropland_ha','G':'grassland_ha','O':'other_land_ha'}[row.source_class]
            if row.eligible_area_ha>land_by.loc[row.M49_Country_Code,col]+1e-4:raise ValueError('Afforestation eligibility exceeds source stock')
    target_table = manifest.get('forest_target_afforestation_table')
    if require_afforestation and target_table:
        extra = _read(root/target_table, ['M49_Country_Code','source_class','reference_year',
            'additional_policy_cap_ha','comparable_cells','observed_additional_area_ha','source_id'])
        extra = extra.loc[extra.M49_Country_Code.isin(wanted)].copy()
        _unique(extra, ['M49_Country_Code','source_class'], 'forest target land')
        _finite(extra, ['additional_policy_cap_ha','comparable_cells'], 'forest target land')
        if (not extra.reference_year.eq(2020).all() or
                set(zip(extra.M49_Country_Code,extra.source_class)) != {(c,k) for c in wanted for k in sources}):
            raise ValueError('Forest-target screening must cover each requested 2020 country and source')
        observed = extra.observed_additional_area_ha
        if ((extra.comparable_cells.eq(0) & (observed.notna() | extra.additional_policy_cap_ha.ne(0))).any()
                or (extra.comparable_cells.gt(0) & (~np.isfinite(observed) | observed.lt(0))).any()):
            raise ValueError('Forest-target observations must distinguish no coverage from observed zero')
        chosen = chosen.merge(extra[['M49_Country_Code','source_class','additional_policy_cap_ha']],
                              on=['M49_Country_Code','source_class'], how='left',validate='one_to_one')
        for row in chosen.loc[chosen.M49_Country_Code.isin(wanted)].itertuples():
            col = {'C':'cropland_ha','G':'grassland_ha','O':'other_land_ha'}[row.source_class]
            if row.eligible_area_ha + row.additional_policy_cap_ha > land_by.loc[row.M49_Country_Code,col]+1e-4:
                raise ValueError(f'Forest-target eligibility exceeds {row.M49_Country_Code}/{row.source_class} stock')
    frames['afforestation.csv']=chosen.drop(columns='_priority')
    _unique(sup,['M49_Country_Code','source_kind','source_item','parent_commodity'],'nonmarket supply')
    if not set(sup.source_kind)<=NONMARKET_KINDS:raise ValueError('Invalid nonmarket source')
    active=src[src.dm_share.gt(0) & src.source_kind.isin(NONMARKET_KINDS)]
    needed=set(zip(active.M49_Country_Code,active.source_kind,active.source_item))
    present=set(zip(sup.M49_Country_Code,sup.source_kind,sup.source_item))
    if not needed<=present:raise ValueError('Missing nonmarket feed supply/yield records: '+str(sorted(needed-present)[:12]))
    for row in sup.itertuples():
        validate_external_capacity(row,require_ready=require_ready)
        if row.source_kind=='coproduct' and getattr(row,'credit_boundary',None)!='excludes_bioenergy_feed_credit':
            raise ValueError('Coproduct supply must explicitly exclude the bioenergy stream credited against commodity feed')
        if row.source_kind=='cultivated_forage':
            if str(row.parent_commodity).strip()!='__dedicated_forage__':
                raise ValueError('Cultivated forage already represented by a market commodity must use commodity_feed; do not add its area twice')
            if number(row.yield_kg_DM_ha,'cultivated forage yield')<=0:raise ValueError('Positive cultivated forage yield required')
            fraction=getattr(row,'domestic_feed_fraction',1.)
            if pd.notna(fraction) and not 0<=float(fraction)<=1:raise ValueError('Invalid domestic forage fraction')
            if pd.notna(fraction) and float(fraction)<1:
                for field in ('imports_dm_kg','exports_dm_kg'):
                    number(getattr(row,field,None),field)
                if not str(getattr(row,'trade_source_id','')).strip() or pd.isna(getattr(row,'trade_source_id',None)):
                    raise ValueError('Imported forage requires a trade source')
        else:
            for c in ['available_dm_kg_per_t_output','exogenous_available_dm_kg','other_uses_dm_kg']:number(getattr(row,c),c)
            if str(row.parent_commodity).strip()=='__exogenous__' and float(row.available_dm_kg_per_t_output)!=0:
                raise ValueError('Exogenous feed pool cannot have a production coefficient')
    frames['nonmarket_supply.csv']=resolve_processing_supply(sup)
    origin_path=root/'feed_origin_land.csv'
    if manifest.get('require_origin_land_account') and not origin_path.is_file():
        raise ValueError('Feed origin-land responsibilities are missing')
    if origin_path.is_file():
        from feed_origin_land import ORIGIN_COLUMNS,validate_origin_accounts
        origins=_read(origin_path,ORIGIN_COLUMNS)
        origins=origins[origins.M49_Country_Code.isin(wanted)].copy()
        validate_origin_accounts(origins,land)
        for row in origins[origins.account_policy.eq('existing_cover_per_DM')].itertuples(index=False):
            matched=sup[sup.M49_Country_Code.eq(row.M49_Country_Code)&sup.source_kind.eq(row.source_kind)&sup.source_item.eq(row.source_item)]
            if len(matched)!=1 or not np.isclose(float(matched.exogenous_available_dm_kg.iloc[0]),row.reference_capacity_dm_kg,rtol=1e-10,atol=.001):
                raise ValueError('Retained-cover reference differs from its shared feed resource capacity')
        if manifest.get('require_origin_land_account'):
            linked=set(zip(origins.M49_Country_Code,origins.source_kind,origins.source_item))
            needs={(c,k,p) for c,k,p in needed if k=='nonpasture_grazing'}
            if not needs<=linked:raise ValueError('Outside-G feeding lacks a retained-cover account')
        frames['feed_origin_land.csv']=origins
    from future_feed_recipe import load_future_recipe
    future_recipe=(load_future_recipe(root,frames) if future_recipe_policy=='provided' else None)
    return SimpleNamespace(root=root,manifest=manifest,frames=frames,fingerprint=input_fingerprint(root),
                           dmi_reference=dmi_reference,future_recipe=future_recipe)


def configure_paths(paths,cfg):
    mode=str(cfg.get('pasture_feed_input_mode','verified')).lower()
    if mode not in {'verified','legacy_diagnostic'}:raise ValueError('Invalid pasture_feed_input_mode')
    paths.pasture_feed_input_mode=mode
    paths.pasture_feed_bundle=cfg.get('pasture_feed_bundle')
    paths.dmi_reference_mode=cfg.get('dmi_reference_mode','prepared_2020')
    if mode == 'verified' and paths.dmi_reference_mode != 'prepared_2020':
        raise ValueError('Verified main-model runs require the prepared 2020 DMI ledger')
    return paths


def build_verified_stock(stock_df,universe,maps,paths,years,conversion_multiplier=None,*,
                         production_df=None,scenario_params=None,feed_efficiency=1.):
    """Convert total intake to five physically distinct source requirements.

    This endpoint model calibrates to 2020 and projects future requirements.
    Earlier compiled historical feed observations are not reestimated using a
    2020 intake coefficient, and therefore do not create new data requirements.
    """
    from S3_2_feed_demand import FeedDemandOutputs
    bundle=getattr(paths,'verified_pasture_bundle',None) or load_bundle(paths.pasture_feed_bundle,require_afforestation=False)
    if getattr(bundle, 'dmi_reference', None) is not None:
        return build_product_feed_outputs(bundle, stock_df, production_df, universe, years,
            scenario_params=scenario_params, conversion_multiplier=conversion_multiplier,
            feed_efficiency=feed_efficiency)
    inc=bundle.frames['intake.csv'].set_index(['M49_Country_Code','livestock_commodity'])
    src=bundle.frames['feed_sources.csv'];mix=bundle.frames['commodity_feed.csv']
    pasture=bundle.frames['pasture_yield.csv'].set_index('M49_Country_Code').pasture_yield_kg_per_ha.to_dict()
    data=stock_df.loc[stock_df.year.isin(years)&stock_df.year.ge(2020)].copy()
    raw=data['M49_Country_Code'] if 'M49_Country_Code' in data else data.country.map(lambda c:getattr(universe,'m49_by_country',{}).get(c,c))
    data['m49_code']=raw.map(normalize_m49)
    data['stock_head']=pd.to_numeric(data.stock_head,errors='coerce')
    if (~np.isfinite(data.stock_head) | data.stock_head.lt(0)).any():raise ValueError('Invalid livestock stock')
    data=data[data.year.isin(years)&data.stock_head.gt(0)]
    _unique(data,['m49_code','commodity','year'],'stock activities')
    stocks=[];crop=[];source_rows=[]
    for row in data.itertuples(index=False):
        code=row.m49_code;l=str(row.commodity);key=(code,l);year=int(row.year)
        if key not in inc.index:raise ValueError(f'Verified total intake missing for {key}; no silent stock deletion')
        ref=inc.loc[key];mult=parameter_value(conversion_multiplier,code,l,year) if year>2020 else 1.
        annual=float(ref.annual_dmi_kg_per_head);total=float(row.stock_head)*annual*mult
        shares=src[src.M49_Country_Code.eq(code)&src.livestock_commodity.eq(l)]
        amounts=shares.assign(dm_kg=shares.dm_share*total)
        industrial_dm=float(amounts.loc[amounts.source_kind.eq('external_supplement'),'dm_kg'].sum())
        modeled_dm=total-industrial_dm
        if year>2020:
            amounts=amounts.loc[~amounts.source_kind.eq('external_supplement')].copy()
        grass=float(amounts.loc[amounts.source_kind.eq('pasture'),'dm_kg'].sum())
        grain=float(amounts.loc[amounts.source_kind.eq('commodity_feed'),'dm_kg'].sum())
        p_y=pasture.get(code,np.nan)
        if year>2020:
            p_y *= (scenario_params or {}).get('pasture_yield_multiplier',{}).get((code,year),1.)
        if grass>0 and (not np.isfinite(p_y) or p_y<=0):raise ValueError(f'Missing effective pasture yield {code}')
        common=dict(country=code,m49_code=code,M49_Country_Code=code,iso3=getattr(row,'iso3',''),year=year,
                    commodity=l,livestock_commodity=l,species=l,stock_head=float(row.stock_head),
                    kg_dm_per_head=annual,feed_efficiency_multiplier=mult,dm_total_kg=total if year==2020 else modeled_dm,
                    simulated_feed_dm_kg=modeled_dm,
                    industrial_reference_dm_kg=industrial_dm if year==2020 else np.nan,
                    grass_dm_kg=grass,crop_dm_kg=grain,pasture_yield_kg_per_ha=p_y,
                    intake_source_id=ref.source_id,parameter_reference_year=int(ref.reference_year),
                    herd_account_id=ref.herd_account_id)
        stocks.append(common)
        for item in amounts.itertuples(index=False):
            source_rows.append(dict(country=code,livestock_commodity=l,year=year,source_kind=item.source_kind,
                                    source_item=item.source_item,dm_kg=float(item.dm_kg),dm_share=float(item.dm_share)))
        if grain>0:
            profile=mix[mix.M49_Country_Code.eq(code)&mix.livestock_commodity.eq(l)]
            for item in profile.itertuples(index=False):
                if item.feed_commodity not in universe.commodities:raise ValueError(f'Unknown commodity-feed item {item.feed_commodity}')
                dm=grain*float(item.dm_share)
                crop.append(dict(country=code,m49_code=code,M49_Country_Code=code,iso3=common['iso3'],year=year,
                                 livestock_commodity=l,feed_commodity=item.feed_commodity,commodity=item.feed_commodity,
                                 crop_dm_kg=dm,feed_t=dm/float(item.dm_fraction)/1000.,dm_fraction=float(item.dm_fraction),
                                 profile_reference_year=int(item.reference_year),profile_source_id=item.source_id))
    detail=pd.DataFrame(stocks)
    crop_detail=pd.DataFrame(crop,columns=['country','m49_code','M49_Country_Code','iso3','year','livestock_commodity','feed_commodity','commodity','crop_dm_kg','feed_t','dm_fraction','profile_reference_year','profile_source_id'])
    crop_agg=crop_detail.groupby(['M49_Country_Code','country','iso3','year','commodity'],as_index=False).feed_t.sum()
    if detail.empty:
        grass=pd.DataFrame(columns=['M49_Country_Code','country','iso3','year','grass_tdm','grass_area_need_ha'])
    else:
        grass=detail.groupby(['M49_Country_Code','country','iso3','year'],as_index=False).agg(grass_dm_kg=('grass_dm_kg','sum'),pasture_yield_kg_per_ha=('pasture_yield_kg_per_ha','first'))
        grass['grass_tdm']=grass.grass_dm_kg/1000.
        grass['grass_area_need_ha']=np.where(grass.grass_dm_kg.gt(0),grass.grass_dm_kg/grass.pasture_yield_kg_per_ha,0.)
    out=FeedDemandOutputs(crop_feed_demand=crop_agg,grass_requirement=grass,species_dm_detail=detail.copy(),
                          crop_feed_by_livestock=crop_detail,grass_by_livestock=detail)
    out.source_requirements=pd.DataFrame(source_rows)
    out.verified_bundle_fingerprint=bundle.fingerprint
    return out


def build_product_feed_outputs(bundle, stock, production, universe, years, *, scenario_params=None,
                               conversion_multiplier=None, feed_efficiency=1.):
    """Five-source partition of product DM, independent of stock availability."""
    from dmi_reference import evaluate_total_intake
    from S3_2_feed_demand import FeedDemandOutputs
    if production is None:
        raise ValueError('Prepared DMI requires synchronized production, not a stock-only call')
    scenario = dict(scenario_params or {})
    if conversion_multiplier is not None and 'dm_conversion_multiplier' not in scenario:
        scenario['dm_conversion_multiplier'] = conversion_multiplier
    detail = evaluate_total_intake(bundle.frames['intake.csv'], production, stock, years,
                                   scenario=scenario, feed_efficiency=feed_efficiency)
    recipe = getattr(bundle, 'future_recipe', None)
    if recipe is not None and recipe.target_year in years:
        future_detail = evaluate_total_intake(recipe.intake, production, stock, [recipe.target_year],
            scenario=scenario, feed_efficiency=feed_efficiency)
        detail = pd.concat([detail.loc[detail.year.ne(recipe.target_year)], future_detail], ignore_index=True)
    src = bundle.frames['feed_sources.csv']; mix = bundle.frames['commodity_feed.csv']
    pasture = bundle.frames['pasture_yield.csv'].set_index('M49_Country_Code').pasture_yield_kg_per_ha.to_dict()
    crops=[]; sources=[]; records=[]
    for row in detail.to_dict('records'):
        code=row['country']; l=row['livestock_commodity']; total=row['dm_total_kg']; year=row['year']
        recipe=getattr(bundle,'future_recipe',None)
        year_src=recipe.sources if recipe is not None and year==recipe.target_year else src
        year_mix=recipe.mix if recipe is not None and year==recipe.target_year else mix
        part=year_src[year_src.M49_Country_Code.eq(code)&year_src.livestock_commodity.eq(l)]
        if part.empty or not np.isclose(part.dm_share.sum(),1.,atol=1e-9,rtol=0):
            raise ValueError(f'Incomplete five-source feed partition: {code}/{l}')
        if not set(part.source_kind)<=KINDS:
            raise ValueError('Unresolved feed source cannot enter pasture demand')
        industrial_share=float(part.loc[part.source_kind.eq('external_supplement'),'dm_share'].sum())
        modeled_dm=total*(1-industrial_share)
        row['simulated_feed_dm_kg']=modeled_dm
        row['industrial_reference_dm_kg']=float(row['reference_total_dm_kg'])*industrial_share
        if year>2020:
            row['dm_total_kg']=modeled_dm
            row['feed_dm_kg_per_t_output']*=1-industrial_share
        grass=float(part.loc[part.source_kind.eq('pasture'),'dm_share'].sum())*total
        grain=float(part.loc[part.source_kind.eq('commodity_feed'),'dm_share'].sum())*total
        pulses_target=scenario.get('pulses_market_reclassification',{}).get((code,year)) if year>2020 else None
        pulses_dm=(float(part.loc[part.source_kind.eq('unrepresented_primary_feed')&
            part.source_item.eq('other_pulses'),'dm_share'].sum())*total if pulses_target else 0.)
        y=pasture.get(code,np.nan)
        if year>2020:
            y *= scenario.get('pasture_yield_multiplier',{}).get((code,year),1.)
        if grass>0 and (not np.isfinite(y) or y<=0):raise ValueError(f'Missing effective pasture yield {code}')
        iso=getattr(universe,'iso3_by_country',{}).get(code,'')
        row.update(m49_code=code,iso3=iso,species=l,grass_dm_kg=grass,crop_dm_kg=grain+pulses_dm,
                   pasture_yield_kg_per_ha=y,kg_dm_per_head=np.nan,
                   dmi_parameter_role='product_allocated_account_not_physiological_intake')
        records.append(row)
        for s in part.itertuples(index=False):
            if year>2020 and s.source_kind=='external_supplement':continue
            remap=pulses_target and s.source_kind=='unrepresented_primary_feed' and s.source_item=='other_pulses'
            sources.append(dict(country=code,livestock_commodity=l,year=year,
                source_kind='commodity_feed' if remap else s.source_kind,
                source_item=pulses_target[0] if remap else s.source_item,dm_share=s.dm_share,dm_kg=total*s.dm_share))
        if pulses_dm>0.:
            pulses_commodity,pulses_fraction=pulses_target
            crops.append(dict(country=code,M49_Country_Code=code,m49_code=code,iso3=iso,year=year,
                livestock_commodity=l,feed_commodity=pulses_commodity,commodity=pulses_commodity,
                crop_dm_kg=pulses_dm,feed_t=pulses_dm/pulses_fraction/1000.,dm_fraction=pulses_fraction,
                profile_reference_year=2020,profile_source_id='verified_feed_origin_compatibility'))
        if grain>0:
            profile=year_mix[year_mix.M49_Country_Code.eq(code)&year_mix.livestock_commodity.eq(l)]
            if profile.empty or not np.isclose(profile.dm_share.sum(),1.,atol=1e-9,rtol=0):
                raise ValueError(f'Missing commodity-feed profile {code}/{l}')
            for s in profile.itertuples(index=False):
                if s.feed_commodity not in universe.commodities:raise ValueError('Unknown feed commodity')
                fraction=float(s.dm_fraction)
                if not 0<fraction<=1:raise ValueError('Invalid feed dry-matter fraction')
                dm=grain*float(s.dm_share)
                crops.append(dict(country=code,M49_Country_Code=code,m49_code=code,iso3=iso,year=year,
                    livestock_commodity=l,feed_commodity=s.feed_commodity,commodity=s.feed_commodity,
                    crop_dm_kg=dm,feed_t=dm/fraction/1000.,dm_fraction=fraction,
                    profile_reference_year=int(s.reference_year),profile_source_id=s.source_id))
    detail=pd.DataFrame(records)
    crop=pd.DataFrame(crops,columns=['country','M49_Country_Code','m49_code','iso3','year',
        'livestock_commodity','feed_commodity','commodity','crop_dm_kg','feed_t','dm_fraction',
        'profile_reference_year','profile_source_id'])
    agg=crop.groupby(['M49_Country_Code','country','iso3','year','commodity'],as_index=False).feed_t.sum()
    if detail.empty:
        grass=pd.DataFrame(columns=['M49_Country_Code','country','iso3','year','grass_tdm','grass_area_need_ha'])
    else:
        grass=detail.groupby(['M49_Country_Code','country','iso3','year'],as_index=False).agg(
            grass_dm_kg=('grass_dm_kg','sum'),pasture_yield_kg_per_ha=('pasture_yield_kg_per_ha','first'))
        grass['grass_tdm']=grass.grass_dm_kg/1000.
        grass['grass_area_need_ha']=np.where(grass.grass_dm_kg.gt(0),grass.grass_dm_kg/grass.pasture_yield_kg_per_ha,0.)
    out=FeedDemandOutputs(crop_feed_demand=agg,grass_requirement=grass,
        species_dm_detail=detail.copy(),crop_feed_by_livestock=crop,grass_by_livestock=detail)
    out.source_requirements=pd.DataFrame(sources)
    out.verified_bundle_fingerprint=bundle.fingerprint
    return out


def source_requirements_contract(detail,production,bundle,*,years,base_year=2020,intake_multiplier=None,
                                 yield_multiplier=None,multiplier_basis='per_head',feed_efficiency=1.,region_by_country=None,
                                 nonpasture_yield_adjustments=None):
    """Nonmarket requirements per output plus independent zero-output herd terms.

Units: cultivated-forage coefficients ha/t output; residue/coproduct kg DM/t.
The common feed-efficiency parameter applies to FUTURE years exactly once.
"""
    if not math.isfinite(float(feed_efficiency)) or feed_efficiency<=0:raise ValueError('Invalid feed_efficiency')
    d=detail[detail.year.eq(base_year)].copy()
    src=bundle.frames['feed_sources.csv'];sup=resolve_processing_supply(bundle.frames['nonmarket_supply.csv'])
    recipe=getattr(bundle,'future_recipe',None)
    future_src=recipe.sources if recipe is not None else src
    future_totals = (recipe.intake.set_index(['M49_Country_Code','livestock_commodity']).reference_total_dm_kg.to_dict()
                     if recipe is not None else {})
    activity=bundle.frames['intake.csv'].set_index(['M49_Country_Code','livestock_commodity']).activity_type.to_dict()
    prod=production[production.year.eq(base_year)].copy()
    prod['country']=prod.country.map(normalize_m49)
    q=prod.groupby(['country','commodity']).production_t.sum().to_dict()
    # Rebind current animal DM to finite trade quantities. A previous recipe's
    # import percentage is not an observation for a newly calibrated recipe.
    forage_need={}
    for row in d.itertuples(index=False):
        country=normalize_m49(row.country)
        part=src[src.M49_Country_Code.eq(country)&src.livestock_commodity.eq(str(row.livestock_commodity))&src.source_kind.eq('cultivated_forage')]
        for item in part.itertuples(index=False):
            key=(country,item.source_item)
            forage_need[key]=forage_need.get(key,0.)+float(row.dm_total_kg)*float(item.dm_share)
    origin_pools,forage_origin_audit=forage_pool_origins(sup,forage_need)
    coeff={};background={};forage_base={};supply=[];import_coeff={};import_background={};forage_trade={};base_need={}
    industrial_reference=[]
    background_residue_by_herd={}
    full_forage_coeff={};full_forage_background={};regional_origin_pools={}
    for cap in sup[sup.source_kind.eq('cultivated_forage')].itertuples(index=False):
        r=(region_by_country or {}).get(cap.M49_Country_Code,cap.M49_Country_Code)
        if r!=cap.M49_Country_Code:raise ValueError('Verified forage origins require country-level solving')
        origin=origin_pools[cap.M49_Country_Code,cap.source_item]
        regional_origin_pools[r,cap.source_item]=origin
        forage_trade[r,cap.source_item]=dict(imports_kg=origin['imports_kg'],exports_ha=origin['exports_ha'])
    for row in d.itertuples(index=False):
        country=normalize_m49(row.country);l=str(row.livestock_commodity);r=(region_by_country or {}).get(country,country)
        q0=float(q.get((country,l),0.))
        if activity.get((country,l))=='product' and q0<=0:raise ValueError(f'Product activity lacks positive reference output: {country}/{l}')
        if activity.get((country,l))=='background' and q0>0:raise ValueError(f'Background herd overlaps reference product output: {country}/{l}')
        subset=src[src.M49_Country_Code.eq(country)&src.livestock_commodity.eq(l)&src.source_kind.isin(NONMARKET_KINDS)]
        future_subset=future_src[future_src.M49_Country_Code.eq(country)&future_src.livestock_commodity.eq(l)&future_src.source_kind.isin(NONMARKET_KINDS)]
        original=subset.groupby(['source_kind','source_item']).dm_share.sum().to_dict()
        future_shares=future_subset.groupby(['source_kind','source_item']).dm_share.sum().to_dict()
        for kind,pool in sorted(set(original)|set(future_shares)):
            base_dm=float(row.dm_total_kg)*float(original.get((kind,pool),0.))
            if base_dm>0:
                key=(country,kind,pool);base_need[key]=base_need.get(key,0.)+base_dm
            if kind=='external_supplement':
                industrial_reference.append(dict(country=country,livestock_commodity=l,
                    source_item=pool,reference_year=base_year,reference_dm_kg=base_dm,
                    simulation_scope='historical_reference_only'))
            capacity=sup[sup.M49_Country_Code.eq(country)&sup.source_kind.eq(kind)&sup.source_item.eq(pool)]
            if kind=='cultivated_forage':
                if len(capacity)!=1:raise ValueError('Dedicated forage needs one land-yield record per country/pool')
                cap=capacity.iloc[0]
                origin=origin_pools[country,pool]
                share=origin['domestic_feed_fraction']
                forage_base[r]=forage_base.get(r,0.)+base_dm*share/float(cap.yield_kg_DM_ha)
            for t in sorted(set([base_year]+list(years))):
                if t<base_year:continue
                if kind=='external_supplement' and t>base_year:continue
                dm=(float(future_totals[country,l])*float(future_shares.get((kind,pool),0.))
                    if recipe is not None and t==recipe.target_year else base_dm)
                eligible_future_pool=(recipe is not None and t==recipe.target_year
                                      and (kind,pool) in future_shares)
                if dm<=0 and not eligible_future_pool:continue
                value=dm*share/float(cap.yield_kg_DM_ha) if kind=='cultivated_forage' else dm
                imported=dm*(1-share) if kind=='cultivated_forage' else 0.
                if t==base_year:mult=1.
                elif q0>0:mult=intensity_multiplier(parameter_value(intake_multiplier,country,l,t),parameter_value(yield_multiplier,country,l,t),basis=multiplier_basis)/feed_efficiency
                else:mult=(parameter_value(intake_multiplier,country,l,t) if multiplier_basis=='per_head' else 1.)/feed_efficiency
                if q0>0:
                    if r!=country:raise ValueError('Verified nonmarket feed requires country-level solving')
                    k=(r,l,int(t),kind,pool);coeff[k]=coeff.get(k,0.)+value/q0*mult
                    if kind=='cultivated_forage':
                        import_coeff[k]=import_coeff.get(k,0.)+imported/q0*mult
                        full_forage_coeff[k]=full_forage_coeff.get(k,0.)+dm/q0*mult
                else:
                    k=(r,int(t),kind,pool);background[k]=background.get(k,0.)+value*mult
                    if kind=='crop_residue' and t>base_year:
                        background_residue_by_herd[r,l,int(t),pool]=value*mult
                    if kind=='cultivated_forage':
                        import_background[k]=import_background.get(k,0.)+imported*mult
                        full_forage_background[k]=full_forage_background.get(k,0.)+dm*mult
    for (r,pool),trade in forage_trade.items():
        forage_base[r]=forage_base.get(r,0.)+trade['exports_ha']
    for row in sup.itertuples(index=False):
        if row.source_kind in {'cultivated_forage','external_supplement'}:continue
        r=(region_by_country or {}).get(row.M49_Country_Code,row.M49_Country_Code)
        supply.append(dict(region=r,kind=row.source_kind,pool=row.source_item,parent_commodity=row.parent_commodity,
                           kg_dm_per_t=float(row.effective_kg_dm_per_t_parent_output),exogenous_kg=float(row.exogenous_available_dm_kg),
                           other_uses_kg=float(row.other_uses_dm_kg)))
    reference_audit=[];violations=[]
    for (country,kind,pool),need in base_need.items():
        records=sup[sup.M49_Country_Code.eq(country)&sup.source_kind.eq(kind)&sup.source_item.eq(pool)]
        if kind=='cultivated_forage':
            # Old schemas generate forage through land alone. New resource
            # ledgers additionally declare an independent reference-year cap.
            if 'capacity_basis' not in records or records.capacity_basis.isna().all():continue
        available=0.
        for row in records.itertuples(index=False):
            coef=float(row.effective_kg_dm_per_t_parent_output)
            if coef>0 and (country,row.parent_commodity) not in q:
                available=np.nan
                break # Legacy coefficient-only callers may supply livestock Q only.
            available+=float(row.exogenous_available_dm_kg)-float(row.other_uses_dm_kg)+coef*q.get((country,row.parent_commodity),0.)
        gap=max(0.,need-available)
        reference_audit.append(dict(country=country,kind=kind,pool=pool,required_dm_kg=need,available_dm_kg=available,shortfall_dm_kg=gap))
        if not np.isfinite(available) or gap>max(.001,1e-9*need):violations.append((country,kind,pool,gap))
    metadata=getattr(bundle,'manifest',{})
    if violations and metadata.get('status')=='reviewed' and metadata.get('require_base_resource_closure',False):
        raise ValueError('BASE nonmarket feed resource account does not close: '+str(violations[:12]))
    result=dict(coefficients=coeff,background=background,forage_base_ha=forage_base,supply=supply,
        background_residue_by_herd=background_residue_by_herd,
        industrial_reference_2020=industrial_reference,
        forage_import_coefficients=import_coeff,forage_import_background=import_background,forage_trade=forage_trade,
        years=sorted(set(int(t) for t in years)),
        reference_resource_audit=reference_audit,
        forage_trade_policy=FORAGE_ORIGIN_POLICY,forage_total_dm_coefficients=full_forage_coeff,
        forage_total_dm_background=full_forage_background,forage_origin_pools=regional_origin_pools,
        forage_origin_reference_audit=forage_origin_audit.to_dict('records'))
    if 'feed_origin_land.csv' in bundle.frames:
        from feed_origin_land import origin_contract
        result.update(origin_contract(bundle.frames['feed_origin_land.csv'],bundle.frames['land.csv']))
    # Explicit future productivity scenarios change DM capacity and the same
    # cover-per-DM coefficient together; no historical stock or DMI is changed.
    factors={};yield_audit=[]
    for entry in nonpasture_yield_adjustments or []:
        country=normalize_m49(entry['country']);year=int(entry['year']);factor=float(entry['factor'])
        source_id=str(entry['source_id']).strip();assumption=str(entry['assumption']).strip()
        if year!=float(entry['year']) or year<=base_year or year not in result['years']:
            raise ValueError('Forage productivity adjustment requires an active future year')
        if not math.isfinite(factor) or factor<=0 or not source_id or not assumption:
            raise ValueError('Forage productivity adjustment needs a positive factor and explicit provenance/assumption')
        key=(country,year)
        if key in factors:raise ValueError('Duplicate country-year forage productivity adjustment')
        records=[s for s in supply if s['region']==country and s['kind']=='nonpasture_grazing' and s['pool']=='outside_G_forage']
        links=[s for s in result.get('origin_cover_links',[]) if s['M49_Country_Code']==country and s['source_kind']=='nonpasture_grazing' and s['source_item']=='outside_G_forage']
        if len(records)!=1 or not links or records[0]['parent_commodity']!='__exogenous__' or records[0]['kg_dm_per_t']!=0 or records[0]['other_uses_kg']!=0 or records[0]['exogenous_kg']<=0:
            raise ValueError('Forage productivity adjustment needs one net independent outside-G pool with origin land')
        factors[key]=factor
        for link in links:
            yield_audit.append(dict(country=country,year=year,factor=factor,source_id=source_id,assumption=assumption,
                pool='outside_G_forage',land_class=link['land_class'],reference_capacity_dm_kg=records[0]['exogenous_kg'],
                future_capacity_dm_kg=records[0]['exogenous_kg']*factor,reference_area_per_kg_DM=link['area_per_kg_DM'],
                future_area_per_kg_DM=link['area_per_kg_DM']/factor,reference_cover_ha=link['area_ha']))
    result['nonpasture_yield_multipliers']=factors
    result['nonpasture_yield_scenario_audit']=yield_audit
    return result


def nonmarket_expressions(model,qs,contract,*,qty_scale=1.,land_scale=1.,base_year=2020):
    """Supply limits for residues/coproducts; forage stays in the joint C budget."""
    import gurobipy as gp
    expressions={}
    aliases=contract.get('nonmarket_quality_aliases',{})
    contract['constant_resource_audit']=[]
    row_units=contract['solver_resource_row_units_tdm']={}
    original_reference_tdm={(row['country'],row['kind'],row['pool']):float(row['required_dm_kg'])/1000.
                            for row in contract.get('reference_resource_audit',[])}
    reference_tdm={}
    for row in contract.get('reference_resource_audit',[]):
        r,kind,pool=row['country'],row['kind'],row['pool']
        key=(r,kind,aliases.get((r,kind,pool),pool))
        reference_tdm[key]=reference_tdm.get(key,0.)+float(row['required_dm_kg'])/1000.
    for (r,l,t,kind,pool),coef in contract.get('coefficients',{}).items():
        if t<=base_year:continue
        if kind=='coproduct' and contract.get('coproduct_policy')=='static_reference_shares':continue
        key=(r,t,kind,pool)
        if (r,l,t) not in qs:raise ValueError(f'Nonmarket feed livestock decision missing: {(r,l,t)}')
        expressions[key]=expressions.get(key,gp.LinExpr(0.))+float(coef)*qty_scale*qs[r,l,t]
    for key,value in contract.get('background',{}).items():
        if key[2]=='coproduct' and contract.get('coproduct_policy')=='static_reference_shares':continue
        if key[1]>base_year:expressions[key]=expressions.get(key,gp.LinExpr(0.))+float(value)
    expressions.update(contract.get('coproduct_feed_expressions',{}))
    expressions.update(contract.get('allocated_nonmarket_feed_expressions',{}))
    for key in contract.get('energy_withdrawals_kg',{}):
        if key[1]>base_year:expressions.setdefault(key,gp.LinExpr(0.))
    # Recipe quality shares stay fixed. Only origins explicitly validated as
    # the same existing nutrient proxy may meet their combined requirement.
    # Supply records retain their own future factor and prior export debit.
    raw_expressions=expressions
    expressions={};energy={}
    for (r,t,kind,pool),need in raw_expressions.items():
        key=(r,t,kind,aliases.get((r,kind,pool),pool))
        expressions[key]=expressions.get(key,gp.LinExpr(0.))+need
    for (r,t,kind,pool),amount in contract.get('energy_withdrawals_kg',{}).items():
        key=(r,t,kind,aliases.get((r,kind,pool),pool))
        energy[key]=energy.get(key,0.)+float(amount)
    forage={};constraints={}
    grazing_areas=contract['grazing_pasture_area_addition']={}
    grazing_state=contract['grazing_origin_state']={}
    kg_scale=qty_scale*1000.
    for (r,t),pasture_yield in contract.get('flexible_grazing_origins',{}).items():
        key=(r,t,'nonpasture_grazing','outside_G_forage')
        need=expressions[key]
        replacement=model.addVar(lb=0.,name=f'grazing_pasture_replacement[{r},{t}]')
        constraints[r,t,'grazing_origin','replacement']=model.addConstr(
            replacement<=need/kg_scale,name=f'grazing_replacement_not_above_feed[{r},{t}]')
        used=need-replacement*kg_scale
        expressions[key]=used
        grazing_areas[r,t]=replacement*kg_scale/pasture_yield/land_scale
        grazing_state[r,t]=dict(original_need_kg=need,outside_used_kg=used,
            replacement_tdm_scaled=replacement,pasture_yield_kg_per_ha=pasture_yield,
            quantity_scale=qty_scale,additional_pasture_ha=grazing_areas[r,t]*land_scale)
    flexible_origin=contract.get('forage_trade_policy')==FORAGE_ORIGIN_POLICY
    imported={}
    for (r,l,t,kind,pool),coef in contract.get('forage_import_coefficients',{}).items():
        if t>base_year and not flexible_origin:imported[r,t,pool]=imported.get((r,t,pool),gp.LinExpr(0.))+float(coef)*qty_scale*qs[r,l,t]
    for (r,t,kind,pool),amount in contract.get('forage_import_background',{}).items():
        if t>base_year and not flexible_origin:imported[r,t,pool]=imported.get((r,t,pool),gp.LinExpr(0.))+float(amount)
    for (r,t,pool),need in imported.items():
        trade=contract['forage_trade'][r,pool]
        constraints[r,t,'forage_import',pool]=model.addConstr(need<=trade['imports_kg'],name=f'forage_import_available[{r},{t},{pool}]')
    for (r,pool),trade in contract.get('forage_trade',{}).items():
        for t in contract.get('years',[]):
            if t>base_year:
                factor=contract.get('cultivated_forage_yield_factors',{}).get((r,t),1.)
                forage[r,t]=forage.get((r,t),gp.LinExpr(0.))+trade['exports_ha']/factor/land_scale
    origin_areas={}
    if flexible_origin:
        origin_areas,origin_constraints=add_forage_origin_expressions(model,qs,contract,qty_scale=qty_scale,land_scale=land_scale,base_year=base_year)
        constraints.update(origin_constraints)
        legacy_keys={key for key in expressions if key[2]=='cultivated_forage'}
        if legacy_keys!=set(origin_areas):raise ValueError('Forage origin quantities do not cover all land expressions')
        # Preserve the public nonmarket expression units (ha before land scale).
        for key,area in origin_areas.items():expressions[key]=area*land_scale
    # Producers with no local livestock still need a physical balance; their
    # exports cannot be an unbounded supply to importing feed consumers.
    for key in contract.get('processing_coproduct_availability',{}):
        expressions.setdefault(key,gp.LinExpr(0.))
    from joint_residue_resources import add_joint_residue_resources
    joint_rows,joint_keys=add_joint_residue_resources(model,qs,contract,expressions,qty_scale=qty_scale,
        original_reference_tdm=original_reference_tdm,reference_tdm=reference_tdm)
    constraints.update(joint_rows)
    for (r,t,kind,pool),need in expressions.items():
        if (r,t,kind,pool) in joint_keys:continue
        if kind=='cultivated_forage':
            if not flexible_origin:
                need=need/contract.get('cultivated_forage_yield_factors',{}).get((r,t),1.)
                expressions[r,t,kind,pool]=need
            forage[r,t]=forage.get((r,t),gp.LinExpr(0.))+need/land_scale
            continue
        records=[x for x in contract.get('supply',[]) if x['region']==r and x['kind']==kind
                 and aliases.get((r,kind,x['pool']),x['pool'])==pool]
        dynamic=contract.get('processing_coproduct_availability',{}).get((r,t,kind,pool))
        if not records and dynamic is None:raise ValueError(f'Missing nonmarket supply {r}/{kind}/{pool}')
        available=gp.LinExpr(0.)
        source_available={};source_other={}
        for s in records:
            supply_factor=contract.get('future_resource_supply_factors',{}).get((r,t,kind,s['pool']),1.)
            part=gp.LinExpr(supply_factor*s['exogenous_kg']-s['other_uses_kg'])
            if s['parent_commodity']!='__exogenous__' and s['kg_dm_per_t']>0:
                key=(r,s['parent_commodity'],t)
                if key not in qs:raise ValueError(f'Residue/coproduct parent output missing: {key}')
                part += supply_factor*s['kg_dm_per_t']*qty_scale*qs[key]
            available+=part
            source_available[s['pool']]=source_available.get(s['pool'],gp.LinExpr(0.))+part
            source_other[s['pool']]=source_other.get(s['pool'],0.)+s['other_uses_kg']
        if any(s['pool']!=pool for s in records):
            # Quality-equivalent FEED origins may substitute. A source's own
            # nonfeed use and dedicated energy removal may not migrate to a
            # different parent crop or to imported material.
            for original_pool,capacity in source_available.items():
                removed=float(contract.get('energy_withdrawals_kg',{}).get((r,t,kind,original_pool),0.))
                if source_other[original_pool]==0. and removed==0.:continue
                source_scale=min(qty_scale,max(1.,original_reference_tdm.get((r,kind,original_pool),0.),
                    abs(capacity.getConstant())/1000.,removed/1000.))
                source_name=f'feed_source_available[{r},{t},{kind},source_nonfeed:{original_pool}]'
                row_units[source_name]=source_scale
                constraints[r,t,kind,'source_nonfeed:'+original_pool]=model.addConstr(
                    removed/(1000.*source_scale)<=capacity/(1000.*source_scale),name=source_name)
        if dynamic is not None:
            available=dynamic
        if kind=='nonpasture_grazing' and pool=='outside_G_forage':
            available *= contract.get('nonpasture_yield_multipliers',{}).get((r,t),1.)
        extra=energy.get((r,t,kind,pool),0.)
        if need.size()==0 and available.size()==0:
            required=float(need.getConstant())+extra
            capacity=float(available.getConstant())
            gap=required-capacity
            roundoff=4*max(math.ulp(required),math.ulp(capacity))
            corrected=0.<gap<=roundoff
            contract['constant_resource_audit'].append(dict(region=r,year=t,kind=kind,pool=pool,
                required_dm_kg=required,available_dm_kg=capacity,raw_gap_dm_kg=gap,
                arithmetic_roundoff_bound_kg=roundoff,
                disposition='directly_verified_machine_roundoff' if corrected else 'unchanged_solver_row'))
            # A fully constant account has no decision to constrain. Preserve
            # its raw masses in the audit; do not emit a negative empty row for
            # a few floating-point ULPs. A physical shortage still enters the
            # model unchanged and must fail, irrespective of its small share.
            if corrected:continue
        # Scale large accounts up to the market quantity unit, keeping small
        # accounts near their own reference size. A uniform million-tonne unit
        # can hide a genuine shortage in a small pool. Audits and resource
        # prices explicitly convert these rows back to their original t DM.
        scale=min(qty_scale,max(1.,reference_tdm.get((r,kind,pool),0.),
                                abs(need.getConstant()+extra)/1000.,abs(available.getConstant())/1000.))
        family=('grazing_source_available' if (r,t) in grazing_state and kind=='nonpasture_grazing'
                else 'feed_source_available')
        name=f'{family}[{r},{t},{kind},{pool}]'
        row_units[name]=scale
        constraints[r,t,kind,pool]=model.addConstr((need+extra)/(1000.*scale)<=available/(1000.*scale),name=name)
    return forage,expressions,constraints


def attach_residue_energy(contract,handoff,*,reference_production=None):
    """Charge actual residue removal, not only the older feed-competition proxy.

Existing feed pools keep their calibrated shared-resource limit. A residue
with no feed recipe is an energy-only pool, bounded by the sourced sustainable
resource ledger; it must not be discarded or turned into an invented feed.
Where the parent crop is modeled, its availability follows actual production
relative to the reference quantity. An unmodeled parent retains the finite
external resource boundary already used by the bioenergy module.
"""
    out=dict(contract);withdrawals={};audit=[]
    supply=list(contract.get('supply',[]));out['supply']=supply
    if handoff is None or handoff.empty:
        out['energy_withdrawals_kg']=withdrawals
        return out,pd.DataFrame()
    required={'M49_Country_Code','year','parent_commodity','bioenergy_residue_removed_tdm'}
    if not required<=set(handoff):raise ValueError('Incomplete bioenergy residue-management handoff')
    for row in handoff.itertuples(index=False):
        amount=number(row.bioenergy_residue_removed_tdm,'bioenergy residue removal')*1000.
        if amount==0:continue
        r=normalize_m49(row.M49_Country_Code)
        category=str(getattr(row,'feedstock_category','crop_residue')).strip().lower()
        if any(token in category for token in ('forest','wood')):
            audit.append(dict(M49_Country_Code=r,year=int(row.year),parent_commodity=row.parent_commodity,
                source_pool='',energy_removal_kg_DM=amount,feed_pool_withdrawal_kg_DM=0.,
                status='forestry_resource_retained_in_bioenergy_balance'))
            continue
        pools={x['pool'] for x in contract.get('supply',[]) if x['region']==r and x['kind']=='crop_residue'
               and x['parent_commodity']==row.parent_commodity}
        if not pools:
            fields={'feedstock','sustainable_supply_tdm','competing_use_tdm','source'}
            if not fields<=set(handoff) or reference_production is None:
                raise ValueError(f'Residue energy needs one traceable feed/source pool or a sourced energy-only resource: {r}/{row.parent_commodity}')
            stock=number(row.sustainable_supply_tdm,'sustainable energy-only residue supply')*1000.
            competing=number(row.competing_use_tdm,'competing residue use')*1000.
            feedstock=str(row.feedstock).strip();source=str(row.source).strip()
            if not feedstock or not source or source.lower()=='nan':
                raise ValueError(f'Energy-only residue lacks feedstock/source identity: {r}/{row.parent_commodity}')
            reference=number(reference_production.get((r,row.parent_commodity),0.),'reference crop production')
            pool=f'energy_only:{feedstock}:{int(row.year)}'
            if any(s['region']==r and s['kind']=='crop_residue' and s['pool']==pool for s in supply):
                raise ValueError(f'Duplicate energy-only residue resource: {r}/{pool}')
            supply.append(dict(region=r,kind='crop_residue',pool=pool,
                parent_commodity=row.parent_commodity if reference>0. else '__exogenous__',
                kg_dm_per_t=(stock+competing)/reference if reference>0. else 0.,
                exogenous_kg=0. if reference>0. else stock+competing,
                other_uses_kg=competing,feed_eligible=False,source=source,
                resource_parent_commodity=row.parent_commodity,
                reference_parent_production_t=reference))
            key=(r,int(row.year),'crop_residue',pool)
            withdrawals[key]=amount
            audit.append(dict(M49_Country_Code=r,year=int(row.year),parent_commodity=row.parent_commodity,
                feedstock=feedstock,source_pool=pool,energy_removal_kg_DM=amount,feed_pool_withdrawal_kg_DM=0.,
                source=source,reference_sustainable_supply_kg_DM=stock,reference_competing_use_kg_DM=competing,
                reference_parent_production_t=reference,
                status='energy_only_linked_to_parent_output' if reference>0. else 'energy_only_sourced_external_boundary'))
            continue
        if len(pools)!=1:
            raise ValueError(f'Residue energy needs one traceable feed/source pool: {r}/{row.parent_commodity}; found {sorted(pools)}')
        pool=next(iter(pools));key=(r,int(row.year),'crop_residue',pool)
        withdrawals[key]=withdrawals.get(key,0.)+amount
        audit.append(dict(M49_Country_Code=r,year=int(row.year),parent_commodity=row.parent_commodity,
                          source_pool=pool,energy_removal_kg_DM=amount,feed_pool_withdrawal_kg_DM=amount,
                          status='joint_feed_energy_resource_constraint'))
    out['energy_withdrawals_kg']=withdrawals
    return out,pd.DataFrame(audit)
