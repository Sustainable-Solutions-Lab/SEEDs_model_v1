"""One dictionary-mapped FBS component ledger for food/feed/seed/nonfood uses.

The source workbook is immutable. Missing observations, absent element rows,
group-scope corrections and physical-account discrepancies remain distinguishable.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import json
from item_dictionary import ItemDictionary, key, VERSION

ELEMENTS = {'food':'food_t','feed':'feed_t','seed':'seed_t','processing':'processing_t',
    'losses':'losses_t','other uses (non-food)':'other_uses_t',
    'tourist consumption':'tourist_consumption_t','stock variation':'stock_variation_t',
    'residuals':'statistical_residual_t','domestic supply quantity':'domestic_supply_t',
    'production':'fbs_production_t','import quantity':'fbs_import_t','export quantity':'fbs_export_t'}
USES = ('food_t','feed_t','seed_t','processing_t','losses_t','other_uses_t','tourist_consumption_t')
SPLIT_PARENTS = {'Meat, Other-':'Meat, Other','Milk-':'Milk - Excluding Butter',
    'Bovine Meat-':'Bovine Meat','Poultry Meat-':'Poultry Meat',
    'Mutton & Goat Meat-':'Mutton & Goat Meat'}


def split_scope_factors(long, dictionary, production_lookup, *, production_scope_reference=None):
    """Do not allocate unrepresented parent production to represented children.

If parent production exceeds the production of mapped children, only the
covered fraction belongs to those children. Remaining parent quantity is an
explicit out-of-scope account, not disappearance or a new model commodity.
"""
    factors={};audit=[]
    if not production_lookup:return factors,pd.DataFrame()
    # A withdrawn source estimate remains unknown in the source table.  Its
    # *modelled production* is excluded only after validating the same proof
    # used by the solver; an arbitrary missing sibling must never become zero.
    exclusions={}
    if production_scope_reference is not None:
        from product_source_scope import validated_excluded_product_keys
        exclusions=validated_excluded_product_keys(production_scope_reference)
    aliases=dictionary.unique_aliases('demand')
    normalized=long.assign(item_key=long.item_raw.map(key),element_key=long.element.map(key))
    parents=normalized[normalized.element_key.eq('production')].set_index(['country','year','item_key']).value
    if parents.index.duplicated().any():raise ValueError('Duplicate FBS parent production account')
    for prefix,parent in SPLIT_PARENTS.items():
        children={alias:comm for alias,comm in aliases.items() if alias.startswith(key(prefix))}
        if not children:continue
        observed=normalized[normalized.item_key.isin(children)][['country','year']].drop_duplicates()
        for country,year in observed.itertuples(index=False):
            quantities={};excluded=[];unreviewed=[]
            for alias,comm in children.items():
                value=float(production_lookup.get((country,comm,int(year)),0.))
                proof=exclusions.get((country,comm)) if int(year)>=2020 else None
                if proof is not None:
                    if np.isfinite(value) and value!=0.:
                        raise ValueError(f'Reviewed excluded product has nonzero model production: {(country,comm,int(year))}')
                    if not (np.isnan(value) or value==0.):
                        raise ValueError(f'Invalid excluded product production: {(country,comm,int(year))}')
                    quantities[alias]=0.
                    excluded.append(dict(commodity=comm,observed_production_status='unknown_not_observed_zero',
                        source_production_t=None,modelled_scope_production_t=0.,
                        review_id=proof['product_scope_review_id'],source_id=proof['product_scope_source_id'],
                        source_locator=proof['product_scope_source_locator']))
                elif np.isnan(value):
                    # Preserve genuinely unidentified historical/reference
                    # scopes.  In particular a 2020 proof cannot rewrite 2015.
                    # The base-use gate rejects these NaN uses if requested.
                    quantities[alias]=np.nan;unreviewed.append(comm)
                elif not np.isfinite(value):
                    raise ValueError(f'Invalid nonfinite split-child production: {(country,comm,int(year))}')
                elif value<0.:
                    raise ValueError(f'Invalid negative split-child production: {(country,comm,int(year))}')
                else:
                    quantities[alias]=value
            child_total=sum(quantities.values());parent_q=parents.get((country,year,key(parent)),np.nan)
            scope_evidence=dict(reviewed_excluded_child_count=len(excluded),
                reviewed_excluded_children=json.dumps(excluded,ensure_ascii=False,sort_keys=True),
                unknown_excluded_child_production_t=np.nan if excluded else 0.,
                unreviewed_unknown_child_count=len(unreviewed),
                unreviewed_unknown_children=json.dumps(unreviewed,ensure_ascii=False),
                allocation_scope='modelled_production_excluding_reviewed_unknown_products' if excluded else 'mapped_children')
            if unreviewed:
                for alias in children:factors[country,int(year),alias]=np.nan
                audit.append(dict(country=country,year=year,parent=parent,parent_production_t=parent_q,
                    mapped_child_production_t=np.nan,coverage_factor=np.nan,
                    unrepresented_parent_production_t=np.nan,status='unreviewed_child_production_missing',
                    **scope_evidence))
                continue
            if pd.isna(parent_q) or parent_q<=0:
                audit.append(dict(country=country,year=year,parent=parent,parent_production_t=parent_q,
                    mapped_child_production_t=child_total,coverage_factor=np.nan,status='parent_production_missing',
                    **scope_evidence))
                continue
            coverage=min(child_total/float(parent_q),1.)
            for alias in children:factors[country,int(year),alias]=coverage
            audit.append(dict(country=country,year=year,parent=parent,parent_production_t=float(parent_q),
                mapped_child_production_t=child_total,coverage_factor=coverage,
                unrepresented_parent_production_t=max(float(parent_q)-child_total,0.),
                status='partial_parent_scope' if coverage<1.-1e-9 else 'covered_parent_scope',
                **scope_evidence))
    return factors,pd.DataFrame(audit)


def components_from_long(long, dictionary, *, production_lookup=None, countries=None, years=None,
                         secondary_long=None, production_scope_reference=None):
    """long columns: country,year,item_raw,element,value,unit (tonnes)."""
    d=long.copy();d['year']=pd.to_numeric(d.year,errors='raise').astype(int)
    if countries is not None:d=d[d.country.isin(countries)]
    if years is not None:d=d[d.year.isin(years)]
    d['element_key']=d.element.map(key)
    d=d[d.element_key.isin(ELEMENTS)].copy()
    units=d.unit.astype(str).str.strip().str.lower() if 'unit' in d else pd.Series('t',index=d.index)
    unit_factor=units.map({'t':1.,'tonnes':1.,'tonne':1.,'1000 t':1000.,'1000 tonnes':1000.})
    if unit_factor.isna().any():raise ValueError('FBS mass account has unsupported units: '+str(sorted(units[unit_factor.isna()].unique())))
    d['value']=pd.to_numeric(d.value,errors='coerce')*unit_factor
    d['item_key']=d.item_raw.map(key)
    mapping=dictionary.unique_aliases('demand')
    relevant=set(mapping)|{key(p) for p in SPLIT_PARENTS.values()}
    omitted=d[~d.item_key.isin(relevant)].copy()
    d=d[d.item_key.isin(relevant)].copy()
    keys=['country','year','item_key','element_key']
    # Exact source duplicates cannot create extra food. Conflicting repeats fail.
    d=d.drop_duplicates(keys+['value'])
    if d.duplicated(keys).any():raise ValueError('Conflicting duplicate FBS observations: '+str(d.loc[d.duplicated(keys,False),keys].head().to_dict('records')))
    d['source_id']='FBS_primary'
    if 'oilcrop_scope_version' in d:
        d.loc[d.oilcrop_scope_version.notna(),'source_id']='FBS_derived_other_oilcrops'
    if secondary_long is not None and not secondary_long.empty:
        second=secondary_long.copy()
        second['item_key']=second.item_raw.map(key);second['element_key']=second.element.map(key)
        second['value']=pd.to_numeric(second.value,errors='coerce')*second.unit.astype(str).str.strip().str.lower().map(
            {'t':1.,'1000 t':1000.,'tonnes':1.})
        second=second[second.item_key.isin(mapping)&second.element_key.isin(ELEMENTS)]
        second=second.drop_duplicates(keys+['value'])
        if second.duplicated(keys).any():raise ValueError('Conflicting secondary demand composition records')
        lookup=second.set_index(keys).value.to_dict()
        for index,row in d[d.value.isna()].iterrows():
            value=lookup.get(tuple(row[k] for k in keys),np.nan)
            if pd.notna(value):
                d.at[index,'value']=value;d.at[index,'source_id']='Demand_composition_amount_explicit_value'
    parent_ledger=d[d.item_key.isin({key(p) for p in SPLIT_PARENTS.values()})].copy()
    factors,split_audit=split_scope_factors(d,dictionary,production_lookup,
        production_scope_reference=production_scope_reference)
    d['commodity']=d.item_key.map(mapping)
    d=d[d.commodity.notna()].copy()
    d['raw_value_t']=d.value
    d['scope_factor']=[factors.get((r.country,int(r.year),r.item_key),1.) for r in d.itertuples()]
    # S0_37 v1 created split children from the entire aggregate. Correct only
    # those legacy derived children; v2 rows carry a verified scope marker.
    if 'split_scope_version' in d:
        d.loc[d.split_scope_version.eq(VERSION),'scope_factor']=1.
    d['value']*=d.scope_factor
    d['unallocated_parent_scope_t']=d.raw_value_t-d.value
    d['field']=d.element_key.map(ELEMENTS)
    idx=['country','commodity','year']
    totals=d.groupby(idx+['field']).value.sum(min_count=1).unstack('field')
    present=d.groupby(idx+['field']).size().unstack('field').fillna(0).gt(0)
    for field in ELEMENTS.values():
        if field not in totals:totals[field]=np.nan
        if field not in present:present[field]=False
        # Absence of an element in an otherwise observed FBS account is a
        # declared structural zero; a present blank remains unidentified.
        if field in USES:totals.loc[~present[field],field]=0.
        totals[field+'_reported']=present[field]
    totals=totals.reset_index()
    # Nonfood FBS elements may be individually unreported while their aggregate
    # remainder is identified. Keep those blanks and identify only the residual
    # block; food/feed/seed themselves never receive this inference.
    totals['component_status']=np.where(totals[list(USES)].isna().any(axis=1),'missing_reported_use','mapped')
    totals['account_version']=VERSION
    totals['nonseed_nonfood_t']=totals[['processing_t','losses_t','other_uses_t','tourist_consumption_t']].sum(axis=1,min_count=4)
    totals['use_total_t']=totals[list(USES)].sum(axis=1,min_count=len(USES))
    totals['use_minus_dsq_t']=totals.use_total_t-totals.domestic_supply_t
    totals['seed_source']=np.where(totals.seed_t_reported,'FBS_reported_seed','FBS_present_account_no_seed_element')
    totals.attrs.update(source_ledger=d,split_scope_audit=split_audit,unmapped_source_rows=omitted,
                        parent_ledger=parent_ledger)
    return totals


def reference_nonfood(row, *, bioenergy_t=0., supply_available_t=None):
    """Partition a source account once; never infer food=0 from a failed join."""
    if row is None:raise ValueError('Missing mapped FBS reference account')
    values={c:float(row[c]) for c in USES}
    if not all(np.isfinite(values[c]) and values[c]>=0 for c in ('food_t','feed_t','seed_t')):
        raise ValueError('Missing or negative reported FBS use: '+str(values))
    dsq=float(row.get('domestic_supply_t',np.nan))
    if not np.isfinite(dsq) and supply_available_t is not None:
        dsq=max(float(supply_available_t),0.)
    # A positive unclassified DSQ remainder stays explicit. Negative balance
    # residuals are statistical discrepancies, not negative physical uses.
    known=sum(v for v in values.values() if np.isfinite(v))
    if any(v<0 for v in values.values() if np.isfinite(v)):raise ValueError('Negative physical FBS use')
    unexplained=max(dsq-known,0.) if np.isfinite(dsq) else 0.
    nonfood=sum(values[c] for c in ('processing_t','losses_t','other_uses_t','tourist_consumption_t') if np.isfinite(values[c]))+unexplained
    if not np.isfinite(dsq) and any(not np.isfinite(v) for v in values.values()):
        raise ValueError('Nonfood uses and total domestic supply both unidentified')
    if bioenergy_t>nonfood+1e-6:raise ValueError('Bioenergy reference exceeds nonfood FBS allocation')
    return max(nonfood-bioenergy_t,0.),unexplained


def rebase_profile_history(profile, components, dictionary, population, *, base_year=2020, include_eat_only_accounts=False):
    """Replace historical food quantities, retaining explicit future diet targets.

    Diet scenario columns are explicit nutrient targets, not extra observations
    to be added to historical food. They remain separate from this base ledger.
    """
    from pasture_luc_accounts import normalize_m49
    out=profile.copy();out.columns=out.columns.astype(str).str.strip()
    for column in [c for c in out if c.startswith('Y') and c[1:].isdigit()]:
        out[column]=pd.to_numeric(out[column],errors='coerce').astype(float)
    aliases=dictionary.unique_aliases('nutrition')
    # Oilpalm already represents the residual after four explicit oilseeds.
    # The legacy profile's parent is an overlapping aggregate, not another
    # food account. Keep its removed values in the reconciliation audit.
    from oilcrop_accounts import FBS_PARENT, MODEL_ITEM, SOURCE_ITEM, residual_diet_targets
    positive=components[components.year.le(base_year)&components.food_t.gt(0)]
    audit=[]
    if key(SOURCE_ITEM) in aliases:
        # The historical market has no food profile row for some countries.
        # Only an explicit EAT scenario can introduce a future-only food account.
        food_countries=None if include_eat_only_accounts else positive.loc[positive.commodity.eq(MODEL_ITEM),'country']
        out, target_audit=residual_diet_targets(out,additional_countries=food_countries)
        audit.extend(target_audit)
        parent=out.Item.map(key).eq(key(FBS_PARENT))
        for row in out.loc[parent].itertuples(index=False):
            for column in [c for c in out if c.startswith('Y') and c[1:].isdigit()]:
                audit.append(dict(country=normalize_m49(row.M49_Country_Code),
                    commodity=FBS_PARENT,year=int(column[1:]),element=key(row.Element),
                    previous=getattr(row,column),updated=np.nan,
                    status='superseded_oilcrop_parent_not_independent_food'))
        out=out.loc[~parent].copy()
    factors={element:dictionary.property(column) for element,column in (
        ('food supply (kcal/capita/day)','kcal_per_100g'),
        ('protein supply quantity (g/capita/day)','g_protein_per_100g'),
        ('fat supply quantity (g/capita/day)','g_fat_per_100g'))}
    # The old profile can also lack import-only product rows. Add historical
    # rows from the same ledger; explicit future diet targets remain unknown.
    profile_elements={
        'food supply (kcal/capita/day)':'Food supply (kcal/capita/day)',
        'protein supply quantity (g/capita/day)':'Protein supply quantity (g/capita/day)',
        'fat supply quantity (g/capita/day)':'Fat supply quantity (g/capita/day)'}
    existing={(normalize_m49(r.M49_Country_Code),aliases.get(key(r.Item)),key(r.Element))
        for r in out.itertuples(index=False)}
    names=dictionary.property('Item_Nutrition_Map')
    additions=[]
    for country,comm in positive[['country','commodity']].drop_duplicates().itertuples(index=False):
        if comm not in set(aliases.values()):continue
        for element,title in profile_elements.items():
            if (country,comm,element) in existing:continue
            additions.append(dict(M49_Country_Code=country,Item=names[comm],Element=title))
            existing.add((country,comm,element))
    if additions:out=pd.concat([out,pd.DataFrame(additions)],ignore_index=True)
    lookup=components.set_index(['country','commodity','year']).food_t.to_dict()
    for index,row in out.iterrows():
        comm=aliases.get(key(row.Item));element=key(row.Element)
        if comm is None or element not in factors:continue
        country=normalize_m49(row.M49_Country_Code);density=float(factors[element].get(comm,0.))*10000.
        for column in [c for c in out if c.startswith('Y') and c[1:].isdigit() and int(c[1:])<=base_year]:
            year=int(column[1:]);food=lookup.get((country,comm,year));pop=population.get((country,year))
            if food is None or not np.isfinite(food):
                if pd.notna(row[column]) and float(row[column])>0:
                    audit.append(dict(country=country,commodity=comm,year=year,element=element,
                        previous=row[column],updated=np.nan,status='profile_without_mapped_FBS_food'))
                out.at[index,column]=np.nan
                continue
            if pop is None or not np.isfinite(float(pop)) or float(pop)<=0:
                if year<base_year and food==0:
                    # A zero historical food placeholder does not identify a
                    # per-capita value outside the population source's scope.
                    out.at[index,column]=np.nan
                    audit.append(dict(country=country,commodity=comm,year=year,element=element,
                        previous=row[column],updated=np.nan,
                        status='historical_zero_food_population_unidentified'))
                    continue
                raise ValueError(f'Missing population for food reference {country}/{year}')
            value=food*density/(float(pop)*365.)
            out.at[index,column]=value
            if pd.isna(row[column]) or not np.isclose(float(row[column]),value,rtol=1e-9,atol=1e-12):
                audit.append(dict(country=country,commodity=comm,year=year,element=element,
                    previous=row[column],updated=value,status='canonical_FBS_food_reference'))
    out['food_account_version']=VERSION
    return out,pd.DataFrame(audit)
