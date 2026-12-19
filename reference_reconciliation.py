"""Reconcile the 2020 market ledger once, with protected seed and verified feed.

Only food and nonseed/nonfeed uses receive proportional account adjustments.
Unidentified reference inputs are reported and block formal acceptance.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from commodity_reference import USES,reference_nonfood
from trade_reference import calibrate_trade_accounts


def ensure_reference_markets(nodes, components, *, base_year=2020, years=(),
                             production_lookup=None, iso3_by_country=None):
    """Keep positive FBS uses even when the old DSQ/zero-node filter lost them."""
    from S1_0_schema import Node
    existing={(str(n.country),str(n.commodity),int(n.year)) for n in nodes}
    prices={}
    for n in nodes:
        if int(n.year)==base_year and float(n.P0)>0:prices.setdefault(n.commodity,[]).append(float(n.P0))
    source=components.loc[components.year.eq(base_year)]
    active=source[source[list(USES)].clip(lower=0).sum(axis=1)>0]
    audit=[]
    for row in active.itertuples(index=False):
        pair=(row.country,row.commodity)
        if (*pair,base_year) in existing:continue
        q=float((production_lookup or {}).get((*pair,base_year),0.))
        if q>0:raise ValueError(f'Positive production account lost model parameters: {pair}')
        use=sum(max(float(getattr(row,c)),0.) for c in USES if np.isfinite(float(getattr(row,c))))
        for year in sorted({base_year,*years}):
            if year<base_year or (*pair,year) in existing:continue
            nodes.append(Node(pair[0],(iso3_by_country or {}).get(pair[0],''),year,pair[1],
                Q0=0.,D0=use,P0=float(np.median(prices.get(pair[1],[1.]))),
                meta={'shared_reference_import_entry':True,'seed_coefficient_unidentified':True}))
            existing.add((*pair,year))
            audit.append(dict(country=pair[0],commodity=pair[1],year=year,reference_uses_t=use,
                reason='positive_FBS_use_without_model_market'))
    return pd.DataFrame(audit)


def complete_reference_coverage(nodes, components, imports, exports, dictionary, *,
                                base_year=2020, region_by_country=None):
    """Explicitly estimate missing use splits, never treat a failed join as food=0.

    Controls are observed Q+I-X. Shares prefer the same national FBS parent;
    otherwise use pooled same-commodity regional, then global source accounts.
    A zero-production account has no production-linked seed requirement.
    These are model estimates, not newly recovered FBS observations.
    """
    # Source audit frames belong to the input/output contract, not each mask.
    attrs=dict(components.attrs)
    components=pd.DataFrame(components,copy=False)
    from commodity_reference import SPLIT_PARENTS
    from item_dictionary import key, VERSION
    aliases=dictionary.aliases('demand')
    mapped={item for items in aliases.values() for item in items}
    demand_name=dictionary.property('Item_Demand_Map')
    base=components.loc[components.year.eq(base_year)].copy()
    present=set(zip(base.country,base.commodity))
    replace_pairs=set()
    parents=attrs.get('parent_ledger',pd.DataFrame())
    regions=region_by_country or {}
    additions=[];audit=[]
    for node in nodes:
        if int(node.year)!=base_year or node.commodity not in mapped:continue
        pair=(str(node.country),str(node.commodity))
        q=float(node.Q0);i=float(imports.get((*pair,base_year),0.));x=float(exports.get((*pair,base_year),0.))
        available=max(q+i-x,0.)
        if pair in present:
            alias=str(demand_name.get(pair[1],''))
            current=base.loc[base.country.eq(pair[0])&base.commodity.eq(pair[1])].iloc[0]
            # A production-only split wrote all zeros for imported children.
            zero_split=(any(alias.startswith(p) for p in SPLIT_PARENTS) and
                        available>0 and current[list(USES)].fillna(0).sum()==0 and
                        float(current.get('domestic_supply_t',0.) or 0.)==0)
            if not zero_split:continue
            replace_pairs.add(pair)
        source='explicit_inactive_zero_supply';donors=0
        shares=None
        if available>0:
            alias=str(demand_name.get(pair[1],''))
            parent=next((p for prefix,p in SPLIT_PARENTS.items() if alias.startswith(prefix)),None)
            if parent and not parents.empty:
                p=parents[parents.country.eq(pair[0])&parents.year.eq(base_year)&parents.item_key.eq(key(parent))]
                from commodity_reference import ELEMENTS
                vals={ELEMENTS[r.element_key]:float(r.value) for r in p.itertuples() if pd.notna(r.value)}
                if vals.get('food_t',0)>0:
                    shares=pd.Series({c:max(vals.get(c,0.),0.) for c in USES},dtype=float)
                    source='estimated_from_national_parent_'+parent;donors=1
            if shares is None:
                candidates=base[base.commodity.eq(pair[1])&base.food_t.notna()].copy()
                region=regions.get(pair[0])
                local=candidates[candidates.country.map(regions).eq(region)] if region else candidates.iloc[:0]
                pool=local if local[list(USES)].sum().sum()>0 else candidates
                shares=pool[list(USES)].clip(lower=0).sum()
                source='estimated_from_regional_commodity_shares' if len(local) and pool is local else 'estimated_from_global_commodity_shares'
                donors=len(pool)
            if q<=0:shares['seed_t']=0.
            if not np.isfinite(shares.sum()) or shares.sum()<=0:
                raise ValueError(f'No source use shares for missing reference {pair}')
            uses=(shares/shares.sum()*available).to_dict()
        else:
            uses={c:0. for c in USES}
        row=dict(country=pair[0],commodity=pair[1],year=base_year,**uses,
            domestic_supply_t=available,use_total_t=available,use_minus_dsq_t=0.,
            component_status='estimated_missing_account',account_version=VERSION,
            seed_source=source,reference_estimation_source=source,
            nonseed_nonfood_t=sum(uses[c] for c in USES if c not in ('food_t','feed_t','seed_t')))
        additions.append(row);present.add(pair)
        audit.append(dict(country=pair[0],commodity=pair[1],year=base_year,
            production_t=q,imports_t=i,exports_t=x,available_t=available,
            source=source,donor_count=donors,negative_raw_availability=q+i-x<0,
            **uses))
    keep=~components.apply(lambda r:int(r.year)==base_year and (r.country,r.commodity) in replace_pairs,axis=1)
    result=pd.concat([components.loc[keep],pd.DataFrame(additions)],ignore_index=True) if additions else components.copy()
    result.attrs=attrs
    return result,pd.DataFrame(audit)


def reconcile_base_accounts(nodes,components,imports,exports,*,base_year=2020,
                            verified_feed=None,strict=True,mapped_commodities=None):
    # Do not propagate the full source audit through per-account comparisons.
    attrs=dict(components.attrs)
    components=pd.DataFrame(components,copy=False)
    sources=components.loc[components.year.eq(base_year)].copy()
    if sources.duplicated(['country','commodity']).any():raise ValueError('Duplicate base-use account')
    source=sources.set_index(['country','commodity']).to_dict('index')
    base={(str(n.country),str(n.commodity)):n for n in nodes if int(n.year)==base_year}
    rows=[];problems=[]
    scope=set(mapped_commodities) if mapped_commodities is not None else set(sources.commodity)
    for pair,n in base.items():
        if pair[1] in scope and pair not in source:
            problems.append(dict(country=pair[0],commodity=pair[1],reason='Missing mapped base-use account'))
    dynamic_ingredients={c for _,c in verified_feed} if verified_feed is not None else set()
    for pair,r in source.items():
        if pair not in base:continue
        n=base[pair];country,commodity=pair
        try:
            source_import=float(imports.get((*pair,base_year),0.))
            source_export=float(exports.get((*pair,base_year),0.))
            nonfood,unclassified=reference_nonfood(r,supply_available_t=float(n.Q0)+source_import-source_export)
            food=float(r['food_t']);seed=float(r['seed_t'])
            dynamic=verified_feed is not None and commodity in dynamic_ingredients
            feed=float(verified_feed.get(pair,0.)) if dynamic else float(r['feed_t'])
            if not all(np.isfinite(v) and v>=0 for v in [food,seed,feed,n.Q0]):raise ValueError('Invalid physical reference')
            rows.append(dict(region=country,commodity=commodity,production=float(n.Q0),
                imports=source_import,exports=source_export,
                demand_reference=food+feed+seed+nonfood,minimum_use=feed+seed,
                food_source_t=food,feed_reference_t=feed,seed_reference_t=seed,nonfood_source_t=nonfood,
                fbs_feed_source_t=r['feed_t'],unclassified_source_t=unclassified,
                feed_reference_kind='verified_dynamic_ingredient' if dynamic else 'FBS_fixed_outside_dynamic_ingredients',
                nonfood_balance_basis='FBS_DSQ' if np.isfinite(float(r.get('domestic_supply_t',np.nan))) else 'production_plus_import_minus_export'))
        except ValueError as exc:
            problems.append(dict(country=country,commodity=commodity,reason=str(exc)))
    raw=pd.DataFrame(rows);ledgers=[]
    blocked={r['commodity'] for r in problems}
    for commodity,g in raw.groupby('commodity',sort=False) if not raw.empty else []:
        if commodity in blocked:
            problems.append(dict(country='ALL',commodity=commodity,reason='Incomplete national use coverage; global calibration deferred'))
            continue
        try:ledgers.append(calibrate_trade_accounts(g))
        except ValueError as exc:problems.append(dict(country='ALL',commodity=commodity,reason=str(exc)))
    issues=pd.DataFrame(problems,columns=['country','commodity','reason'])
    if strict and not issues.empty:
        raise ValueError('Reference accounts require source review: '+str(issues.head(10).to_dict('records')))
    ledger=pd.concat(ledgers,ignore_index=True) if ledgers else pd.DataFrame()
    adjusted=components.copy()
    for c in USES:
        adjusted[c]=pd.to_numeric(adjusted[c],errors='coerce').astype(float)
        adjusted['source_'+c]=adjusted[c]
    adjusted['reference_calibrated']=False
    for row in ledger.itertuples(index=False):
        adjustable=max(float(row.absorption)-row.minimum_use,0.)
        desired=row.food_source_t+row.nonfood_source_t
        factor=adjustable/desired if desired>0 else 0.
        mask=adjusted.country.eq(row.region)&adjusted.commodity.eq(row.commodity)&adjusted.year.eq(base_year)
        index=adjusted.index[mask][0]
        adjusted.at[index,'food_t']=row.food_source_t*factor
        adjusted.at[index,'feed_t']=row.feed_reference_t
        adjusted.at[index,'seed_t']=row.seed_reference_t
        original=source[row.region,row.commodity]
        known_nonfood=0.
        for c in ('processing_t','losses_t','tourist_consumption_t'):
            value=float(original[c])
            adjusted.at[index,c]=(value if np.isfinite(value) else 0.)*factor
            known_nonfood+=adjusted.at[index,c]
        adjusted.at[index,'other_uses_t']=max(adjustable-adjusted.at[index,'food_t']-known_nonfood,0.)
        adjusted.at[index,'nonseed_nonfood_t']=adjustable-adjusted.at[index,'food_t']
        adjusted.at[index,'domestic_supply_t']=row.absorption
        adjusted.at[index,'use_total_t']=row.absorption
        adjusted.at[index,'use_minus_dsq_t']=0.
        adjusted.at[index,'reference_calibrated']=True
        adjusted.at[index,'component_status']='reconciled_shared_reference'
        adjusted.at[index,'use_calibration_factor']=factor
        adjusted.at[index,'seed_source']='shared_reference_protected_unscaled_FBS_seed'
    adjusted.attrs=attrs
    return adjusted,ledger,issues


def apply_reference_ledger(nodes,ledger,imports,exports,*,base_year=2020):
    lookup=ledger.set_index(['region','commodity']).to_dict('index')
    for n in nodes:
        r=lookup.get((str(n.country),str(n.commodity)))
        if r is None:continue
        n.meta=n.meta or {}
        n.meta['shared_reference_calibrated']=True
        n.meta['source_import_reference']=r['original_imports']
        n.meta['source_export_reference']=r['original_exports']
        if int(n.year)==base_year:n.D0=float(r['absorption'])
    for (country,commodity),r in lookup.items():
        imports[country,commodity,base_year]=float(r['imports'])
        exports[country,commodity,base_year]=float(r['exports'])
