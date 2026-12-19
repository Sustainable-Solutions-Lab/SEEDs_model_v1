"""Source-vintage reconciliation of livestock mass and physical inventories.

Leaf FAOSTAT products, not aggregated meat split weights, identify production.
Raw inputs remain untouched. Missing observations never become reported zeros.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from dmi_preparation_20261021.dmi_inventory import RAW_PRODUCT_ITEMS, _m49

KEY = ['M49_Country_Code', 'commodity', 'year']
METHOD = 'same_year_exact_QCL_leaf_mass_with_source_flag'


def read_source(path):
    d = pd.read_csv(path, low_memory=False)
    d['M49_Country_Code'] = d['Area Code (M49)'].map(_m49)
    d['Value'] = pd.to_numeric(d.Value, errors='coerce')
    d['Year'] = pd.to_numeric(d.Year, errors='raise').astype(int)
    keys = ['M49_Country_Code', 'Item', 'Element', 'Unit', 'Year']
    if d.duplicated(keys).any():
        raise ValueError('Duplicate official livestock observations')
    if d.Value.dropna().lt(0).any():
        raise ValueError('Negative official livestock observation')
    return d


def reconcile_mass(production, audit, source):
    result = production.copy().set_index(KEY)
    observations = source[source.Element.eq('Production') & source.Unit.eq('t') & source.Value.notna()]
    observations = observations.copy()
    # FAOSTAT aggregates sum available observations; an absent leaf is not
    # necessarily covered by that aggregate. Subtraction requires an explicit
    # independent completeness assertion, never inferred from equal totals.
    # Source metadata: https://data.fao.org/catalog/iso/f6a1fca8-3c0d-46a3-9aeb-3e81bbfd38c8
    partitions = {'Beef and Buffalo Meat, primary':
        ['Meat of cattle with the bone, fresh or chilled','Meat of buffalo, fresh or chilled'],
        'Sheep and Goat Meat':['Meat of sheep, fresh or chilled','Meat of goat, fresh or chilled']}
    derived=[]
    for (c,y),group in observations.groupby(['M49_Country_Code','Year']):
        indexed=group.set_index('Item')
        for aggregate,leaves in partitions.items():
            missing=[x for x in leaves if x not in indexed.index]
            if aggregate not in indexed.index or len(missing)!=1:continue
            complete=indexed.at[aggregate,'aggregate_coverage_complete'] if 'aggregate_coverage_complete' in indexed else False
            if str(complete).strip().lower() not in {'true','1'}:continue
            evidence=indexed.at[aggregate,'aggregate_coverage_source'] if 'aggregate_coverage_source' in indexed else ''
            if pd.isna(evidence) or not str(evidence).strip():
                raise ValueError('Complete aggregate coverage needs a source citation')
            other=next(x for x in leaves if x!=missing[0])
            if other not in indexed.index:continue
            total=float(indexed.at[aggregate,'Value']);known=float(indexed.at[other,'Value'])
            if total < known-0.05:continue
            row=indexed.loc[aggregate].to_dict();row['Item']=missing[0]
            row['Value']=max(0.,total-known);row['Flag']='DERIVED_AGGREGATE_MINUS_REPORTED_LEAF'
            row['aggregate_item_code']=row['Item Code']
            row['Item Code']=np.nan
            row['source_id']=str(row['source_id'])+f';partition={aggregate};other_row={int(indexed.at[other,"source_row"])};coverage={evidence}'
            derived.append(row)
    if derived:observations=pd.concat([observations,pd.DataFrame(derived)],ignore_index=True)
    lookup = observations.set_index(['M49_Country_Code', 'Item', 'Year'])
    changes = []
    countries = set(production.M49_Country_Code)
    items = dict(RAW_PRODUCT_ITEMS, **{'Chickens, layers': 'Hen eggs in shell, fresh'})
    for c in sorted(countries):
        for commodity,item in items.items():
            for y in (2015, 2020):
                key = (c, commodity, y); skey = (c, item, y)
                if skey not in lookup.index:
                    continue
                r = lookup.loc[skey]; value = float(r.Value)
                if key not in result.index:
                    result.loc[key, :] = np.nan
                    result = result.sort_index()
                old = result.at[key, 'production_t']
                result.at[key, 'production_t'] = value
                is_derived = r.Flag == 'DERIVED_AGGREGATE_MINUS_REPORTED_LEAF'
                method = 'derived_partition_with_complete_coverage' if is_derived else METHOD
                result.at[key, 'production_reconciliation_method'] = method
                original=result.at[key,'model_original_production_t']
                result.at[key, 'production_reconciliation_gate'] = ('not_required' if np.isfinite(original) and
                    np.isclose(original,value,rtol=1e-12,atol=1e-9) else 'requires_main_model_production_input_sync')
                item_identity = (f"aggregate_item_code={int(r.aggregate_item_code)};derived_leaf={item}" if is_derived
                                 else f"item={int(r['Item Code'])}")
                provenance = f"{r.source_id}:{r.source_member}:row={int(r.source_row)}:{item_identity}:year={y}:flag={r.Flag}"
                result.at[key, 'production_reconciliation_source'] = provenance
                result.at[key, 'production_mass_reference_year'] = y
                if not np.isfinite(old) or not np.isclose(old, value, rtol=1e-12, atol=1e-9):
                    changes.append(dict(M49_Country_Code=c,commodity=commodity,year=y,
                        action=('derive_missing_leaf_from_evidenced_complete_partition' if is_derived
                                else 'replace_processed_or_different_vintage_by_exact_official_leaf'),
                        corrected_production_t=value,previous_candidate_production_t=old,
                        source_item=item,source_id=r.source_id,source_row=int(r.source_row),source_flag=r.Flag,
                        status=('derived_partition_with_complete_coverage' if is_derived else 'official_QCL_leaf_reconciled'),gate='requires_main_model_production_input_sync',applied=True))
    return result.reset_index(), pd.concat([audit,pd.DataFrame(changes)],ignore_index=True)


def overlay_inventory(qcl, source):
    """Replace only present numeric observations; do not erase historical evidence."""
    q = qcl.copy()
    q.M49_Country_Code=q.M49_Country_Code.map(_m49)
    s=source[source.Element.isin(['Stocks','Milk Animals','Laying','Production']) & source.Value.notna()].copy()
    keys=['M49_Country_Code','Item','Element','Unit']
    if q.duplicated(keys).any():raise ValueError('Duplicate original inventory rows')
    q=q.set_index(keys)
    for y,rows in s.groupby('Year'):
        rows=rows.set_index(keys)
        q=q.reindex(q.index.union(rows.index,sort=False))
        q.loc[rows.index,f'Y{y}']=rows.Value
        q.loc[rows.index,f'_official_source_{y}']=rows.source_id.astype(str)+':row='+rows.source_row.astype(str)+':flag='+rows.Flag.astype(str)
    return q.reset_index()


def estimate_group_shares(inventory, region_map):
    """Conserve physical parent stocks when subgroup observations are absent.

    FAOSTAT GLE methodology uses country historical and regional group shares
    for missing dairy/layer counts. Here regional shares are also an explicit
    estimate for small ruminants and buffalo/camel, not an official observation.
    Donors are frozen before imputation and never include new estimates.
    """
    a=inventory.copy()
    pairs={'Buffalo':('Buffalo, dairy','Buffalo, non-dairy'),
        'Camel':('Camel, dairy','Camel, non-dairy'),'Goats':('Goats, dairy','Goats, non-dairy'),
        'Sheep':('Sheep, dairy','Sheep, non-dairy'),'Cattle':('Cattle, dairy','Cattle, non-dairy'),
        'Chickens':('Chickens, layers','Chickens, broilers')}
    a['physical_group_estimated']=False
    original=inventory.copy()
    for year in (2015,2020):
        n=f'stock{year}';parent=f'parent_stock{year}'
        for species,(dairy,other) in pairs.items():
            donors=original[original.livestock_commodity.eq(dairy)&original[n].gt(0)&original[parent].gt(original[n])].copy()
            donors['_region']=donors.M49_Country_Code.map(region_map)
            for c,g in a[a.livestock_commodity.isin([dairy,other])].groupby('M49_Country_Code'):
                indices=g.set_index('livestock_commodity').index
                if dairy not in indices or other not in indices:continue
                di=g.index[g.livestock_commodity.eq(dairy)][0];oi=g.index[g.livestock_commodity.eq(other)][0]
                total=a.at[di,parent]
                if not np.isfinite(total) and a.at[di,f'production_t{year}']>0:
                    # Missing resident milk-animal count can be calibrated from
                    # milk mass and a source-only same-species regional yield.
                    # This is a stock estimate with provenance, never a count
                    # of animals slaughtered or an observed inventory.
                    candidates=donors[donors[f'production_t{year}'].gt(0)]
                    local=candidates[candidates._region.eq(region_map.get(c))]
                    if len(local)>=3:candidates=local
                    if not candidates.empty:
                        milk_yield=candidates[f'production_t{year}'].sum()/candidates[n].sum()
                        fraction=candidates[n].sum()/candidates[parent].sum()
                        dairy_heads=a.at[di,f'production_t{year}']/milk_yield
                        total=dairy_heads/fraction
                        for i in (di,oi):
                            a.at[i,parent]=total
                            a.at[i,f'parent_stock_method{year}']='milk_output_regional_yield_and_group_share_estimate'
                            a.at[i,f'stock_source{year}']='milk_t_per_head='+str(milk_yield)+';donors='+';'.join(candidates.M49_Country_Code)
                        a.at[di,n]=dairy_heads;a.at[oi,n]=total-dairy_heads
                        for i in (di,oi):
                            a.at[i,f'stock_method{year}']='milk_output_regional_yield_and_group_share_estimate'
                            a.at[i,'physical_group_estimated']=True
                        continue
                if not np.isfinite(total) or total<=0:continue
                complete=np.isfinite(a.at[di,n]) and np.isfinite(a.at[oi,n])
                positive_conflict=any(a.at[i,n]==0 and a.at[i,f'production_t{year}']>0 for i in (di,oi))
                if complete and not positive_conflict and np.isclose(a.at[di,n]+a.at[oi,n],total,rtol=1e-10,atol=1e-6):continue
                if complete and not positive_conflict and a.at[di,n]+a.at[oi,n]>0:
                    share=a.at[di,n]/(a.at[di,n]+a.at[oi,n])
                    for i,fraction in [(di,share),(oi,1-share)]:
                        a.at[i,n]=total*fraction
                        a.at[i,f'stock_method{year}']='same_year_original_group_share_rebased_to_official_parent'
                        a.at[i,'physical_group_estimated']=True
                        a.at[i,'reference_note']=str(a.at[i,'reference_note'])+'; Same-year original cohort proportions conserved against updated official parent inventory'
                        a.at[i,f'stock_delta{year}']=a.at[i,n]-a.at[i,f'original_model_stock{year}']
                    continue
                own=original[original.M49_Country_Code.eq(c)&original.livestock_commodity.eq(dairy)]
                alternate=2020 if year==2015 else 2015
                known=own.iloc[0][f'stock{alternate}'];known_total=own.iloc[0][f'parent_stock{alternate}']
                if np.isfinite(known) and np.isfinite(known_total) and 0<known<known_total:
                    share=known/known_total;basis=f'same_country_share_{alternate}';refs=c
                else:
                    selected=donors[donors._region.eq(region_map.get(c))]
                    basis='regional_observed_share_estimate'
                    if len(selected)<3:selected=donors;basis='global_same_species_observed_share_estimate'
                    if selected.empty:continue
                    share=selected[n].sum()/selected[parent].sum();refs=';'.join(selected.M49_Country_Code)
                a.at[di,n]=total*share;a.at[oi,n]=total*(1-share)
                for i in (di,oi):
                    a.at[i,f'stock_method{year}']=basis
                    a.at[i,f'stock_source{year}']=f'FAOSTAT_GLE_method_p6_extended_to_{species};donors={refs};share={share:.17g}'
                    a.at[i,'physical_group_estimated']=True
                    a.at[i,'reference_note']=str(a.at[i,'reference_note'])+'; Physical parent total conserved; subgroup is an explicit share estimate, unrelated to feed allocation or slaughter counts'
                    a.at[i,f'stock_delta{year}']=a.at[i,n]-a.at[i,f'original_model_stock{year}']
    a['status']=np.where(a.stock2020.gt(0),'active',np.where(a.stock2020.eq(0),'inactive','stock_gap'))
    return a


def supplement_census_inventory(inventory, spatial):
    """Use census-supported GLW2020 model totals for otherwise absent stocks.

    Metadata census sums may have incomplete coverage and older reference
    years. They corroborate presence, not an observed national 2020 total.
    The model country integral and its border uncertainty remain explicit.
    """
    a=inventory.copy();s=spatial.set_index(['M49_Country_Code','species'])
    for (c,species),g in a.groupby(['M49_Country_Code','parent_species']):
        if (c,species) not in s.index:continue
        r=s.loc[c,species]
        # Canadian GLW buffalo taxonomy needs confirmation against the cited
        # census (bison vs water buffalo); keep this documented source conflict.
        if c=="'124" and species=='Buffalo':continue
        if not r.census_stock>0 or not np.isfinite(r.census_year):continue
        if not r.glw_model_stock2020>0 or not r.valid_glw_cells>0:continue
        for y in (2015,2020):
            if g[f'parent_stock{y}'].notna().any():continue
            for i in g.index:
                a.at[i,f'parent_stock{y}']=r.glw_model_stock2020
                a.at[i,f'parent_stock_method{y}']='census_supported_GLW2020_model_stock_estimate'+('_constant_backcast' if y==2015 else '')
                a.at[i,'reference_note']=str(a.at[i,'reference_note'])+f'; {species} GLW2020 model={r.glw_model_stock2020}; census input {int(r.census_year)}={r.census_stock} (coverage not assumed complete); constant reference to {y}, not an observed {y} inventory; model-country border uncertainty retained; {r.Source}'
    return a


def reconcile_missing_gleam_products(production,inventory,allocation):
    """Bridge missing product mass from the author's model and physical stock.

    Explicit zero or positive national mass is never replaced. The added output
    is labelled a model estimate and enters the same food/feed reference ledger.
    """
    p=production.copy().set_index(KEY);audit=[]
    distinct=allocation.drop_duplicates(['M49_Country_Code','livestock_commodity','production_system'])
    source=distinct.groupby(['M49_Country_Code','livestock_commodity']).gleam_product_kg_2015.sum()
    for r in inventory.itertuples(index=False):
        c,l=r.M49_Country_Code,r.livestock_commodity
        mass=source.get((c,l),0.)
        if not mass>0 or not r.parent_stock2015>0 or not r.parent_stock2020>0:continue
        for y,mult in [(2015,1.),(2020,r.parent_stock2020/r.parent_stock2015)]:
            key=(c,l,y)
            if key in p.index and pd.notna(p.at[key,'production_t']):continue
            if getattr(r,f'stock{y}',np.nan)==0:continue
            if key not in p.index:p.loc[key,:]=np.nan;p=p.sort_index()
            value=mass/1000*mult
            p.at[key,'production_t']=value
            p.at[key,'production_reconciliation_method']='GLEAM_product_mass_physical_inventory_bridge_estimate'
            p.at[key,'production_reconciliation_gate']='requires_main_model_production_input_sync'
            p.at[key,'production_reconciliation_source']='GLEAM3_2015_model_product;'+str(r.parent_stock_method2020)
            p.at[key,'production_mass_reference_year']=2015
            audit.append(dict(M49_Country_Code=c,commodity=l,year=y,corrected_production_t=value,
                status='missing_mass_bridged_from_GLEAM_model_not_observed',applied=True,
                gate='requires_main_model_production_input_sync',source_id='GLEAM3_2015',
                assumption='Constant output per resident species head; frozen author product allocation'))
    return p.reset_index(),pd.DataFrame(audit)




