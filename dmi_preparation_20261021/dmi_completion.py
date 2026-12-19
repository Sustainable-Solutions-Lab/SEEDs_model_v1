"""Audited source recovery and explicitly bounded species-reference estimates.

Recovery never changes a raw input, substitutes an aggregate animal item, or
turns a missing physical inventory into an inferred head count.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from dmi_preparation_20261021.dmi_inventory import RAW_PRODUCT_ITEMS, _m49


def recover_product_mass(result, audit, scl, source_name, countries=None):
    """Fill missing/nonpositive product tonnes using exact SCL item/year/unit.

    QCL zero conflicting with positive SCL is an explicit version/source
    reconciliation, recorded as such, rather than a claim QCL was missing.
    Positive reconciled values retain priority, including hen-only corrections.
    """
    result, audit = result.copy(), audit.copy()
    mapping = dict(RAW_PRODUCT_ITEMS)
    mapping['Chickens, layers'] = 'Hen eggs in shell, fresh'
    source = scl[scl.Element.eq('Production') & scl.Unit.eq('t') &
                 scl.Year.isin([2015, 2020]) & scl.Item.isin(mapping.values())].copy()
    source['M49_Country_Code'] = source.M49_Country_Code.map(_m49)
    allowed = set(countries) if countries is not None else set(result.M49_Country_Code)
    source = source[source.M49_Country_Code.isin(allowed)]
    # Each exact name must identify one FAO item, never an aggregate+component.
    if source.groupby('Item')['Item Code'].nunique().gt(1).any():
        raise ValueError('Ambiguous SCL item code for exact livestock item')
    reverse = {v: k for k, v in mapping.items()}
    source['commodity'] = source.Item.map(reverse)
    keys = ['M49_Country_Code', 'commodity', 'year']
    source = source.rename(columns={'Year': 'year'})
    if source.duplicated(keys).any() or result.duplicated(keys).any():
        raise ValueError('Duplicate annual product source or target')
    out = result.set_index(keys)
    records = []
    for row in source[source.Value.gt(0)].itertuples(index=False, name=None):
        r = dict(zip(source.columns, row))
        key = tuple(r[x] for x in keys)
        exists = key in out.index
        old = out.at[key, 'production_t'] if exists else np.nan
        if pd.notna(old) and old > 0:
            continue
        if not exists:
            out.loc[key, :] = np.nan
            out.at[key, 'model_original_production_t'] = np.nan
            if 'country' in out:
                out.at[key, 'country'] = key[0]
        flag = str(r.get('Flag', ''))
        reference = (f'{source_name}:source_row={r["source_row"]}:item={r["Item Code"]}'
                     f':year={key[2]}:unit=t:flag={flag}')
        method = 'same_year_exact_SCL_product_mass_with_source_flag'
        gate = 'requires_main_model_production_input_sync'
        out.at[key, 'production_t'] = float(r['Value'])
        out.at[key, 'production_reconciliation_method'] = method
        out.at[key, 'production_reconciliation_gate'] = gate
        out.at[key, 'production_reconciliation_source'] = reference
        out.at[key, 'production_mass_reference_year'] = key[2]
        # Resolve an older unresolved egg audit if this is the same target.
        if not audit.empty:
            hit = audit.M49_Country_Code.eq(key[0]) & audit.commodity.eq(key[1]) & audit.year.eq(key[2]) & ~audit.applied
            audit.loc[hit, 'gate'] = 'superseded_by_exact_SCL_mass_recovery'
        records.append(dict(zip(keys, key), action='recover_exact_product_mass',
            model_original_production_t=old, corrected_production_t=float(r['Value']),
            source_file=source_name, source_item=r['Item'], source_item_code=r['Item Code'],
            source_element='Production', source_mass_unit='t', source_mass_row=r['source_row'],
            source_flag=flag, source_note=str(r.get('Note', '')), applied=True, gate=gate,
            status='same_year_exact_product_mass_recovered', source_reference=reference,
            assumption='Positive exact-item SCL mass has priority over absent/nonpositive model QCL; raw sources preserved',
            prior_zero_conflict=bool(pd.notna(old) and old == 0), model_key_added=not exists))
    return out.reset_index(), pd.concat([audit, pd.DataFrame(records)], ignore_index=True)


def extend_species_parameters(defaults):
    """Full grow-out intake / bird-days: steady-state inventory-equivalent proxy.

    This is an explicit demographic scenario, not a finishing-day intake
    multiplied by a national slaughter count. Breeders, regional breed and
    scavenging differences remain sensitivity assumptions, not observations.
    """
    defaults = dict(defaults)
    # MSU Extension E-1260 Table 1, mixed-sex Pekin, eight-week cumulative feed.
    duck = 21.34 * 0.45359237 * .90 / (8 * 7)
    # USDA APHIS 2013 Table 6 / p69. Equal-sex placements, 18-week heavy
    # hens and 20-week toms: sum feed / sum bird-days, not mean daily FCR.
    turkey = (28.4 + 50.2) * .90 / ((18 + 20) * 7)
    common = dict(method='age_integrated_poultry_inventory_reference', source_year=2013,
        note='Declared steady-state grow-out population equivalent; complete-cycle feed divided by cycle bird-days, 90% DM (USDA NRCS 2003 Table 1). National age/breeder/scavenging composition unobserved; not measured physiological DMI or slaughter-head stock. Sensitivity coefficients retained.')
    defaults['Ducks'] = dict(common, daily_dmi_kg=duck,
        source_id='MSU_Extension_E1260_Table1_Pekin;USDA_NRCS2003_Table1',
        source_urls=['https://sanweb.lib.msu.edu/DMC/Ag.%20Ext.%202007-Chelsie/PDF/e1260.pdf',
                     'https://efotg.sc.egov.usda.gov/references/public/ND/feed_animal_management_for_poultry.pdf'],
        daily_dmi_reference_low=17.95 * 0.45359237 * .9 / 49,
        daily_dmi_reference_high=48 * 0.45359237 * .9 / 100,
        upper_source='NCState breeder-duck Table1 mature laying schedule 48lb/100/day')
    defaults['Turkeys'] = dict(common, daily_dmi_kg=turkey,
        source_id='USDA_APHIS2013_Poultry_Manual_p69_Table6;USDA_NRCS2003_Table1',
        source_urls=['https://www.aphis.usda.gov/sites/default/files/poultry_ind_manual.pdf'],
        daily_dmi_reference_low=19.1 * .9 / (14 * 7),
        daily_dmi_reference_high=50.2 * .9 / (20 * 7))
    return defaults
