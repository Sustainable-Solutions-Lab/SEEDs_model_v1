"""Explicit residue-parameter completion for observed crop production.

IPCC 2019 volume 4, table 11.1a supplies the physical residue/harvested-dry-
product ratio and harvested-product DM fraction. It does NOT supply a feed
availability fraction. The latter remains the declared Sandstrom 2022 crop-
class use scenario. Missing crop production is never synthesized here.
"""
import numpy as np
import pandas as pd

POLICY = 'ipcc2019_with_declared_feed_fraction'
IPCC_SOURCE = 'IPCC2019_V4_Ch11_Table11.1a_RAG_and_DRY'
USE_SOURCE = 'Sandstrom2022_RPR_updated_long_same_crop_class_UsedRes_scenario'
DEFAULTS = {
    15: (1.3, .89, .4), 27: (1.4, .89, .5), 44: (1.2, .89, .4),
    56: (1.0, .87, .5), 71: (1.6, .88, .4), 75: (1.3, .89, .4),
    79: (1.4, .90, .4), 83: (1.4, .89, .4),
    89: (1.3, .88, .4), 94: (1.3, .88, .4), 97: (1.3, .88, .4),
    108: (1.3, .88, .4), 125: (.4, .22, .5),
    **{code: (2.1, .91, .5) for code in (176,181,187,191,195,197,201,203,205,210,211)},
    # The source table uses this same coefficient for every represented
    # country. Transfer this explicitly; do not misattribute it to IPCC.
    156: (.47, .27, .5),
}


def complete_residue_parameters(production, parameters, *, policy='strict'):
    if policy not in {'strict', POLICY}:
        raise ValueError('Unknown residue parameter completion policy')
    result = parameters.copy()
    result['parameter_method'] = 'source_country_crop'
    result['parameter_source_id'] = 'Sandstrom2022_RPR_updated_long'
    if policy == 'strict':
        return result
    keys = ['Area Code', 'Item Code']
    valid = result.dropna(subset=keys + ['RPR', 'Dry_matter', 'UsedRes'])
    existing = set(map(tuple, valid[keys].itertuples(index=False, name=None)))
    # Each production key must be a real, same-year observation; no imputed
    # source country, synthetic harvest, or inherited missing geographic key.
    required = production[production['Item Code'].isin(DEFAULTS)]
    if required.duplicated(keys).any():
        raise ValueError('Duplicate crop production keys in parameter completion')
    extra = []
    for row in required.to_dict('records'):
        key = row['Area Code'], row['Item Code']
        if key in existing or not np.isfinite(row['Value']) or row['Value'] < 0:
            continue
        ratio, dry, fraction = DEFAULTS[int(row['Item Code'])]
        source = 'Sandstrom2022_invariant_sugarcane_RPR_DM' if row['Item Code'] == 156 else IPCC_SOURCE
        extra.append(dict(zip(keys, key), RPR=ratio, Dry_matter=dry, UsedRes=fraction,
                          AreaName=row.get('Area', ''), Item=row['Item'],
                          HI_region='explicit_global_default_not_country_estimate',
                          parameter_method=POLICY, parameter_source_id=source + ';' + USE_SOURCE))
    if extra:
        replacements = set((r['Area Code'],r['Item Code']) for r in extra)
        keep = [tuple(v) not in replacements for v in result[keys].itertuples(index=False, name=None)]
        result = pd.concat([result.loc[keep], pd.DataFrame(extra)], ignore_index=True)
    return result
