"""Explicit handoff of primary feed to the existing commodity market balance.

Historical Feed is a use reference, not an immutable future production bound.
This module creates no supply, trade or land. Its requests require actual joint
market clearing before publication; physical nonmarket pools never enter here.
"""
import numpy as np
import pandas as pd

POLICY='primary_feed_requires_joint_commodity_market_clearance'
PRIMARY_MARKETS={'wheat':'Wheat','rice':'Rice','barley':'Barley','maize':'Maize (corn)',
    'oats':'Oats','millet':'Millet','sorghum':'Sorghum','cassava':'Cassava',
    'beans_dry':'Beans, dry','soybean':'Soya beans','rapeseed':'Rapeseed',
    'sugarcane_stalk':'Sugar cane'}

# Identity and nutritional role are independent of the commodity/land route.
# This is harvested fresh stalk, never tops, bagasse, sugar or whole-plant hay.
PRIMARY_MATERIALS={'sugarcane_stalk':'sugarcane_stalk_fresh'}
PRIMARY_ROUGHAGE_MATERIALS={'sugarcane_stalk_fresh'}
PRIMARY_MATERIAL_SPECIES={'sugarcane_stalk_fresh':{'Cattle','Buffalo','Sheep','Goats'}}


def primary_market_links(dm_fractions,model_commodities,*,source_id,source_sha256):
    """Link only existing model primary commodities, with sourced fresh/DM units."""
    if not source_id:raise ValueError('Primary market mass conversion needs provenance')
    rows=[]
    for pool,commodity in PRIMARY_MARKETS.items():
        if commodity not in set(model_commodities):continue
        dm=float(dm_fractions.get(commodity,np.nan))
        if not np.isfinite(dm) or not 0<dm<=1:raise ValueError('Missing primary commodity dry matter: '+commodity)
        rows.append(dict(pool=pool,model_commodity=commodity,dm_fraction=dm,source_id=source_id,source_sha256=source_sha256,policy=POLICY))
    return validate_market_links(pd.DataFrame(rows))


def validate_market_links(links):
    required=['pool','model_commodity','dm_fraction','source_id','source_sha256','policy']
    if not set(required)<=set(links) or links.empty:raise ValueError('Explicit primary commodity market links required')
    x=links.copy()
    if x[required].isna().any().any() or x.pool.duplicated().any():raise ValueError('Duplicate or incomplete primary market link')
    if not x.policy.eq(POLICY).all() or x.source_id.astype(str).str.strip().eq('').any():raise ValueError('Unrecognized primary market boundary')
    if any(PRIMARY_MARKETS.get(r.pool)!=r.model_commodity for r in x.itertuples()):raise ValueError('Nonmarket or transformed feed cannot be freed from its physical capacity')
    if not x.source_sha256.astype(str).str.fullmatch('[0-9a-f]{64}').all():raise ValueError('Primary market conversion requires source SHA256')
    v=x.dm_fraction.to_numpy(float)
    if not np.isfinite(v).all() or ((v<=0)|(v>1)).any():raise ValueError('Invalid primary dry-matter conversion')
    return x


def market_demand_from_diet(diet,links):
    """Convert actual diet DM to commodity tonnes; no additional feed credit."""
    x=validate_market_links(links)
    required={'group','pool','dm_kg'}
    if not required<=set(diet):raise ValueError('A physical diet is required for primary market demand')
    z=diet[diet.pool.isin(x.pool)].merge(x,on='pool',how='left',validate='many_to_one')
    if (~np.isfinite(z.dm_kg)|z.dm_kg.lt(0)).any():raise ValueError('Invalid primary feed demand')
    z['feed_t']=z.dm_kg/(1000*z.dm_fraction)
    z['clearance_status']='requires_joint_market_clearance'
    z['supply_created_t']=0.
    return z[['group','pool','model_commodity','dm_kg','dm_fraction','feed_t','source_id','source_sha256','policy','clearance_status','supply_created_t']]
