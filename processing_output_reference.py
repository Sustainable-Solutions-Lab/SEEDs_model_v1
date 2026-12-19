"""Finite historical slaughter-processing throughput without live-animal trade.

These sourced meat accounts do not represent independent resident breeding or
growout. Until explicit live-animal origin/flow accounts are modeled, their
future food processing output has the validated 2020 quantity as an upper
bound. Output may decline or cease; a new expansion needs sourced live-animal
flows. Historical output remains unchanged. This scope rule is independent of
feed resources or market prices.
"""
from __future__ import annotations
import re
import math
import pandas as pd
from pasture_luc_accounts import normalize_m49

POLICY='bounded_processing_throughput_2020_without_live_animal_trade'
MEAT_ACTIVITIES=frozenset({'Cattle, non-dairy','Buffalo, non-dairy','Goats, non-dairy',
    'Sheep, non-dairy','Camel, non-dairy','Chickens, broilers','Ducks','Turkeys',
    'Swine','Pigs','Horses','Asses','Mules and hinnies','Llamas','Alpacas'})


def processing_output_reference(frame, *, commodity_col='livestock_commodity'):
    from resident_parent_activity import resident_parent_stock_reference
    from nonresident_livestock import nonresident_stock_reference
    parent=resident_parent_stock_reference(frame,commodity_col=commodity_col)
    imported=nonresident_stock_reference(frame,commodity_col=commodity_col)
    if set(parent)&set(imported):raise ValueError('Conflicting livestock processing activity scopes')
    if not parent and not imported:return {}
    output_col='output_t_2020' if 'output_t_2020' in frame else 'production_t'
    if output_col not in frame:raise ValueError('Processing scope lacks reference food output')
    f=frame.copy();f.M49_Country_Code=f.M49_Country_Code.map(normalize_m49)
    if f.duplicated(['M49_Country_Code',commodity_col]).any():raise ValueError('Duplicate processing output reference')
    f=f.set_index(['M49_Country_Code',commodity_col]);result={}
    for scope,items in [('resident_secondary_product',parent),('nonresident_imported_slaughter',imported)]:
        for key,contract in items.items():
            row=f.loc[key]
            source_sha=(contract['source_sha256'] if scope=='resident_secondary_product' else row.get('nonresident_source_sha256'))
            if scope=='nonresident_imported_slaughter' and (pd.isna(source_sha) or not str(source_sha).strip()):
                # Older sourced nonresident accounts already pin the exact PDF
                # in their locator. Extract that explicit digest, never infer it.
                pins=re.findall(r'(?<!\w)sha256=([0-9a-f]{64})(?![0-9a-f])',str(contract['source_locator']))
                if len(set(pins))==1:source_sha=pins[0]
            result[key]=dict(policy=POLICY,reference_year=2020,output_t=float(row[output_col]),
                source_id=contract['source_id'],source_locator=contract['source_locator'],
                source_sha256=source_sha,activity_scope=scope)
    validated_processing_output_t(result)
    return result


def validated_processing_output_t(reference):
    """Return dated, source-pinned upper bounds; these are not output minima."""
    out={}
    for key,record in (reference or {}).items():
        if (not isinstance(key,tuple) or len(key)!=2 or not isinstance(record,dict) or
            record.get('policy')!=POLICY or record.get('reference_year')!=2020 or
            record.get('activity_scope') not in {'resident_secondary_product','nonresident_imported_slaughter'} or
            not isinstance(record.get('output_t'),(int,float)) or not math.isfinite(record['output_t']) or record['output_t']<=0 or
            any(not isinstance(record.get(k),str) or not record[k].strip() for k in ['source_id','source_locator']) or
            not re.fullmatch('[0-9a-f]{64}',str(record.get('source_sha256','')))):
            raise ValueError('Invalid sourced bounded livestock processing output reference')
        normalized=(normalize_m49(key[0]),str(key[1]))
        if normalized in out:raise ValueError('Duplicate canonical processing output reference')
        if ((record['activity_scope']=='resident_secondary_product' and normalized[1]!='Chickens, broilers') or
                normalized[1] not in MEAT_ACTIVITIES):
            raise ValueError('Processing throughput scope requires a supported meat activity, never crops, milk or eggs')
        out[normalized]=float(record['output_t'])
    return out
