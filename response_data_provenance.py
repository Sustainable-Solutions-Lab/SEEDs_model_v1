"""Content identities for response calibration inputs, cached by file metadata."""
from __future__ import annotations
from config_paths import get_data_path
from functools import lru_cache
import hashlib
import json
from pathlib import Path


@lru_cache(maxsize=64)
def _file_sha256(path: str, size: int, mtime_ns: int, ctime_ns: int) -> str:
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def file_content_sha256(path) -> str:
    """Identify the full workbook, including the donor graph and country proxy ledger."""
    file = Path(path).resolve()
    stat = file.stat()
    return _file_sha256(str(file), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def response_input_identity(paths=None) -> dict:
    if paths is None:
        from S2_0_load_data import DataPaths
        paths=DataPaths()
    from config_paths import get_input_base, get_src_base
    entries={name:Path(value) for name in ('dict_v3_path','elasticity_xlsx','income_sspdb_xlsx','population_wpp_csv',
        'production_faostat_csv','fbs_csv','trade_crops_xlsx','trade_forestry_csv','nonfood_balance_csv',
        'prices_csv','price_wedge_xlsx','luc_param_xlsx')
             if (value:=getattr(paths,name,None))}
    entries['demand_composition']=Path(get_data_path('demand_composition'))
    entries['shared_base_productivity']=Path(get_data_path('shared_base_productivity_v1_json'))
    cotton=Path(get_data_path('cotton_joint_20261201'))
    for name in ('manifest.json','base_joint_accounts.csv','conversions.csv'):
        entries['cotton_'+name]=cotton/name
    # BASE emissions are reused by downstream strategies. Source-derived
    # organic-soil parameters must invalidate that identity just as market
    # calibration does; hashing only the old workbook misses source-zero fixes.
    entries['organic_soil_gas_and_area']=Path(get_data_path('emissions_drained_organic_soils_e_all_data_noflag_csv'))
    entries['organic_soil_land_denominator']=Path(get_data_path('inputs_landuse_csv'))
    entries['organic_soil_parameter_workbook']=Path(get_data_path('soil_parameters_xlsx'))
    for module in ('organic_soil_reference.py','gsoil_emission_complete.py'):
        entries[module]=Path(__file__).resolve().parent/module
    nutrition=Path(get_data_path('nutrition'))
    for name in ('Nutrition_profile_recalculated_fromD0_food_demand.xlsx',
                 'Nutrition_profile_recalculated_fromD0_food_demand__new.xlsx',
                 'Nutrition_profile_rescaled.xlsx', 'EAT_Lancet_energy_share.xlsx'):
        entries[name]=nutrition/name
    result={}
    for name,path in entries.items():
        if path.is_file():
            stat=path.stat()
            result[name]={'path':str(path),'bytes':stat.st_size,
                'sha256':file_content_sha256(path)}
        else:
            result[name]={'path':str(path),'bytes':None,'sha256':'missing'}
    return result


def response_input_signature(paths=None) -> str:
    identity=response_input_identity(paths)
    contents={key:{k:v for k,v in value.items() if k!='path'} for key,value in identity.items()}
    return hashlib.sha256(json.dumps(contents,sort_keys=True).encode()).hexdigest()
