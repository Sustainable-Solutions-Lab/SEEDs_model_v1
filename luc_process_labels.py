"""Directional LUC labels matching the user-reviewed 2026-11-04 dictionary.

Flow identity determines future labels, independently of the sign of a carbon
flux. Only legacy historical net De/Reforestation records need a sign-based
label bridge; that bridge preserves the reported value and records its basis.
"""
import pandas as pd

DIRECTION_LABELS = {
    'forest_to_cropland': ('Deforestation_crop', 'Deforestation_crop area'),
    'forest_to_pasture': ('Deforestation_pasture', 'Deforestation_pasture area'),
    'cropland_to_forest': ('Reforestation_crop', 'Reforestation_crop area'),
    'pasture_to_forest': ('Reforestation_pasture', 'Reforestation_pasture area'),
    'cropland_to_othernat': ('Agland abandonment_crop', 'Ag land abandonment_crop area'),
    'pasture_to_othernat': ('Agland abandonment_pasture', 'Ag land abandonment_pasture area'),
    'grassland_to_cropland': ('Pasture_to_crop', 'Pasture_to_crop area'),
    'cropland_to_grassland': ('Crop_to_pasture', 'Crop_to_pasture area'),
    'nonforest_to_cropland': ('Othernat_to_crop', 'Othernat_to_crop area'),
    'nonforest_to_grassland': ('Othernat_to_pasture', 'Othernat_to_pasture area'),
    'nonforest_to_forest': ('Othernat_to_forest', 'Othernat_to_forest area'),
}
ITEM_BY_PROCESS = dict(DIRECTION_LABELS.values())
FOREST_CONVERSION_PROCESSES = {
    'Deforestation_crop', 'Deforestation_pasture',
    'Reforestation_crop', 'Reforestation_pasture',
}
LEGACY_FOREST_PROCESSES = {'De/Reforestation_crop', 'De/Reforestation_pasture'}
CROP_ALLOCATION_PROCESSES = {
    'Deforestation_crop', 'Reforestation_crop', 'Agland abandonment_crop',
    'Pasture_to_crop', 'Crop_to_pasture', 'Othernat_to_crop',
    'De/Reforestation_crop', 'Ag land abandonment_crop', 'Grassland conversion_crop',
}
PASTURE_ALLOCATION_PROCESSES = {
    'Deforestation_pasture', 'Reforestation_pasture', 'Agland abandonment_pasture',
    'Othernat_to_pasture', 'De/Reforestation_pasture', 'Ag land abandonment_pasture',
}


def validate_luc_dictionary(path, *, other_afforestation=False):
    """Validate the external classification once at the scenario entry point."""
    from runtime_data_cache import read_excel_cached
    table = read_excel_cached(path, sheet_name='Emis_item')
    required = {'Process', 'Item_Emis', 'GHG', 'Item_Cat1'}
    if not required <= set(table):
        raise ValueError('LUC dictionary is missing required classification columns')
    expected = {process: item for process, item in ITEM_BY_PROCESS.items()
                if other_afforestation or process != 'Othernat_to_forest'}
    for process, item in expected.items():
        selected = table.loc[table.Process.eq(process)]
        if (len(selected) != 1 or selected.iloc[0].Item_Emis != item or
                selected.iloc[0].GHG != 'CO2' or selected.iloc[0].Item_Cat1 != 'LUC'):
            raise ValueError(f'LUC dictionary direction is missing or inconsistent: {process}/{item}')
    return {process: dict(item=item, ghg='CO2', category='LUC')
            for process, item in expected.items()}


def normalize_historical_labels(frame):
    """Re-label old signed net observations, without inventing gross flows."""
    result = frame.copy()
    for suffix in ('crop', 'pasture'):
        selected = result.Process.eq('De/Reforestation_' + suffix)
        if not selected.any():
            continue
        values = pd.to_numeric(result.loc[selected, 'value'], errors='raise')
        if not values.notna().all():
            raise ValueError('Missing historical net LUC value; cannot classify its direction')
        result.loc[selected, 'Process'] = values.map(
            lambda value: ('Reforestation_' if value < 0 else 'Deforestation_') + suffix)
        if 'Item' in result:
            result.loc[selected, 'Item'] = result.loc[selected, 'Process'].map(ITEM_BY_PROCESS)
    result.attrs['historical_process_label_basis'] = (
        'Legacy net De/Reforestation observations split by reported sign for labels only; '
        'values unchanged; not observed gross deforestation/reforestation.')
    return result
