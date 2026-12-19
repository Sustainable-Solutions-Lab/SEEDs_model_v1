from config_paths import get_data_path
import pandas as pd
import numpy as np
import io
import os
from pathlib import Path
from config_paths import get_src_base

# Configure paths.
base_dict_path = get_data_path('dict_v3_path')
input_file_path = "input/Land/Feed_pasture/Feed_need_per_head_by_country_livestcok.xlsx"
output_file_path = "input/Land/Feed_pasture/Feed_need_per_head_by_country_livestcok_refilled.xlsx"

# Define helpers.

def clean_m49_code(series):
    """Remove apostrophes from M49 codes and pad to three-digit strings."""
    s = series.astype(str).str.replace("'", "", regex=False).str.strip()
    s = s.str.replace(r"\.0+$", "", regex=True)
    return s.str.zfill(3)

def fill_hierarchy(df, year_cols, region_map_df, level_cols):
    """
    General fill order: adjacent years -> regional mean -> world mean.
    """
    df['M49_Country_Code'] = clean_m49_code(df['M49_Country_Code'])
    region_map_df['M49_Country_Code'] = clean_m49_code(region_map_df['M49_Country_Code'])

    # 1. Fill from adjacent years.
    df[year_cols] = df[year_cols].replace(0, np.nan)
    df[year_cols] = df[year_cols].ffill(axis=1).bfill(axis=1)
    
    # Join regional information.
    region_map_clean = region_map_df.drop_duplicates(subset=['M49_Country_Code'])
    df = df.merge(region_map_clean, on='M49_Country_Code', how='left')
    
    # 2. Fill with regional means.
    region_group_cols = level_cols + ['Region_agg2']
    region_means = df.groupby(region_group_cols)[year_cols].transform('mean')
    df[year_cols] = df[year_cols].fillna(region_means)
    
    # 3. Fill with world means.
    global_means = df.groupby(level_cols)[year_cols].transform('mean')
    df[year_cols] = df[year_cols].fillna(global_means)
    
    if 'Region_agg2' in df.columns:
        df = df.drop(columns=['Region_agg2'])
        
    return df

def apply_proxies(df, year_cols, proxy_rules, level_col='Species', multiply_factor=True):
    """
    Apply substitution rules.
    """
    match_cols = ['M49_Country_Code']
    has_crop = 'Crop' in df.columns
    if has_crop:
        match_cols.append('Crop')
    
    lookup_cols = [level_col] + match_cols
    df_lookup = df.set_index(lookup_cols)[year_cols]
    df_lookup = df_lookup[~df_lookup.index.duplicated(keep='first')]

    print(f"  Applying fallback rules (matching columns: {lookup_cols})...")

    for target, (source, factor) in proxy_rules.items():
        target_mask = (df[level_col] == target)
        data_matrix = df.loc[target_mask, year_cols]
        is_missing = (data_matrix.isna().all(axis=1)) | (data_matrix.sum(axis=1) == 0)
        
        target_indices = data_matrix.index[is_missing]
        
        if len(target_indices) > 0:
            # Explicitly report whether a factor was applied.
            status_msg = f"factor {factor}" if multiply_factor else "factor ignored (structure only)"
            print(f"    Rule: {target} <- {source} ({status_msg}), processing {len(target_indices)} missing rows")

        for idx in target_indices:
            current_row = df.loc[idx]
            country = current_row['M49_Country_Code']
            
            if has_crop:
                crop = current_row['Crop']
                key = (source, country, crop)
            else:
                key = (source, country)
            
            if key in df_lookup.index:
                source_values = df_lookup.loc[key].values
                if source_values.ndim > 1:
                    source_values = source_values[0]

                if multiply_factor:
                    source_values = source_values * factor
                
                df.loc[idx, year_cols] = source_values

    return df

# Main program

print("Starting processing...")

# 1. Read dict_v3 and select countries.
print("Step 1: Reading dictionary and filtering valid countries...")
df_region_info = pd.read_excel(base_dict_path, sheet_name='region')
df_region_info['M49_Country_Code'] = clean_m49_code(df_region_info['M49_Country_Code'])

valid_mask = (df_region_info['Region_label_new'].astype(str).str.lower() != 'no') & \
             (df_region_info['Region_label_new'].notna())
valid_countries = df_region_info.loc[valid_mask, 'M49_Country_Code'].unique()

print(f"Selected {len(valid_countries)} valid country codes.")
region_map_clean = df_region_info[['M49_Country_Code', 'Region_agg2']].drop_duplicates().dropna(subset=['Region_agg2'])

temp_df = pd.read_excel(input_file_path, sheet_name='total_kgDM_per_head', nrows=1)
year_cols = [c for c in temp_df.columns if str(c).startswith('Y')]

# Step 2: process total_kgDM_per_head.
print("Step 2: Processing total_kgDM_per_head (total requirement)...")
df_total = pd.read_excel(input_file_path, sheet_name='total_kgDM_per_head')
df_total['M49_Country_Code'] = clean_m49_code(df_total['M49_Country_Code'])
df_total = df_total[df_total['M49_Country_Code'].isin(valid_countries)]

# Expand to Cartesian combinations.
all_species = df_total['Species'].unique()
idx_product = pd.MultiIndex.from_product([all_species, valid_countries], names=['Species', 'M49_Country_Code'])
df_total_indexed = df_total.set_index(['Species', 'M49_Country_Code'])
df_total_indexed = df_total_indexed[~df_total_indexed.index.duplicated(keep='first')]
df_total_full = df_total_indexed.reindex(idx_product).reset_index()

# Fill.
df_total_filled = fill_hierarchy(df_total_full, year_cols, region_map_clean, level_cols=['Species'])

# Substitution rules: Total requires a scaling factor.
proxy_rules_total = {
    'geese_guinea': ('turkeys', 1.0),
    'dairy_buffalo': ('dairy_cattle', 1.0),
    'meat_buffalo': ('meat_cattle', 1.0),
    'llamas': ('horse', 1.0),
    'dairy_sheep': ('dairy_cattle', 0.7),
    'meat_sheep': ('meat_cattle', 0.7),
    'dairy_goat': ('dairy_cattle', 0.7),
    'meat_goat': ('meat_cattle', 0.7)
}
# multiply_factor=True applies the 0.7 factor here.
df_total_final = apply_proxies(df_total_filled, year_cols, proxy_rules_total, level_col='Species', multiply_factor=True)
df_total_final[year_cols] = df_total_final[year_cols].fillna(0)

# Step 3: process kgDM_per_head_crop.
print("Step 3: Processing kgDM_per_head_crop (normalization and gap-filling)...")
df_crop = pd.read_excel(input_file_path, sheet_name='kgDM_per_head_crop')
df_crop['M49_Country_Code'] = clean_m49_code(df_crop['M49_Country_Code'])
df_crop = df_crop[df_crop['M49_Country_Code'].isin(valid_countries)]

all_crops = df_crop['Crop'].unique()
idx_product_crop = pd.MultiIndex.from_product([all_species, valid_countries, all_crops], 
                                              names=['Species', 'M49_Country_Code', 'Crop'])

df_crop_indexed = df_crop.set_index(['Species', 'M49_Country_Code', 'Crop'])
df_crop_indexed = df_crop_indexed[~df_crop_indexed.index.duplicated(keep='first')]
df_crop_full = df_crop_indexed.reindex(idx_product_crop).fillna(0).reset_index()

# 3.1 Normalize.
group_sums = df_crop_full.groupby(['Species', 'M49_Country_Code'])[year_cols].transform('sum')
df_crop_shares = df_crop_full.copy()
df_crop_shares[year_cols] = df_crop_full[year_cols] / group_sums.replace(0, np.nan)

# 3.2 Fill.
df_shares_filled_list = []
for crop in all_crops:
    subset = df_crop_shares[df_crop_shares['Crop'] == crop].copy()
    subset_filled = fill_hierarchy(subset, year_cols, region_map_clean, level_cols=['Species'])
    df_shares_filled_list.append(subset_filled)

df_crop_shares_filled = pd.concat(df_shares_filled_list, ignore_index=True)

# 3.3 Normalize again.
group_sums_2 = df_crop_shares_filled.groupby(['Species', 'M49_Country_Code'])[year_cols].transform('sum')
df_crop_shares_final = df_crop_shares_filled.copy()
df_crop_shares_final[year_cols] = df_crop_shares_filled[year_cols] / group_sums_2.replace(0, np.nan)

# 3.4 Fill composition using proxies.
# Explicitly set the factor to 1.0 to avoid scaling normalized composition.
proxy_rules_crop = {k: (v[0], 1.0) for k, v in proxy_rules_total.items()}

# multiply_factor=False already protects against scaling; updating the dictionary makes this clearer.
df_crop_shares_final = apply_proxies(df_crop_shares_final, year_cols, proxy_rules_crop, level_col='Species', multiply_factor=False)

# 3.5 Maize fallback
df_crop_shares_final[year_cols] = df_crop_shares_final[year_cols].fillna(0)
sums_final = df_crop_shares_final.groupby(['Species', 'M49_Country_Code'])[year_cols].transform('sum')
zero_mask = (sums_final.sum(axis=1) == 0)
maize_mask = (df_crop_shares_final['Crop'] == 'Maize (corn)')
df_crop_shares_final.loc[zero_mask & maize_mask, year_cols] = 1.0
df_crop_shares_final[year_cols] = df_crop_shares_final[year_cols].fillna(0)

# Step 4: process dm_conversion_coefficients.
print("Step 4: Processing dm_conversion_coefficients...")
df_coeff = pd.read_excel(input_file_path, sheet_name='dm_conversion_coefficients')
df_coeff['M49_Country_Code'] = clean_m49_code(df_coeff['M49_Country_Code'])

idx_product_coeff = pd.MultiIndex.from_product([all_crops, valid_countries], names=['Crop', 'M49_Country_Code'])
df_coeff_indexed = df_coeff.set_index(['Crop', 'M49_Country_Code'])
df_coeff_indexed = df_coeff_indexed[~df_coeff_indexed.index.duplicated(keep='first')]
df_coeff_full = df_coeff_indexed.reindex(idx_product_coeff).reset_index()

df_coeff_filled = fill_hierarchy(df_coeff_full, year_cols, region_map_clean, level_cols=['Crop'])
df_coeff_filled[year_cols] = df_coeff_filled[year_cols].fillna(0)

# Step 5: save.
print(f"Step 5: Saving results to {output_file_path}")
os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
with pd.ExcelWriter(output_file_path) as writer:
    df_total_final.to_excel(writer, sheet_name='total_kgDM_per_head', index=False)
    df_crop_shares_final.to_excel(writer, sheet_name='kgDM_per_head_crop_shares', index=False)
    df_coeff_filled.to_excel(writer, sheet_name='dm_conversion_coefficients', index=False)

print("All done.")
