from config_paths import get_data_path
import pandas as pd
import numpy as np
import os
from pathlib import Path
from config_paths import get_src_base

# Configure paths.
base_dict_path = get_data_path('dict_v3_path')
input_file_path = "input/Land/Feed_pasture/Grass_feed_ratio_by_country_livestock.xlsx"
output_file_path = "input/Land/Feed_pasture/Grass_feed_ratio_by_country_livestock_refilled.xlsx"

# Define helpers.

def clean_m49_code(series):
    """Remove apostrophes from M49 codes and pad to three-digit strings."""
    # Remove apostrophes, convert to strings, trim, and pad leading zeros.
    s = series.astype(str).str.replace("'", "", regex=False).str.strip()
    s = s.str.replace(r"\.0+$", "", regex=True)
    return s.str.zfill(3)

def fill_crop_with_means(df, region_map_df):
    """
    Fill Crop by Species-Country using regional means, then world means.
    """
    # 1. Prepare regional mappings.
    region_map_clean = region_map_df[['M49_Country_Code', 'Region_agg2']].drop_duplicates().dropna(subset=['Region_agg2'])
    
    # Join Region_agg2 to the main table.
    df = df.merge(region_map_clean, on='M49_Country_Code', how='left')
    
    # 2. Calculate means from existing data only.
    # Regional means grouped by Species and Region_agg2
    region_means = df.groupby(['Species', 'Region_agg2'])['Crop'].transform('mean')
    
    # World means grouped by Species
    global_means = df.groupby(['Species'])['Crop'].transform('mean')
    
    # 3. Fill values.
    # Record missingness before filling.
    missing_before = df['Crop'].isna().sum()
    
    # First fill with regional means.
    df['Crop'] = df['Crop'].fillna(region_means)
    missing_after_region = df['Crop'].isna().sum()
    print(f"  - Filled {missing_before - missing_after_region} missing values using regional means")
    
    # Fill remaining gaps with world means.
    df['Crop'] = df['Crop'].fillna(global_means)
    missing_after_world = df['Crop'].isna().sum()
    print(f"  - Filled {missing_after_region - missing_after_world} missing values using global means")
    
    # Remove helper columns.
    df = df.drop(columns=['Region_agg2'])
    
    return df

# Main program

def main():
    print("Starting S0_27_grassfeed_ratio_refill.py ...")

    
    # 1. Read the dictionary and get valid countries.
    
    print(f"Step 1: Reading dictionary file {base_dict_path} ...")
    if not os.path.exists(base_dict_path):
        print(f"Error: file not found: {base_dict_path}")
        return

    df_region_info = pd.read_excel(base_dict_path, sheet_name='region')
    df_region_info['M49_Country_Code'] = clean_m49_code(df_region_info['M49_Country_Code'])

    # Select valid countries with Region_label_new != 'no'.
    valid_mask = (df_region_info['Region_label_new'].astype(str).str.lower() != 'no') & \
                 (df_region_info['Region_label_new'].notna())
    valid_countries = df_region_info.loc[valid_mask, 'M49_Country_Code'].unique()
    
    print(f"  - Selected {len(valid_countries)} valid country codes")

    
    # 2. Read grass feed ratios.
    
    print(f"Step 2: Reading input file {input_file_path} ...")
    if not os.path.exists(input_file_path):
        print(f"Error: input file not found: {input_file_path}")
        return

    # Read country_level_weighted.
    df_input = pd.read_excel(input_file_path, sheet_name='country_level_weighted')
    df_input['M49_Country_Code'] = clean_m49_code(df_input['M49_Country_Code'])
    
    # Optionally retain valid countries only, depending on the intended filtering.
    df_input = df_input[df_input['M49_Country_Code'].isin(valid_countries)]

    
    # 3. Build Species x Valid Countries combinations.
    
    print("Step 3: Building Cartesian product of Species and valid countries...")
    
    all_species = df_input['Species'].dropna().unique()
    print(f"  - Detected {len(all_species)} species: {all_species}")

    # Create a Species-Country MultiIndex.
    idx_product = pd.MultiIndex.from_product([all_species, valid_countries], names=['Species', 'M49_Country_Code'])
    
    # Set the index, deduplicate, then reindex.
    # Crop is the main target; other columns may be omitted or retained with NaNs.
    # Preserve all original columns for the final output file.
    df_indexed = df_input.set_index(['Species', 'M49_Country_Code'])
    
    # Keep the first row when a country-species pair is duplicated.
    df_indexed = df_indexed[~df_indexed.index.duplicated(keep='first')]
    
    # Reindexing adds dictionary countries absent from the input, with Crop initially NaN.
    df_full = df_indexed.reindex(idx_product).reset_index()
    
    print(f"  - Expanded row count: {len(df_full)} (expected {len(all_species)} * {len(valid_countries)})")

    
    # 4. Fill missing Crop values.
    
    print("Step 4: Filling missing Crop values (regional mean -> global mean)...")
    
    # Call the fill function.
    df_filled = fill_crop_with_means(df_full, df_region_info)
    
    # Check remaining NaNs, which may persist for species without any global data.
    final_nan_count = df_filled['Crop'].isna().sum()
    if final_nan_count > 0:
        print(f"  - Warning: {final_nan_count} crop rows still cannot be filled (no base data for species); filling with 0")
        df_filled['Crop'] = df_filled['Crop'].fillna(0)

    
    # 5. Calculate Grass.
    
    print("Step 5: Computing Grass column (Grass = 1 - Crop)...")
    
    df_filled['Grass'] = 1.0 - df_filled['Crop']
    
    # Optionally clip tiny precision errors below zero or above one, or preserve values as-is.
    # df_filled['Grass'] = df_filled['Grass'].clip(0, 1) # Optional.

    
    # 6. Save results.
    
    print(f"Step 6: Saving results to {output_file_path} ...")
    
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    
    with pd.ExcelWriter(output_file_path) as writer:
        df_filled.to_excel(writer, sheet_name='country_level_weighted', index=False)
        
    print("Processing complete.")

if __name__ == "__main__":
    main()
