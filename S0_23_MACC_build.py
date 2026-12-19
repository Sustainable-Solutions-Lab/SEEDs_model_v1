import pandas as pd
import os


# 1. Paths and configuration

# Input files
INPUT_FILE = 'input/Price_Cost/Cost/macc_results_raw_AGRICULTURE.csv'

# Output file configuration
# Combined CSV path
OUTPUT_CSV = 'input/Price_Cost/Cost/MACC_Final_Data.csv'
# Target year must be filtered to prevent duplicate accumulation.
TARGET_YEAR = 2030 


# 2. Matching dictionary, unchanged

ag_mapping_rules = {
    'enteric': 'Enteric fermentation',
    '3nop': 'Enteric fermentation',
    'asparagopsis': 'Enteric fermentation',
    'red algae': 'Enteric fermentation',
    'propionate': 'Enteric fermentation',
    'antimethanogen': 'Enteric fermentation',
    'antibiotics': 'Enteric fermentation',
    'bst': 'Enteric fermentation', 
    'feed conversion': 'Enteric fermentation',
    'grazing': 'Enteric fermentation', 
    'masks': 'Enteric fermentation',
    'vaccine': 'Enteric fermentation',
    'breeding': 'Enteric fermentation',
    'lipid': 'Enteric fermentation',
    'digester': 'Manure management', 
    'lagoon': 'Manure management',
    'dairy production rng': 'Manure management',
    'swine production rng': 'Manure management',
    'manure management': 'Manure management',
    'biodigester': 'Manure management',
    'gas': 'Manure management', 
    'flare': 'Manure management',
    'separator': 'Manure management',
    'compost': 'Manure management',
    'acidification': 'Manure management',
    'rice': 'Rice cultivation',
    'midseason drainage': 'Rice cultivation',
    'wetting': 'Rice cultivation', 
    'flooding': 'Rice cultivation',
    'dry-seeding': 'Rice cultivation',
    'sulfate': 'Rice cultivation',
    'hybrid': 'Rice cultivation',
    'fertilizer': 'Synthetic fertilizers', 
    'nitrification': 'Synthetic fertilizers',
    'urea': 'Synthetic fertilizers',
    'auto fertilization': 'Synthetic fertilizers',
    'synthetic': 'Synthetic fertilizers',
    'residue': 'Crop residues', 
    'tillage': 'Crop residues',
    'no till': 'Crop residues', 
    'till': 'Crop residues',
    'cover crop': 'Crop residues', 
    'cropping': 'Crop residues',
    'legume': 'Crop residues', 
    'biochar': 'Crop residues', 
    'application': 'Manure applied to soils',
    'spread': 'Manure applied to soils',
    'injection': 'Manure applied to soils',
    'drained': 'Drained organic soils',
    'organic soil': 'Drained organic soils',
    'water table': 'Drained organic soils',
    'burning': 'Burning crop residues',
    'reforestation': 'Reforestation_crop', 
    'afforestation': 'Reforestation_crop',
    'forest': 'Reforestation_crop',
    'silvopasture': 'Reforestation_pasture'
}

def match_ag_tech(tech_name):
    tech_lower = str(tech_name).lower()
    if 'burning' in tech_lower:
        return 'Burning crop residues'
    for keyword, process in ag_mapping_rules.items():
        if keyword in tech_lower:
            return process
    if 'manure' in tech_lower:
        return 'Manure management'
    return 'Other'


# 3. Main program logic

if __name__ == "__main__":
    # 1. Read files.
    print(f"Reading file: {INPUT_FILE}")
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")
        
    df_macc = pd.read_csv(INPUT_FILE)
    
    # 2. Clean and rename.
    df_macc.columns = df_macc.columns.str.strip()
    rename_dict = {
        'tech_long': 'Technology',
        'q_total': 'Reduction_potential',
        'p': 'Unit_Cost'
    }
    df_macc.rename(columns=rename_dict, inplace=True)
    
    # 3. Filter years.
    if 'year' in df_macc.columns:
        print(f"Filtering year: {TARGET_YEAR}")
        df_filtered = df_macc[df_macc['year'] == TARGET_YEAR].copy()
    else:
        print("Warning: 'year' column not found; using all data.")
        df_filtered = df_macc.copy()
        
    # 4. Match Process.
    df_filtered['Process'] = df_filtered['Technology'].apply(match_ag_tech)
    
    # Determine the country column.
    country_col = 'country' if 'country' in df_filtered.columns else 'country_code'
    print(f"Detected country column: {country_col}")

    # 5. Generate the combined CSV.
    # Aggregate by country, Process, and Technology.
    macc_all = df_filtered.groupby([country_col, 'Process', 'Technology']).agg({
        'Reduction_potential': 'sum',
        'Unit_Cost': 'mean'
    }).reset_index()
    
    # Sort by country then cost for readable CSV output.
    macc_all = macc_all.sort_values(by=[country_col, 'Unit_Cost'])
    
    # Calculate cumulative abatement within each country for the CSV.
    macc_all['Cumulative_Reduction'] = macc_all.groupby(country_col)['Reduction_potential'].cumsum()
    
    print(f"Saving country summary CSV to: {OUTPUT_CSV}")
    macc_all.to_csv(OUTPUT_CSV, index=False)
