"""Organize the authorized raw_update_20261020 directory without editing source bytes.

Run before S0_59 and S0_60. Existing S01-S14 identifiers remain stable. Original
paths, SHA-256 and sizes are recorded before moves. Existing conflicting files
are never overwritten. The script is idempotent and does not touch main code.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import datetime

SOURCES = {
 'S01_GLEAM': ('GLEAM 2/3 documentation and 2015 country feed accounts', 'Country × animal × production system × feed category; intake is total kg DM per year, NOT per head. Production uses carcass/live weight or milk/egg weight. Grass and leaves includes cultivated material; preserve unresolved source splits. Country CSVs have 2015 reference year.', 'S0_59: GLEAM ledgers, shares, category crosswalk and product-allocation template', 'https://www.fao.org/gleam/; https://sustainable-solutions-lab.github.io/GLADE/livestock.html'),
 'S02_JRC_LAFO': ('JRC LAFO v2', 'Supplementary regional/country feed coefficients. Grazing includes cultivated forage. Land-footprint HS proxies are not physical feed-commodity mappings. Preserve original tables; do not use grazing fractions as permanent-pasture fractions.', 'S0_59: source tables and diet-closure diagnostics', 'https://doi.org/10.2760/967058'),
 'S03_Sandstrom': ('Sandstrom et al. 2022', 'Feed recipes, FCR, nutritional parameters, residues and aquafeed. Recipe duplicates and incomplete sums are reported, not silently normalized. Author R code is retained as source and is not executed.', 'S0_59: selected ZIP tables, recipe diagnostics and parameter tables', 'https://doi.org/10.1038/s43016-022-00589-6'),
 'S04_Karlsson': ('Karlsson et al. 2021', 'European baseline 2014-2016. Keep consumption flows EU_dom, EU_imp, RoW_imp; exclude exports from consumption. Raw DM parameter values use percent despite the DM, kg label.', 'S0_59: baseline feed composition and independent DM-total reconciliation', 'https://doi.org/10.1038/s43016-020-00203-7'),
 'S05_IFEEDER': ('IFEEDER US feed reports', '2020 report covers 2019 and includes two 2020 estimated cases on PDF pages 198-199. Short tons require multiplication by 0.90718474 to metric tonnes. Neither case is a full grazing-intake inventory; do not average scenarios.', 'S0_59: table-extraction queue; source PDFs retained for review', 'https://www.ifeeder.org/research/feed-ingredient-consumption-report/'),
 'S06_Heinke': ('Heinke livestock production and water use', 'Regional comparative evidence; table_S4 is not annual intake per animal. Preserve original species, production-system and temporal definitions.', 'S0_59: table_S4 reference extract', 'See retained source_metadata/heinke.json'),
 'S08_Mekonnen': ('Mekonnen and Hoekstra', '1996-2005 supplementary material; historical comparison only. Do not label it as 2020 national rations.', 'Source documentation; no automatic promotion', 'See source appendices'),
 'S10_FAOSTAT': ('FAOSTAT balances, supply-utilization and land use', 'SCL raw ingredients use tonnes; FBS aggregates use 1000 tonnes. These are alternative/accounting views, not additive totals. Extract 2015 and 2020 with element and item codes; retain production, trade, processing and non-feed uses.', 'S0_59: national feed and utilization ledgers; land source table', 'https://www.fao.org/faostat/en/#data'),
 'S11_GLOBIOM': ('GLOBIOM training documentation', 'Methodological reference, not a complete country-ration dataset.', 'Documentation only', 'See retained training PDFs'),
 'S12_ILRI_IMPACT': ('ILRI IMPACT feed parameters', 'Filtered sheet already used by earlier preprocessing. Keep feed forms and original units; Past_PH is carbon production per area, not consumed pasture DM.', 'S0_59: feed nutrient parameters with row provenance', 'See retained source_metadata/impact.json'),
 'S13_NANP': ('NANP access record', 'Metadata/access note only; no numerical database was supplied in this package.', 'Documentation only', 'See source_metadata/nanp.json'),
 'S14_Govoni': ('Govoni et al. 2024', 'Data sheet contains DM and processing parameters. Dry_matter and Mass_fraction are already fractions. Alternative processing forms are not simultaneous coproduct yields; processing throughput and other uses remain necessary.', 'S0_59: feed-material parameters; processing candidates', 'https://doi.org/10.1038/s41597-024-04264-2'),
 'S15_LUIcube_2020': ('2020 land-use intensity and harvested NPP', 'GL-notrees and GL-owl grazing layers are separate grazing land categories. GL-owlwood is wood harvest and must not enter feed. Area is km2 per pixel; HANPPharv is tonnes C per pixel. The source script uses 0.5 t C per t biomass; harvest/loss and consumed-feed boundaries must still be reconciled.', 'S0_60: grid metadata and national extensive totals; no automatic effective-DM conversion', 'https://doi.org/10.1038/s41597-025-04788-1; https://zenodo.org/records/14222930'),
 'S16_EarthStat_Monfreda': ('Global Harvested Area and Yield for 175 Crops', 'Monfreda et al. 2008, circa 2000 (1997-2003). Yield rasters are tonnes per harvested hectare, not necessarily DM. Crop-specific harvested-area weights are needed for national production-weighted yields.', 'S0_60: selected forage yield diagnostics and available-grid inventory', 'https://doi.org/10.1029/2007GB002947'),
 'S17_Hayek_2024': ('Carbon opportunity areas in global beef pastures', 'Keep published area, AGB, potential vegetation and carbon-response layers distinct. AGB is not consumed forage unless utilization is documented. Country masks with shared geographical IDs must not be assigned twice.', 'S0_60: national AGB/area reconciliation and source-band metadata', 'https://zenodo.org/records/12688280'),
 'S18_Copernicus_LC_2020': ('Copernicus global land cover 2020', '300 m categorical LCCS map. Grassland land cover is not identical to FAOSTAT permanent pasture. Mosaic classes are retained; no arbitrary fractional splitting into model land stocks.', 'S0_60: NetCDF geometry, classes and optional national class-area diagnostics', 'https://cds.climate.copernicus.eu/datasets/satellite-land-cover'),
 'S19_Roebroek_TCC': ('Potential tree cover under current and future climate scenarios', 'Current-climate tree cover carrying capacity (%), World Eckert IV equal-area projection. The supplied band declares scale=0.01 and offset=0 in GDAL_METADATA; mask raw NoData=-1 before scaling. Stored integers are not percentages. It is a suitability indicator, not available afforestation area. Biome/land-source/exclusion masks and an explicit criterion are still required.', 'S0_60: projection- and band-scale-aware raster checks; no automatic eligible-area filling', 'https://doi.org/10.1038/s41597-025-04408-y'),
 'S20_Eurostat_Forage': ('Eurostat crop production statistics', 'Preserve crop, measure, geography, year and quality flags. Harvested/production area, main area, production and yield are distinct measures. Green-mass yields require feed-specific DM conversion.', 'S0_59: 2015/2020 forage observations and matched production-area ratios', 'https://ec.europa.eu/eurostat/databrowser/view/apro_cpsh1/default/table'),
 'S21_USDA_Crop_2020': ('USDA Crop Production 2020 Summary', 'US hay and silage production, area and yield; separate hay types and short-ton/acre units. PDF table extraction must be checked against the original before model use.', 'S0_59: table-extraction queue with unit conversions', 'https://www.nass.usda.gov/Publications/Todays_Reports/'),
 'S22_Piipponen_2022': ('Global grazing carrying capacity', 'Country time series 2001-2015 and reference-period summaries. Animal units and potential carrying capacity are not realized livestock intake or 2020 country-specific pasture yields.', 'S0_59: source-year-preserving country tables', 'https://zenodo.org/records/6366896'),
 'S23_Smerald_Residues': ('Global crop residue production and uses', '2020 animal_usage combines feeding and bedding. Keep these distinct from feed-only intake. Extensive Mg per grid cell is summed, not multiplied by cell area. Preserve removal/other-use boundaries.', 'S0_59: mass-conserving national 2020 residue accounts and source RPR', 'https://zenodo.org/records/7843730; original KIT metadata retained'),
 'S24_Sahlin_2024': ('Sahlin et al. 2024 supplementary data', 'Scenario grass supply and ecological constraints; not observed 2020 intake. Combined geographies remain unresolved instead of being copied to each country.', 'S0_59: scenario reference table', 'https://doi.org/10.1038/s41893-024-01398-4'),
 'S25_SEEDS_Reference': ('SEEDS geographical and commodity reference snapshots', 'Project reference only, not independent observations. Keep country codes, mask identities and current effective commodity definitions separate. Oilpalm internal key represents Other oilcrops after the latest account repair.', 'S0_59/S0_60: geographical crosswalks and model-interface comparison', 'Local project sources and source hashes'),
}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root',type=Path)
    parser.add_argument('--apply',action='store_true',help='Execute the recorded safe organization plan')
    args=parser.parse_args()
    code=Path(__file__).resolve().parent
    feed=code/'input/Land/Feed_pasture'
    raw=args.raw_root or feed/'raw_update_20261020'
    old=raw/'global_livestock_feed_original_data'
    actions=[]
    def move(src,dst):
        if src.exists():
            if src.is_dir():
                for f in sorted(src.rglob('*')):
                    if f.is_file(): actions.append(('move',f,dst/f.relative_to(src)))
            else: actions.append(('move',src,dst))
    if old.exists():
        for p in old.iterdir():
            move(p,raw/p.name if p.is_dir() and p.name.startswith('S') else raw/'_metadata/legacy_bundle'/p.name)
    for n in ['intakes.csv','production.csv','ruminants_feed_codes.csv','feed_items_categories.xlsx']:
        move(raw/n,raw/'S01_GLEAM/country_2015'/n)
    for p in list(raw.glob('2020*GL*.tif')): move(p,raw/'S15_LUIcube_2020'/p.name)
    move(raw/'scripts_GL_HANPPharv',raw/'S15_LUIcube_2020/scripts_GL_HANPPharv')
    move(raw/'Monfreda_YieldPerHectare',raw/'S16_EarthStat_Monfreda/Monfreda_YieldPerHectare')
    move(raw/'METADATA_Monfreda_YieldPerHectare.pdf',raw/'S16_EarthStat_Monfreda/METADATA_Monfreda_YieldPerHectare.pdf')
    for p in list(raw.glob('pastures_coi_*.tif')): move(p,raw/'S17_Hayek_2024'/p.name)
    move(raw/'README_pastures_coi.txt',raw/'S17_Hayek_2024/README_pastures_coi.txt')
    for p in list(raw.glob('C3S-LC-*.nc')): move(p,raw/'S18_Copernicus_LC_2020'/p.name)
    for n in ['tcc_current_climate.tif','README_tcc_current_climate.md']: move(raw/n,raw/'S19_Roebroek_TCC'/n)
    move(raw/'estat_apro_cpsh1_en.csv',raw/'S20_Eurostat_Forage/estat_apro_cpsh1_en.csv')
    move(raw/'USDA 2020 Crop Production Summary.pdf',raw/'S21_USDA_Crop_2020/USDA_2020_Crop_Production_Summary.pdf')
    move(raw/'SUA_Crops_Livestock_E_All_Data_(Normalized)',raw/'S10_FAOSTAT/SUA_Crops_Livestock_E_All_Data_(Normalized)')
    legacy=feed/'candidates_20261019/raw'
    copies={
        legacy/'fao/Inputs_LandUse_E_All_Data_(Normalized).zip':raw/'S10_FAOSTAT/land_use/Inputs_LandUse_E_All_Data_(Normalized).zip',
        legacy/'kit/crop_residue_usage_mean.nc':raw/'S23_Smerald_Residues/crop_residue_usage_mean.nc',
        legacy/'zenodo_7843730/input_data.zip':raw/'S23_Smerald_Residues/input_data.zip',
        legacy/'sahlin/41893_2024_1398_MOESM3_ESM.xlsx':raw/'S24_Sahlin_2024/41893_2024_1398_MOESM3_ESM.xlsx',
        legacy/'project_reference/country_masks_and_dictionary.json':raw/'S25_SEEDS_Reference/country_masks_and_dictionary.json',
        code/'src/dict_v3.xlsx':raw/'S25_SEEDS_Reference/dict_v3_snapshot.xlsx',
        code/'input/Manure_Stock/Environment_LivestockManure_with_ratio.csv':raw/'S25_SEEDS_Reference/Environment_LivestockManure_with_ratio.csv',
    }
    for p in (legacy/'zenodo_6366896/extracted').glob('Sheet*.csv'): copies[p]=raw/'S22_Piipponen_2022'/p.name
    for p in (feed/'candidates_20261019/metadata').glob('*download*.json'):
        copies[p]=raw/'_metadata/earlier_download_records'/p.name
    for src,dst in copies.items():
        if src.exists(): actions.append(('copy',src,dst))
    records=[]
    for operation,src,dst in actions:
        digest=sha(src)
        if dst.exists() and sha(dst)!=digest: raise FileExistsError(f'Conflicting destination: {dst}')
        records.append(dict(operation=operation,source=str(src),destination=str(dst),size=src.stat().st_size,sha256=digest))
    print(json.dumps({'planned_files':len(records),'bytes':sum(r['size'] for r in records),'apply':args.apply}),flush=True)
    if not args.apply:return
    meta=raw/'_metadata';meta.mkdir(parents=True,exist_ok=True)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    plan=meta/f'organization_{stamp}.json'
    plan.write_text(json.dumps({'status':'planned','files':records},indent=2),encoding='utf-8')
    for r in records:
        src,dst=Path(r['source']),Path(r['destination']);dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():
            if r['operation']=='move': shutil.move(str(src),str(dst))
            else: shutil.copy2(src,dst)
        # An identical collision leaves the original in place and is recorded.
        if sha(dst)!=r['sha256']:raise IOError(f'Post-organization hash mismatch: {dst}')
        r['verified']=True
    for p in sorted(raw.rglob('*'),key=lambda x:len(x.parts),reverse=True):
        if p.is_dir() and (old==p or old in p.parents or p.name in ['Monfreda_YieldPerHectare','scripts_GL_HANPPharv','SUA_Crops_Livestock_E_All_Data_(Normalized)']):
            try:
                if not any(p.iterdir()):p.rmdir()
            except PermissionError:
                # OneDrive may retain a protected empty directory. Source bytes
                # have already moved and passed the destination hash check.
                pass
    plan.write_text(json.dumps({'status':'completed','files':records},indent=2),encoding='utf-8')
    for previous in meta.glob('organization_*.json'):
        ledger=json.loads(previous.read_text(encoding='utf-8'))
        if ledger.get('status')=='planned':
            for entry in ledger['files']:
                dst=Path(entry['destination'])
                if not dst.exists() or sha(dst)!=entry['sha256']:
                    raise IOError(f'Incomplete earlier organization: {dst}')
                entry['verified']=True
            ledger['status']='completed_after_verified_resume'
            previous.write_text(json.dumps(ledger,indent=2),encoding='utf-8')
    registry=[]
    for name,(title,boundary,processor,url) in SOURCES.items():
        d=raw/name;d.mkdir(exist_ok=True)
        text=f'# {name}: {title}\n\n## Scope and units\n\n{boundary}\n\n## Preprocessing\n\n{processor}.\n\nRun the S0 entry points from the repository root. Generated tables go to `verified_20261020/supplemental`; raw bytes are unchanged. Source parameters may be numerically validated without satisfying the main-model input contract. No script marks the bundle reviewed.\n\n## Source\n\n{url}\n'
        (d/'README_SEEDS.md').write_text(text,encoding='utf-8')
        registry.append(dict(source_id=name.split('_')[0],directory=name,title=title,boundary=boundary,processor=processor,url=url))
    (meta/'source_registry.json').write_text(json.dumps(registry,ensure_ascii=False,indent=2),encoding='utf-8')
    (raw/'README.md').write_text('# SEEDS Raw Reference Directory\n\nRetains the original S01-S14 numbering; S07 and S09 were not supplied in the original bundle and remain unassigned rather than missing downloads. New sources use S15-S25. Each directory README_SEEDS.md documents units, purpose, and processing entrypoints.\n\n1. `S0_58_organize_feed_pasture_raw.py --apply`: organize directories without changing raw bytes.\n2. `S0_59_prepare_feed_reference_tables.py`: process tables while preserving provenance, years, and unresolved mappings.\n3. `S0_60_prepare_feed_land_rasters.py`: inspect spatial rasters and reproducible country summaries.\n\nOrganization records are stored in `_metadata/organization_*.json` with original paths, new paths, sizes, and SHA-256 digests. Full source registry is in `_metadata/source_registry.json`. The main model and CFG are not modified by this workflow.\n',encoding='utf-8')
    print(json.dumps({'status':'completed','source_directories':len(registry),'verified_files':len(records),'manifest':str(plan)}),flush=True)

if __name__=='__main__':main()
