"""Source-attributed whole-group quality screens for diagnostic feed calibration.

These screens are deliberately labelled transfers when national age/production
cohort data are unavailable. They are not a complete feeding recommendation or
an amino-acid/mineral adequacy certificate. They never change physical supply.
"""
import math

KCAL_LB_TO_MJ_KG=0.004184/0.45359237
COMPLETE_FEED_DM=.90
POULTRY={'Chicken','Ducks','Turkeys'}
HERBIVORES={'Cattle','Buffalo','Sheep','Goats','Camel','Llamas','Horses','Asses','Mules'}
SUPPLEMENTS={'complements(aminoacids,minerals)','limestone','mineral_salt'}
ANIMAL_PRODUCTS={'fishmeal','meat_meal','dried_whey'}

def required_quality_nutrients(species):
    if species in HERBIVORES:return ['gross_energy','digestible_energy','protein','NDF','fat']
    if species=='Pigs':return ['protein_monogastric','pig_ME','CF','fat']
    if species in POULTRY:return ['protein_monogastric','chicken_ME','CF','fat']
    raise ValueError('No species quality screen: '+str(species))

def material_is_compatible(species,material,original_materials):
    """Eligibility is distinct from unknown nutrient values and resource caps."""
    if material in SUPPLEMENTS:return False  # separately reserved unchanged
    if species in HERBIVORES and material in ANIMAL_PRODUCTS|{'swill','soybean_oil','rapeseed_oil'}:return False
    if material in ANIMAL_PRODUCTS|{'swill'} and material not in original_materials:return False
    return True

def quality_bounds(species,commodity=None,*,poultry_CF=.05,pig_CF=.05,complete_feed_DM=COMPLETE_FEED_DM):
    if not .8<=complete_feed_DM<=1 or not 0<poultry_CF<1 or not 0<pig_CF<1:raise ValueError('Invalid quality-screen assumption')
    # All concentrations are per kg actual dry decision mass. As-fed primary
    # guidance is explicitly converted with one named complete-feed DM proxy.
    def b(n,lo,hi,source):return dict(nutrient=n,lower=lo,upper=hi,source_id=source)
    if species in ['Cattle','Buffalo']:
        return [b('protein',.075,1.,'OSU_E974_2025_rumen_maintenance_CP_screen_NOT_lactation_MP'),b('NDF',.25,1.,'NASEM2021_Table5_1_chemical_fibre_screen'),b('forage_NDF',.19,1.,'NASEM2021_Table5_1_forage_NDF_screen'),b('fat',0.,.07,'PSU_TMR_Table5_fat_upper_screen')]
    if species in ['Sheep','Goats','Camel','Llamas']:
        cp=.069 if species=='Goats' else .075
        source='PSU_NRC2007_goat_maintenance_CP6p9pctDM' if species=='Goats' else 'PSU_NRC2007_sheep_maintenance_CP7p5pctDM'
        if species in ['Camel','Llamas']:source+=';explicit_transfer_to_camelid_quality_not_production_requirement'
        # 50% energy DI is the predeclared lower quality scenario, not 50% TDN.
        return [b('protein',cp,1.,source),b('DI_floor',40.,80.,'IPCC2019_diet_energy_DI_0p50_quality_scenario_transfer'),b('NDF',.25,1.,'NASEM2021_cattle_chemical_fibre_screen_explicit_transfer'),b('forage_NDF',.19,1.,'NASEM2021_cattle_forage_NDF_screen_explicit_transfer'),b('fat',0.,.07,'PSU_cattle_TMR_fat_upper_explicit_transfer')]
    if species in ['Horses','Asses','Mules']:
        # NRC/IFAS maintenance hay quality at 2% BW intake; cross-equid and
        # ruminant-DE coefficient transfers remain explicit limitations.
        return [b('protein',.07,1.,'UF_IFAS_SS_AGR65_Table1_NRC2007_horse_maintenance7pctDM_transfer_other_equids'),b('digestible_energy',.85*KCAL_LB_TO_MJ_KG*1000,100.,'UF_IFAS_SS_AGR65_Table1_horse_maintenance0p85Mcal_lb;ration_DE_uses_ruminant_coefficient_proxy'),b('forage_share',.5,1.,'equid_quality_scenario_1pctBW_roughage_divided_by_source2pctBW_total_intake'),b('NDF',.25,1.,'UF_IFAS_horse_hay_NDF50pct_times_50pct_forage_quality_screen')]
    if species=='Pigs':
        return [b('protein_monogastric',.13/complete_feed_DM,1.,'UCANR_Swine_Table2_150plus_lb13pct_asfed_to_DM_'+str(complete_feed_DM)+';wholeherd_stage_transfer'),b('pig_ME',1450*KCAL_LB_TO_MJ_KG/complete_feed_DM,100.,'UMN_grow_finish_ME1450kcal_lb_asfed_to_DM_'+str(complete_feed_DM)+';wholeherd_stage_transfer'),b('CF',0.,pig_CF/complete_feed_DM,'UCANR_young_pig_CF5pct_asfed_wholeherd_transfer;alternative10pct_explicit_sensitivity'),b('fat',0.,.10,'diagnostic_mixed_pig_ration_fat10pctDM_quality_assumption_sensitivity_required')]
    if species in POULTRY:
        if species=='Chicken':
            if commodity=='Chickens, broilers':cp,energy,source=.20,1450,'MSU_P2559_PDF_broiler_finisher20pct_CP1450kcal_lb'
            elif commodity=='Chickens, layers':cp,energy,source=.16,1320,'MSU_P2559_PDF_layer16pct_CP1320kcal_lb'
            else:raise ValueError('Chicken product group must distinguish broiler and layer quality')
        elif species=='Ducks':cp,energy,source=.16,1300,'NCSU_duck_layer16pct_CP1300kcal_lb_explicit_wholeflock_transfer'
        else:cp,energy,source=.14,1300,'USDA_TN190NM4_turkey20to24wk14pct_CP90pctDM;ME_NCSU_duck1300kcal_lb_explicit_crossspecies_proxy'
        return [b('protein_monogastric',cp/complete_feed_DM,1.,source+';asfed_to_DM_'+str(complete_feed_DM)),b('chicken_ME',energy*KCAL_LB_TO_MJ_KG/complete_feed_DM,100.,source+';chicken_ingredient_ME_explicit_transfer_to_duck_turkey'),b('CF',0.,poultry_CF/complete_feed_DM,'poultry_CF5pct_asfed_quality_screen_vs8pct_sensitivity;source_Maine2017_feed_analysis_and_broiler_fibre_trials'),b('fat',0.,.10,'diagnostic_poultry_total_fat10pctDM_quality_assumption_sensitivity_required'),b('fishmeal_share',0.,.05,'University_Kentucky_Extension_Basic_Poultry_Nutrition_fishmeal5pct_inclusion_limit')]
    raise ValueError('No quality bounds for '+str(species))
