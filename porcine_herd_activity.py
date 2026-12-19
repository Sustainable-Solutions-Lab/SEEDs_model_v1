"""Source-explicit steady-state pig cohorts, independent of feed/resource caps.

This helper closes births, replacements, deaths and meat exits before calling
the GLEAM energy equations. A national stock observation is a cross-check, never
annual slaughter or a silently calibrated duration. Assumptions are supplied,
not inferred from feed availability. It is a model, not a national census.
"""
import math
import numpy as np
import pandas as pd
from porcine_energy_reference import pig_energy_budget,sow_cycle_profile

PARAMETERS=(
    'sow_weight_kg','boar_weight_kg','birth_weight_kg','weaning_weight_kg',
    'slaughter_weight_kg','daily_gain_kg','weaning_days','first_farrowing_days',
    'sow_replacement_fraction','boar_replacement_fraction','litters_per_sow_year',
    'piglet_mortality_fraction','adult_mortality_fraction','replacement_mortality_fraction',
    'grower_mortality_fraction','litter_size','boar_sow_ratio','gestation_days',
    'dressing_fraction','replacement_fertility_fraction')


def product_bridge(accounts,allocation):
    """Retain source whole-system DM per product; change only annual activity.

    This is a separately labelled source-intensity sensitivity, not an energetic
    adequacy assertion. No stock, resource capacity or desired feed quantity is
    used to calibrate it. Unknown/zero-output background populations are retained.
    """
    keys=['M49_Country_Code','production_system']
    a=allocation[allocation.species.eq('Pigs')].copy()
    if a.groupby(keys).gleam_product_kg_2015.nunique(dropna=False).gt(1).any():
        raise ValueError('Inconsistent source system pig production')
    sums=a.groupby(keys,as_index=False).agg(source_dm_kg=('dm_kg_2015','sum'),
        source_product_kg=('gleam_product_kg_2015','first'),ISO3=('ISO3','first'))
    totals=sums.groupby('M49_Country_Code').source_product_kg.sum()
    out=accounts.copy();changes=[];system_rows=[]
    for ix,r in out[out.species.eq('Pigs')&out.output_t_2020.gt(0)].iterrows():
        country=r.M49_Country_Code
        if country not in totals or totals[country]<=0:continue
        mult=float(r.output_t_2020)*1000/totals[country]
        selected=sums[sums.M49_Country_Code.eq(country)].copy()
        selected['target_product_kg']=selected.source_product_kg*mult
        selected['target_dm_kg']=selected.source_dm_kg*mult
        selected['activity_multiplier']=mult;system_rows.extend(selected.to_dict('records'))
        dm=float(selected.target_dm_kg.sum());old=float(r.annual_total_dmi_kg)
        if not np.isfinite(dm) or dm<=0:raise ValueError('Invalid source product bridge DMI')
        for name,value in [('annual_total_dmi_kg',dm),('feed_dm_kg_per_t_output',dm/r.output_t_2020),
                           ('feed_dm_kg_per_kg_output',dm/(1000*r.output_t_2020)),
                           ('annual_dmi_kg_per_head',dm/r.stock2020 if r.stock2020>0 else np.nan)]:
            out.loc[ix,name]=value
        for name,value in [('estimation_method','gleam_whole_system_product_scope_bridge'),
            ('source_id',str(r.source_id)+';source2015_whole_system_DM_times_national2020_product_over_source2015_product'),
            ('year_bridge_basis','source_product_activity_not_stock'),
            ('intake_basis','source_whole_system_DM_per_product_sensitivity'),
            ('deployment_status','diagnostic_source_intensity_candidate_not_published')]:
            if name not in out:out[name]=pd.Series(index=out.index,dtype=object)
            else:out[name]=out[name].astype(object)
            out.loc[ix,name]=value
        changes.append(dict(M49_Country_Code=country,group='Pigs',livestock_commodity=r.livestock_commodity,
            original_dm_kg=old,target_dm_kg=dm,delta_dm_kg=dm-old,source_product_kg_2015=totals[country],
            target_product_kg_2020=float(r.output_t_2020)*1000,activity_multiplier=mult,publishable=False))
    return out,pd.DataFrame(changes),pd.DataFrame(system_rows)


def _positive_parameters(parameters):
    missing=[n for n in PARAMETERS if n not in parameters or not np.isfinite(parameters[n])]
    if missing:raise ValueError('Missing sourced pig parameters: '+', '.join(missing))
    p={n:float(parameters[n]) for n in PARAMETERS}
    if any(v<0 for v in p.values()):raise ValueError('Negative pig parameter')
    fractions=[n for n in p if n.endswith('_fraction')]
    if any(p[n]>=1 for n in fractions if 'mortality' in n):raise ValueError('Mortality must be an annual fraction below one, except piglet interval mortality')
    probabilities=[n for n in fractions if 'replacement_fraction' not in n]
    if any(p[n]>1 for n in probabilities):raise ValueError('Fractions must not be percentages')
    if p['dressing_fraction']<=0 or p['replacement_fertility_fraction']<=0:raise ValueError('Positive dressing and fertility fractions required')
    positive=['sow_weight_kg','boar_weight_kg','birth_weight_kg','daily_gain_kg','weaning_days',
        'first_farrowing_days','litters_per_sow_year','litter_size','gestation_days']
    if min(p[n] for n in positive)<=0:raise ValueError('Nonpositive growth or reproductive parameter')
    if not p['birth_weight_kg']<p['weaning_weight_kg']<min(p['sow_weight_kg'],p['boar_weight_kg'],p['slaughter_weight_kg']):
        raise ValueError('Pig live weights are not physically ordered')
    if p['first_farrowing_days']<=p['weaning_days']+p['gestation_days']:
        raise ValueError('First-farrowing age leaves no post-weaning replacement period')
    if min(p['sow_replacement_fraction'],p['boar_replacement_fraction'])<p['adult_mortality_fraction']:
        raise ValueError('Replacement cannot be smaller than deaths in a steady herd')
    return p


def _survival(rate,days):return (1-rate)**(days/365.)


def _cohort(entries,start_weight,end_weight,days,mortality,*,system,name,source_id,steps):
    """Integrate a constant annual hazard and linear individual growth.

    Deaths consume feed until death. Exact animal-days in each interval are
    combined with midpoint live weight for the maintenance equation; intervals
    can be refined without changing demographic balances or total growth.
    """
    hazard=-math.log1p(-mortality)/365.
    daily=(end_weight-start_weight)/days
    profile=[]
    for i in range(steps):
        lo=days*i/steps;hi=days*(i+1)/steps
        first=entries*math.exp(-hazard*lo);last=entries*math.exp(-hazard*hi)
        animal_days=(first-last)/hazard if hazard else entries*(hi-lo)
        profile.append(dict(system=system,cohort_class='growing' if name=='fattening' else 'replacement',
            cohort_id=name,interval=i,body_weight_kg=start_weight+daily*(lo+hi)/2,
            animal_days=animal_days,liveweight_gain_kg=daily*animal_days,source_id=source_id))
    survivors=entries*_survival(mortality,days)
    return pd.DataFrame(profile),survivors


def steady_pig_herd(parameters,*,system,meat_kg,source_id,stock_heads=None,steps=32):
    """Build a complete closed steady herd scaled by annual carcass output.

    Adults include female animals from first mating onward. Replacement females
    end immediately before first mating; their first gestation is therefore
    included in the adult sow cycle, not charged a second time. Male maturity
    uses the supplied first-farrowing age as an explicit age-transfer assumption.
    Infant feed is maternal milk, already charged in sow lactation; no external
    creep-feed intake is invented. All mortality except the pre-weaning fraction
    is explicitly annual. National imports/exports of live pigs and changing
    inventories are outside this closed steady-state assumption and must be
    reviewed when the independently predicted stock disagrees with observation.
    """
    p=_positive_parameters(parameters)
    if not np.isfinite(meat_kg) or meat_kg<=0:raise ValueError('Positive annual carcass output required')
    if not isinstance(steps,int) or steps<1:raise ValueError('Positive integer cohort integration steps required')
    if not isinstance(source_id,str) or not source_id.strip():raise ValueError('Physical parameter provenance required')
    birth=p['litters_per_sow_year']*p['litter_size']
    weaned=birth*(1-p['piglet_mortality_fraction'])
    female_days=p['first_farrowing_days']-p['gestation_days']-p['weaning_days']
    male_days=p['first_farrowing_days']-p['weaning_days']
    recruit_f=p['sow_replacement_fraction']
    recruit_m=p['boar_sow_ratio']*p['boar_replacement_fraction']
    entry_f=recruit_f/(p['replacement_fertility_fraction']*_survival(p['replacement_mortality_fraction'],female_days))
    entry_m=recruit_m/_survival(p['replacement_mortality_fraction'],male_days)
    if entry_f>weaned/2 or entry_m>weaned/2:raise ValueError('Replacement needs exceed available sex-specific weaned piglets')
    growing_in=weaned-entry_f-entry_m
    grow_days=(p['slaughter_weight_kg']-p['weaning_weight_kg'])/p['daily_gain_kg']
    sow=sow_cycle_profile(sow_years=1.,system=system,body_weight_kg=p['sow_weight_kg'],
        litters_per_year=p['litters_per_sow_year'],litter_size=p['litter_size'],
        birth_weight_kg=p['birth_weight_kg'],weaning_weight_kg=p['weaning_weight_kg'],
        gestation_days=p['gestation_days'],lactation_days=p['weaning_days'],
        piglet_mortality_fraction=p['piglet_mortality_fraction'],source_id=source_id)
    sow['cohort_id']='adult_sow';sow['interval']=0
    boar=pd.DataFrame([dict(system=system,cohort_class='boar',cohort_id='adult_boar',interval=0,
        body_weight_kg=p['boar_weight_kg'],animal_days=365*p['boar_sow_ratio'],
        liveweight_gain_kg=0.,source_id=source_id)])
    f,surv_f=_cohort(entry_f,p['weaning_weight_kg'],p['sow_weight_kg'],female_days,p['replacement_mortality_fraction'],
        system=system,name='replacement_female',source_id=source_id,steps=steps)
    m,surv_m=_cohort(entry_m,p['weaning_weight_kg'],p['boar_weight_kg'],male_days,p['replacement_mortality_fraction'],
        system=system,name='replacement_male',source_id=source_id,steps=steps)
    g,surv_g=_cohort(growing_in,p['weaning_weight_kg'],p['slaughter_weight_kg'],grow_days,p['grower_mortality_fraction'],
        system=system,name='fattening',source_id=source_id,steps=steps)
    culled_sow=recruit_f-p['adult_mortality_fraction']
    culled_boar=recruit_m-p['boar_sow_ratio']*p['adult_mortality_fraction']
    failed_gilts=surv_f-recruit_f
    sale_heads=surv_g+culled_sow+culled_boar+failed_gilts
    live_meat=(surv_g*p['slaughter_weight_kg']+(culled_sow+failed_gilts)*p['sow_weight_kg']+culled_boar*p['boar_weight_kg'])
    carcass_per_sow=live_meat*p['dressing_fraction']
    if carcass_per_sow<=0:raise ValueError('Steady herd has no carcass output')
    deaths=(birth-weaned)+(entry_f-surv_f)+(entry_m-surv_m)+(growing_in-surv_g)+p['adult_mortality_fraction']*(1+p['boar_sow_ratio'])
    if not np.isclose(birth,deaths+sale_heads,rtol=1e-12,atol=1e-12):raise ValueError('Annual births, deaths and sales do not close')
    sow_years=meat_kg/carcass_per_sow
    profile=pd.concat([sow,boar,f,m,g],ignore_index=True)
    profile['animal_days']*=sow_years;profile['liveweight_gain_kg']*=sow_years
    energy=pig_energy_budget(profile)
    # Suckling animal-days are present in standing population, but their milk
    # energy was already counted through the sow; do not add a second budget.
    piglet_days=(birth+weaned)/2*p['weaning_days']*sow_years
    predicted_stock=(energy['animal_days']+piglet_days)/365.
    mean_weight=((energy['cohorts'].body_weight_kg*energy['cohorts'].animal_days).sum()
        +piglet_days*(p['birth_weight_kg']+p['weaning_weight_kg'])/2)/(energy['animal_days']+piglet_days)
    if stock_heads is not None and (not np.isfinite(stock_heads) or stock_heads<0):raise ValueError('Invalid independent physical stock')
    ratios=predicted_stock/float(stock_heads) if stock_heads is not None and stock_heads>0 else None
    audit=dict(system=system,annual_carcass_kg=meat_kg,carcass_reconstructed_kg=carcass_per_sow*sow_years,
        adult_sow_years=sow_years,annual_births=birth*sow_years,annual_deaths=deaths*sow_years,
        annual_slaughter_heads=sale_heads*sow_years,annual_head_balance_residual=(birth-deaths-sale_heads)*sow_years,
        piglet_milk_only_animal_days=piglet_days,external_feed_animal_days=energy['animal_days'],
        predicted_annual_mean_stock_heads=predicted_stock,observed_point_stock_heads=stock_heads,
        predicted_annual_animal_day_mean_weight_kg=float(mean_weight),
        predicted_mean_to_point_stock_ratio=ratios,metabolizable_energy_MJ=energy['metabolizable_energy_MJ'],
        ME_MJ_per_kg_carcass=energy['metabolizable_energy_MJ']/meat_kg,
        coverage='whole_group',publishable=False,source_id=source_id,
        interpretation='closed_steady_state_model; point_stock_cross_check_not_fit; parameter_and_live_trade_review_required')
    audit['stock_comparison_status']='not_provided' if stock_heads is None else 'reported_zero_conflicts_with_positive_herd' if stock_heads==0 else 'ratio_reported_without_fitting'
    audit.update({k:v for k,v in energy.items() if k.endswith('_ME_MJ')})
    return dict(audit=audit,cohorts=energy['cohorts'],parameters=p)
