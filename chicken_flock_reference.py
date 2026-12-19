"""Independent annual chicken demographic and energy reference scenarios.

Inputs are animal performance, national physical products and source parameters;
there is no feed supply or resource-capacity input. Continuous annual entry flows
are integrated over actual occupied days, including birds that die. Empty-house
turnaround days consume no feed. Regional transfers and steady-state demography
remain explicit model assumptions, not measured national flock structures.
"""
import numpy as np
import pandas as pd
from monogastric_energy_reference import poultry_energy_budget


def _positive(value,name,zero=False):
    x=float(value)
    if not np.isfinite(x) or (x<0 if zero else x<=0):raise ValueError('Invalid '+name)
    return x


def _trajectory(system,name,entry,days,w0,w1,death,source,temperature=20.):
    """Uniform mortality timing; linear growth, daily numerical quadrature."""
    entry=_positive(entry,'annual entries',True);days=_positive(days,'occupied days')
    if not 0<=death<1 or w1<w0 or w0<=0:raise ValueError('Invalid physical trajectory')
    edges=np.linspace(0.,days,int(np.ceil(days))+1)
    mid=(edges[:-1]+edges[1:])/2;survival=1-death*mid/days
    dt=np.diff(edges);mass=w0+(w1-w0)*mid/days
    return pd.DataFrame(dict(system=system,cohort_class=name,body_weight_kg=mass,
        animal_days=entry*survival*dt,liveweight_gain_kg=entry*survival*dt*(w1-w0)/days,
        egg_mass_kg=0.,source_id=source,temperature_C=temperature,
        age_start_days=edges[:-1],age_end_days=edges[1:],
        nutrition_role='replacement' if name=='replacement' else 'growout'))


def _adult(system,name,heads,w0,w1,duration_days,eggs_kg,source,temperature=20.,nutrition_role=None):
    # `heads` denotes annual-average animals, not annual entries or capacity.
    return pd.DataFrame([dict(system=system,cohort_class=name,body_weight_kg=(w0+w1)/2,
        animal_days=heads*365.,liveweight_gain_kg=heads*365.*(w1-w0)/duration_days,
        egg_mass_kg=eggs_kg,source_id=source,temperature_C=temperature,
        age_start_days=np.nan,age_end_days=np.nan,
        nutrition_role=nutrition_role or ('breeding_male' if name=='adult' else
            'breeding_female' if system=='broilers' else 'laying_female'))])


def _finish(frames,scale,source,**metadata):
    profile=pd.concat(frames,ignore_index=True)
    profile[['animal_days','liveweight_gain_kg','egg_mass_kg']]*=scale
    budget=poultry_energy_budget(profile)
    budget['predicted_annual_mean_heads']=budget['animal_days']/365.
    budget.update(metadata,source_id=source,demography_policy='steady_state;linear_growth;uniform_mortality_timing;no_idle_days_feed',publishable=False)
    return budget


def broiler_flock_from_meat(carcass_kg,parameters,*,dressing_fraction,
                           breeder_laying_days,male_to_female_ratio,source_id):
    """Growers + breeders + female/male replacements, including mortality.

    Breeder female population is an annual average; all hatched offspring either
    replace parents or enter grow-out. National meat includes breeder culls.
    Parent lay duration and sex ratio must be explicitly provided and sourced.
    """
    mass=_positive(carcass_kg,'carcass mass',True)
    if not 0<dressing_fraction<=1 or not 0<male_to_female_ratio<=1 or not source_id:raise ValueError('Invalid sourced broiler assumptions')
    p=parameters;L=_positive(breeder_laying_days,'lay duration')
    dj=p['juvenile_death'];da=p['adult_death'];db=p['grower_death'];m=male_to_female_ratio;fertile=.95
    r=365./(L*(1-da/2))
    rf=r/(fertile*(1-dj));rm=m*r/(1-dj)
    hatch=p['eggs_year']*p['hatchability'];growers=hatch-rf-rm
    if growers<=0:raise ValueError('No surplus after parent replacement')
    # Adult population is an annual mean: eggs_year is not discounted a second
    # time by adult mortality. Exits use the documented stage mortality fraction.
    culls=r*(1-da)*(p['female_end']+m*1.3*p['female_end'])
    infertile_culls=(r/fertile-r)*p['female_start']
    grower_live=growers*(1-db)*p['slaughter_weight']
    unit_carcass=(grower_live+culls+infertile_culls)*dressing_fraction
    frames=[_adult('broilers','laying',1.,p['female_start'],p['female_end'],L,p['eggs_year']*p['egg_weight'],source_id),
        _adult('broilers','adult',m,1.3*p['female_start'],1.3*p['female_end'],L,0.,source_id),
        _trajectory('broilers','replacement',rf,p['first_lay_days'],p['hatch_weight'],p['female_start'],dj,source_id),
        _trajectory('broilers','replacement',rm,p['first_lay_days'],p['hatch_weight'],1.3*p['female_start'],dj,source_id),
        _trajectory('broilers','broiler',growers,p['slaughter_days'],p['hatch_weight'],p['slaughter_weight'],db,source_id)]
    scale=mass/unit_carcass
    return _finish(frames,scale,source_id,carcass_kg=mass,predicted_carcass_kg=unit_carcass*scale,
        breeder_hens_annual_mean=scale,annual_growout_placements=growers*scale,
        annual_growout_slaughter=growers*(1-db)*scale,breeder_cull_carcass_kg=(culls+infertile_culls)*dressing_fraction*scale,
        breeder_laying_days=L,male_to_female_ratio=m)


def layer_flock_from_eggs(egg_kg,parameters,*,laying_days,breeder_laying_days,
                         male_to_female_ratio,source_id):
    """Commercial layers plus all pullet and breeder replacements.

    Sex ratio at hatch is 1:1. Surplus male layer chicks have no post-hatch
    occupation in this named scenario; countries raising them require another
    scenario. This is disclosed, never silently reused as broiler meat.
    """
    mass=_positive(egg_kg,'egg mass',True)
    if not source_id or not 0<male_to_female_ratio<=1:raise ValueError('Invalid sourced layer assumptions')
    p=parameters;L=_positive(laying_days,'lay duration');B=_positive(breeder_laying_days,'breeder lay duration')
    dj=p['juvenile_death'];da=p['adult_death'];m=male_to_female_ratio
    # Average laying population fixes eggs independently of any feed ration.
    hens=mass/(p['eggs_year']*p['egg_weight']);entries=hens*365./(L*(1-da/2))
    pullets=entries/(1-dj);r=365./(B*(1-da/2))
    denom=.5*p['eggs_year']*p['hatchability']-r/(.95*(1-dj))
    if denom<=0:raise ValueError('Breeder output cannot replace breeders')
    breeders=pullets/denom;brf=breeders*r/(.95*(1-dj));brm=breeders*m*r/(1-dj)
    frames=[_adult('layers','laying',hens,p['female_start'],p['female_end'],L,mass,source_id),
        _trajectory('layers','replacement',pullets,p['first_lay_days'],p['hatch_weight'],p['female_start'],dj,source_id),
        _adult('layers','laying',breeders,p['female_start'],p['female_end'],B,breeders*p['eggs_year']*p['egg_weight'],source_id,nutrition_role='breeding_female'),
        _adult('layers','adult',breeders*m,1.3*p['female_start'],1.3*p['female_end'],B,0.,source_id),
        _trajectory('layers','replacement',brf,p['first_lay_days'],p['hatch_weight'],p['female_start'],dj,source_id),
        _trajectory('layers','replacement',brm,p['first_lay_days'],p['hatch_weight'],1.3*p['female_start'],dj,source_id)]
    return _finish(frames,1.,source_id,market_egg_mass_kg=mass,laying_hens_annual_mean=hens,breeder_hens_annual_mean=breeders,
        predicted_layer_cull_liveweight_kg=entries*(1-da)*p['female_end'],
        laying_days=L,breeder_laying_days=B,male_to_female_ratio=m,
        male_chick_policy='no_post_hatch_occupation;explicit_sensitivity_for_nonOECD_rearing',
        egg_scope_note='Observed market eggs plus additional breeder hatching eggs; verify national egg accounting definition')


def backyard_flock_from_products_young_surplus(meat_live_kg,egg_kg,parameters,*,male_to_female_ratio,temperature_C,source_id):
    """Two-product demographic scenario with an explicit solved hatch fraction.

    A steady reproductive flock supplies replacement birds and surplus growers.
    Adult female lifetime, juvenile death and laying rate are independent source
    parameters. Surplus growers leave at first-lay age; actual meat and consumed
    eggs determine hen-years and hatch fraction. National inventory is a separate
    crosscheck, never a feed-supply-derived target.
    """
    meat=_positive(meat_live_kg,'live meat mass',True);eggs=_positive(egg_kg,'egg mass',True)
    if meat+eggs<=0 or not source_id:raise ValueError('Backyard needs physical products and provenance')
    p=parameters;m=male_to_female_ratio
    if not 0<m<=1:raise ValueError('Invalid rooster ratio')
    L=p['adult_slaughter_days']-p['first_lay_days'];_positive(L,'adult lifetime')
    dj=p['juvenile_death'];da=p['adult_death'];e=p['eggs_year'];h=p['hatchability'];fertile=.95
    r=365./L+da/2
    w=p['slaughter_weight'];female_start=w*p['female_end']/((p['female_end']+p['male_end'])/2)
    male_start=w*p['male_end']/((p['female_end']+p['male_end'])/2)
    rf=r/(fertile*(1-dj));rm=m*r/(1-dj);replacement=rf+rm
    adult_culls=max(0.,r-da)*(p['female_end']+m*p['male_end'])
    infertile_culls=(r/fertile-r)*female_start
    # Meat = A * (K0 + K1*f); eggs = A * E*(1-f)*eggweight.
    K0=adult_culls+infertile_culls-replacement*(1-dj)*w;K1=e*h*(1-dj)*w
    E=e*p['egg_weight'];henyears=(meat+K1*eggs/E)/(K0+K1)
    hatch_fraction=1-eggs/(henyears*E) if henyears>0 else np.nan
    growers=e*h*hatch_fraction-replacement
    # At the exactly self-replacing boundary the algebra may reconstruct
    # -2e-15 surplus heads per hen. Permit only floating-point roundoff, not
    # a physical demographic deficit or a user-selected feasibility tolerance.
    fraction_roundoff=64*np.finfo(float).eps
    grower_roundoff=fraction_roundoff*max(abs(e*h),abs(replacement),1.)
    if (not np.isfinite(hatch_fraction) or hatch_fraction < -fraction_roundoff or
            hatch_fraction > 1+fraction_roundoff or growers < -grower_roundoff):
        raise ValueError('Observed products incompatible with this independent backyard demographic scenario')
    numerical_boundary_correction=max(0.,-growers)
    hatch_fraction=float(np.clip(hatch_fraction,0.,1.));growers=max(0.,growers)
    frames=[_adult('backyard','laying',1.,female_start,p['female_end'],L,e*p['egg_weight'],source_id,temperature_C),
        _adult('backyard','adult',m,male_start,p['male_end'],L,0.,source_id,temperature_C),
        _trajectory('backyard','replacement',rf,p['first_lay_days'],p['hatch_weight'],female_start,dj,source_id,temperature_C),
        _trajectory('backyard','replacement',rm,p['first_lay_days'],p['hatch_weight'],male_start,dj,source_id,temperature_C),
        _trajectory('backyard','growing',growers,p['first_lay_days'],p['hatch_weight'],w,dj,source_id,temperature_C)]
    return _finish(frames,henyears,source_id,market_egg_mass_kg=eggs,meat_liveweight_kg=meat,
        hatch_fraction=hatch_fraction,predicted_live_meat_kg=(K0+K1*hatch_fraction)*henyears,
        predicted_market_egg_kg=henyears*E*(1-hatch_fraction),breeder_hens_annual_mean=henyears,
        numerical_boundary_correction_grower_heads_per_hen=numerical_boundary_correction,
        temperature_C=temperature_C,male_to_female_ratio=m,
        limitation='Surplus female growers leave at first lay; age distribution is an explicit regional transfer, inventory crosscheck required')


def backyard_flock_from_products(meat_live_kg,egg_kg,parameters,*,male_to_female_ratio,temperature_C,source_id,surplus_female_laying_fraction=1.):
    """Full backyard scenario including surplus females' entire laying phase.

    The two observed products determine breeder hen-years and the fraction of
    breeder eggs incubated. Surplus hens produce consumed eggs after juvenile
    survival and fertility selection. All male/female replacements, surplus
    juvenile birds and adult laying birds consume energy exactly once.
    """
    meat=_positive(meat_live_kg,'live meat mass',True);eggs=_positive(egg_kg,'egg mass',True)
    if meat+eggs<=0 or not source_id:raise ValueError('Backyard needs physical products and provenance')
    p=parameters;m=male_to_female_ratio;q=float(surplus_female_laying_fraction)
    if not np.isfinite(q) or not 0<=q<=1:raise ValueError('Invalid surplus female laying fraction')
    if not 0<m<=1:raise ValueError('Invalid rooster ratio')
    L=p['adult_slaughter_days']-p['first_lay_days'];_positive(L,'adult lifetime')
    dj=p['juvenile_death'];da=p['adult_death'];e=p['eggs_year'];h=p['hatchability'];fertile=.95
    r=365./L+da/2;stage_death=da/r
    if not 0<=stage_death<1:raise ValueError('Adult lifespan and death rate are inconsistent')
    w=p['slaughter_weight'];female_start=w*p['female_end']/((p['female_end']+p['male_end'])/2)
    male_start=w*p['male_end']/((p['female_end']+p['male_end'])/2)
    rf=r/(fertile*(1-dj));rm=m*r/(1-dj)
    adult_culls=(r-da)*(p['female_end']+m*p['male_end'])
    infertile_replacements=(r/fertile-r)*female_start
    def products(f):
        females=e*h*f/2-rf;males=e*h*f/2-rm
        female_adult_entry=females*(1-dj)*fertile*q
        laying_surplus=female_adult_entry/r
        live=adult_culls+infertile_replacements+males*(1-dj)*male_start
        live+=females*(1-dj)*(1-fertile*q)*female_start+female_adult_entry*(1-stage_death)*p['female_end']
        consumed_eggs=(e*(1-f)+laying_surplus*e)*p['egg_weight']
        return live,consumed_eggs
    lo=np.array(products(0.));hi=np.array(products(1.));matrix=np.column_stack([lo,hi-lo])
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix))<1e-12:raise ValueError('Degenerate backyard product-demography mapping')
    henyears,incubating_henyears=np.linalg.solve(matrix,np.array([meat,eggs]))
    f=incubating_henyears/henyears if henyears>0 else np.nan
    females=e*h*f/2-rf;males=e*h*f/2-rm
    if not np.isfinite(f) or not 0<=f<=1 or min(females,males)<0:raise ValueError('Observed products incompatible with this independent backyard demographic scenario')
    laying_surplus=females*(1-dj)*fertile*q/r
    frames=[_adult('backyard','laying',1.,female_start,p['female_end'],L,e*p['egg_weight'],source_id,temperature_C),
        _adult('backyard','adult',m,male_start,p['male_end'],L,0.,source_id,temperature_C),
        _trajectory('backyard','replacement',rf,p['first_lay_days'],p['hatch_weight'],female_start,dj,source_id,temperature_C),
        _trajectory('backyard','replacement',rm,p['first_lay_days'],p['hatch_weight'],male_start,dj,source_id,temperature_C),
        _trajectory('backyard','growing',females,p['first_lay_days'],p['hatch_weight'],female_start,dj,source_id,temperature_C),
        _trajectory('backyard','growing',males,p['first_lay_days'],p['hatch_weight'],male_start,dj,source_id,temperature_C),
        _adult('backyard','laying',laying_surplus,female_start,p['female_end'],L,laying_surplus*e*p['egg_weight'],source_id,temperature_C)]
    live,consumed=products(f)
    return _finish(frames,henyears,source_id,market_egg_mass_kg=eggs,meat_liveweight_kg=meat,
        hatch_fraction=f,predicted_live_meat_kg=live*henyears,predicted_market_egg_kg=consumed*henyears,
        breeder_hens_annual_mean=henyears,surplus_laying_hens_annual_mean=laying_surplus*henyears,
        temperature_C=temperature_C,male_to_female_ratio=m,surplus_female_laying_fraction=q,
        limitation='Selected surplus females complete their full laying phase; age structure and mortality timing remain explicit regional transfers requiring inventory crosscheck')
