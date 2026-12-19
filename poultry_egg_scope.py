"""Explicit FAO gross versus GLEAM net egg accounting in whole chicken flocks.

FAO FBS Handbook Annex II, Layers and egg production, 2.1.3--2.2.2:
gross production includes hatching eggs and excludes farm waste. GLEAM 3
section 9.1.3 instead reports eggs available for consumption and excludes
reproductive hens' eggs. Neither quantity is FBS food consumption.

All animal-days and energy are computed by chicken_flock_reference. This
adapter changes physical product accounting, never feed capacity or quality.
The LPS prior remains an explicit historical structural estimate, not an
observation. National reported stock may be supplied only with its declared
annual-mean interpretation; annual placements are not standing inventory.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from chicken_flock_reference import (
    broiler_flock_from_meat, layer_flock_from_eggs,
    backyard_flock_from_products_young_surplus,
)

GROSS = 'gross_including_hatching_excluding_farm_waste'
NET = 'net_excluding_hatching_and_farm_waste'
MIXED = 'mixed_system_specific_source_boundary'
BIOLOGICAL = 'biological_including_hatching_and_unquantified_farm_waste'
SCOPES = {GROSS, NET}


def egg_use_ledger(reported_kg, *, scope, hatching_kg, farm_waste_kg,
                   source_id):
    """Separate physical eggs, reproductive use and net supply before losses.

``farm_waste_kg`` is explicit: a zero estimate is not evidence of no waste.
The returned net amount is not automatically food; trade, storage, processing,
post-farm losses and other uses still belong to the independent FBS ledger.
    """
    values=np.asarray([reported_kg,hatching_kg,farm_waste_kg],float)
    if scope not in SCOPES or not source_id or not np.isfinite(values).all() or (values<0).any():
        raise ValueError('Explicit valid egg scope, quantities and source are required')
    reported,hatching,waste=values
    gross=reported if scope==GROSS else reported+hatching
    net=gross-hatching
    if net < -max(1e-6,1e-12*gross):
        raise ValueError('Hatching use exceeds reported gross egg production')
    return dict(reported_egg_kg=reported,reported_scope=scope,
        gross_egg_excluding_farm_waste_kg=gross,hatching_egg_kg=hatching,
        net_egg_before_postfarm_uses_kg=max(0.,net),farm_waste_egg_kg=waste,
        biological_egg_mass_kg=gross+waste,source_id=source_id,
        food_consumption_kg=np.nan,
        food_boundary='requires_independent_FBS_food_trade_stock_loss_and_other_use_ledger')


def layer_cull_carcass_kg(budget, parameters, *, dressing_fraction,
                          breeder_laying_days, male_to_female_ratio):
    """Commercial layers and breeder culls, each included once in national meat."""
    p=parameters;m=float(male_to_female_ratio)
    r=365./(breeder_laying_days*(1-p['adult_death']/2))
    breeder_live=budget['breeder_hens_annual_mean']*(
        r*(1-p['adult_death'])*(p['female_end']+m*1.3*p['female_end'])+
        (r/.95-r)*p['female_start'])
    return (budget['predicted_layer_cull_liveweight_kg']+breeder_live)*dressing_fraction


def layer_flock_from_reported_eggs(egg_kg,parameters,*,egg_scope,
        laying_days,breeder_laying_days,male_to_female_ratio,source_id):
    """Keep gross hatching eggs inside the reported total instead of adding twice."""
    if egg_scope not in SCOPES:raise ValueError('Explicit recognized egg scope required')
    kwargs=dict(laying_days=laying_days,breeder_laying_days=breeder_laying_days,
        male_to_female_ratio=male_to_female_ratio,source_id=source_id)
    unit=layer_flock_from_eggs(1.,parameters,**kwargs)
    net=float(egg_kg)/(unit['egg_mass_kg'] if egg_scope==GROSS else 1.)
    b=layer_flock_from_eggs(net,parameters,**kwargs)
    ledger=egg_use_ledger(egg_kg,scope=egg_scope,
        hatching_kg=b['egg_mass_kg']-net,farm_waste_kg=0.,source_id=source_id)
    if not np.isclose(ledger['biological_egg_mass_kg'],b['egg_mass_kg'],rtol=1e-11,atol=1e-6):
        raise ValueError('Layer gross egg identity failed')
    b['egg_scope_ledger']=ledger
    return b


def backyard_activity_coefficients(parameters,*,male_to_female_ratio,
                                    temperature_C,source_id):
    """Homogeneous H/I coefficients from two valid full-flock reference runs.

H is breeder hen-years and I is incubating hen-years. Hatching *fraction*
is an estimated activity choice; hatchability remains the independent source
parameter. Mortality and replacements are unchanged.
    """
    p=parameters;m=float(male_to_female_ratio);dj=p['juvenile_death'];da=p['adult_death']
    if not 0<m<=1:raise ValueError('Invalid rooster ratio')
    duration=p['adult_slaughter_days']-p['first_lay_days']
    if not duration>0:raise ValueError('Invalid adult productive lifetime')
    r=365./duration+da/2
    replacement=r/(.95*(1-dj))+m*r/(1-dj)
    start=p['slaughter_weight']*p['female_end']/((p['female_end']+p['male_end'])/2)
    K0=max(0.,r-da)*(p['female_end']+m*p['male_end'])+(r/.95-r)*start-replacement*(1-dj)*p['slaughter_weight']
    K1=p['eggs_year']*p['hatchability']*(1-dj)*p['slaughter_weight']
    E=p['eggs_year']*p['egg_weight'];fmin=replacement/(p['eggs_year']*p['hatchability'])
    if not 0<fmin<1:raise ValueError('Backyard source parameters cannot replace its own flock')
    samples=[fmin+.2*(1-fmin),fmin+.8*(1-fmin)]
    budgets=[backyard_flock_from_products_young_surplus(K0+K1*f,E*(1-f),p,
        male_to_female_ratio=m,temperature_C=temperature_C,source_id=source_id) for f in samples]
    matrix=np.array([[1.,f] for f in samples]);coeff={}
    for field in ['predicted_annual_mean_heads','metabolizable_energy_MJ','animal_days','egg_mass_kg']:
        coeff[field]=np.linalg.solve(matrix,np.array([b[field] for b in budgets]))
    if not np.allclose(coeff['egg_mass_kg'],[E,0.],rtol=1e-10,atol=1e-10):
        raise ValueError('Backyard biological egg production counted more than once')
    return dict(K0=K0,K1=K1,E=E,fmin=fmin,**coeff)


def solve_national_chicken_activity(*,meat_kg,egg_kg,egg_scope,parameters,
        dressing,prior_products,source_id,annual_mean_heads=None,
        allowed_systems=('Backyard','Layer','Broiler'),layer_days=364.,
        breeder_days=280.,industrial_males=.1,backyard_males=.25,
        backyard_temperature=20.,system_egg_observations=None):
    """Calibrate system activity to national products without resource inputs.

The objective is the L1 distance of the five source LPS product shares.
The egg identity is selected explicitly. All systems' hatching eggs count in
gross production, including broiler breeders. Layer and breeder culls count
in national meat. Optional annual-mean heads form an independent equality.
Every output remains diagnostic until stock, source scope and nutrition pass.
    """
    meat=float(meat_kg);eggs=float(egg_kg)
    if egg_scope not in SCOPES|{MIXED} or not source_id:raise ValueError('Explicit egg scope and source required')
    if (egg_scope==MIXED)!=(system_egg_observations is not None):
        raise ValueError('Mixed country boundary requires explicit per-system egg observations')
    if not np.isfinite([meat,eggs]).all() or min(meat,eggs)<0 or meat+eggs<=0:
        raise ValueError('Invalid national physical products')
    allowed=set(allowed_systems)
    if not allowed or not allowed<={'Backyard','Layer','Broiler'}:raise ValueError('Invalid resident system scope')
    for system in allowed:
        if system not in parameters or system not in dressing or not 0<float(dressing[system])<=1:
            raise ValueError('Complete explicit system parameters and dressing fractions required')
    by=(backyard_activity_coefficients(parameters['Backyard'],male_to_female_ratio=backyard_males,
        temperature_C=backyard_temperature,source_id=source_id) if 'Backyard' in allowed else
        dict(K0=0.,K1=0.,E=0.,fmin=0.,egg_mass_kg=np.zeros(2),predicted_annual_mean_heads=np.zeros(2)))
    laykwargs=dict(laying_days=layer_days,breeder_laying_days=breeder_days,
        male_to_female_ratio=industrial_males,source_id=source_id)
    brokwargs=dict(dressing_fraction=dressing.get('Broiler',1.),breeder_laying_days=breeder_days,
        male_to_female_ratio=industrial_males,source_id=source_id)
    zero=dict(egg_mass_kg=0.,predicted_annual_mean_heads=0.)
    layer=layer_flock_from_eggs(1.,parameters['Layer'],**laykwargs) if 'Layer' in allowed else zero
    broiler=broiler_flock_from_meat(1.,parameters['Broiler'],**brokwargs) if 'Broiler' in allowed else zero
    layer_meat=(layer_cull_carcass_kg(layer,parameters['Layer'],dressing_fraction=dressing['Layer'],
        breeder_laying_days=breeder_days,male_to_female_ratio=industrial_males) if 'Layer' in allowed else 0.)
    backyard_dressing=dressing.get('Backyard',1.)
    net_coeff=np.array([by['E'],-by['E'],1.,0.])
    gross_coeff=np.r_[by['egg_mass_kg'],layer['egg_mass_kg'],broiler['egg_mass_kg']]
    egg_coeff=gross_coeff if egg_scope==GROSS else net_coeff
    meat_coeff=np.array([backyard_dressing*by['K0'],backyard_dressing*by['K1'],layer_meat,1.])
    heads_coeff=np.r_[by['predicted_annual_mean_heads'],layer['predicted_annual_mean_heads'],broiler['predicted_annual_mean_heads']]
    products=np.array([[by['E'],-by['E'],0.,0.],
        [backyard_dressing*by['K0'],backyard_dressing*by['K1'],0.,0.],
        [0.,0.,1.,0.],[0.,0.,layer_meat,0.],[0.,0.,0.,1.]])
    keys=[('Backyard','egg_kg'),('Backyard','carcass_kg'),('Layer','egg_kg'),('Layer','carcass_kg'),('Broiler','carcass_kg')]
    prior=np.array([float(prior_products.get(s,{}).get(k,0.)) for s,k in keys])
    if not np.isfinite(prior).all() or (prior<0).any():raise ValueError('Invalid historical product priors')
    norm=np.maximum([eggs,meat,eggs,meat,meat],1.);scale=max(meat,eggs,1.)/100.
    A=[];B=[]
    for i,row in enumerate(products/norm[:,None]):
        slack=np.zeros(5);slack[i]=-1.
        A.extend([np.r_[row*scale,slack],np.r_[-row*scale,slack]])
        B.extend([prior[i]/norm[i],-prior[i]/norm[i]])
    A.extend([np.r_[[by['fmin'],-1.,0.,0.],np.zeros(5)],np.r_[[-1.,1.,0.,0.],np.zeros(5)]])
    B.extend([0.,0.])
    equations=[meat_coeff*scale/max(meat,1.)];targets=[meat/max(meat,1.)]
    if egg_scope!=MIXED:
        equations.append(egg_coeff*scale/max(eggs,1.));targets.append(eggs/max(eggs,1.))
    else:
        if not system_egg_observations or not set(system_egg_observations)<=allowed:
            raise ValueError('Per-system egg observations must refer to resident systems')
        observed_total=0.
        for system,observation in system_egg_observations.items():
            boundary=observation.get('scope');quantity=float(observation.get('egg_kg',np.nan))
            if boundary not in SCOPES|{BIOLOGICAL} or not np.isfinite(quantity) or quantity<0 or not observation.get('source_id'):
                raise ValueError('Each mixed egg observation needs explicit source, scope and quantity')
            coeff=np.zeros(4)
            includes_hatch=boundary in {GROSS,BIOLOGICAL}
            if system=='Backyard':coeff[:2]=[by['E'],0. if includes_hatch else -by['E']]
            elif system=='Layer':coeff[2]=layer['egg_mass_kg'] if includes_hatch else 1.
            else:coeff[3]=broiler['egg_mass_kg'] if includes_hatch else 0.
            equations.append(coeff*scale/max(quantity,1.));targets.append(quantity/max(quantity,1.));observed_total+=quantity
        if not np.isclose(observed_total,eggs,rtol=1e-10,atol=1e-4):
            raise ValueError('Mixed reported system eggs do not close declared national source quantity')
    if annual_mean_heads is not None:
        heads=float(annual_mean_heads)
        if not np.isfinite(heads) or heads<=0:raise ValueError('Annual-mean stock must be explicit positive physical quantity')
        equations.append(heads_coeff*scale/heads);targets.append(1.)
    bounds=[(0,None) if s in allowed else (0,0) for s in ['Backyard','Backyard','Layer','Broiler']]+[(0,None)]*5
    result=linprog(np.r_[np.zeros(4),np.ones(5)],A_ub=np.array(A),b_ub=np.array(B),
        A_eq=np.pad(equations,((0,0),(0,5))),b_eq=targets,bounds=bounds,method='highs')
    if not result.success:return dict(status='physical_activity_infeasible',solver_message=result.message,publishable=False)
    x=result.x[:4]*scale;H,I,L,M=x;budgets={};system_rows=[]
    if H>0:
        budgets['Backyard']=backyard_flock_from_products_young_surplus(by['K0']*H+by['K1']*I,
            max(0.,by['E']*(H-I)),parameters['Backyard'],male_to_female_ratio=backyard_males,
            temperature_C=backyard_temperature,source_id=source_id)
    if L>0:budgets['Layer']=layer_flock_from_eggs(L,parameters['Layer'],**laykwargs)
    if M>0:budgets['Broiler']=broiler_flock_from_meat(M,parameters['Broiler'],**brokwargs)
    for s,b in budgets.items():
        net=max(0.,by['E']*(H-I)) if s=='Backyard' else L if s=='Layer' else 0.
        carcass=dressing['Backyard']*(by['K0']*H+by['K1']*I) if s=='Backyard' else L*layer_meat if s=='Layer' else M
        system_rows.append(dict(system=s,carcass_kg=carcass,net_egg_kg=net,
            gross_egg_kg=b['egg_mass_kg'],hatching_egg_kg=b['egg_mass_kg']-net,
            whole_ME_MJ=b['metabolizable_energy_MJ'],predicted_annual_mean_heads=b['predicted_annual_mean_heads']))
    table=pd.DataFrame(system_rows);gross=float(table.gross_egg_kg.sum());net=float(table.net_egg_kg.sum())
    ledger=egg_use_ledger(gross if egg_scope==MIXED else eggs,
        scope=GROSS if egg_scope==MIXED else egg_scope,hatching_kg=gross-net,farm_waste_kg=0.,source_id=source_id)
    if egg_scope==MIXED:
        ledger.update(reported_egg_kg=eggs,reported_scope=MIXED,
            reported_quantity_is_uniform_national_gross=False,
            unreported_or_separately_reported_reproductive_egg_kg=gross-eggs,
            system_observation_sources=';'.join(str(o['source_id']) for o in system_egg_observations.values()))
        if any(o['scope']==BIOLOGICAL for o in system_egg_observations.values()):
            ledger.update(farm_waste_egg_kg=np.nan,gross_egg_excluding_farm_waste_kg=np.nan,
                net_egg_before_postfarm_uses_kg=np.nan,
                nonhatching_egg_before_unquantified_farm_waste_kg=net,
                farm_waste_quantity_unresolved=True)
    if not np.isclose(table.carcass_kg.sum(),meat,rtol=1e-9,atol=1e-4) or not np.isclose(ledger['biological_egg_mass_kg'],gross,rtol=1e-9,atol=1e-4):
        raise ValueError('Solved full-flock physical meat/egg identities failed')
    if annual_mean_heads is not None and not np.isclose(table.predicted_annual_mean_heads.sum(),annual_mean_heads,rtol=1e-9,atol=1e-4):
        raise ValueError('Solved annual-mean stock identity failed')
    return dict(status='physical_products_close',publishable=False,budgets=budgets,systems=table,
        egg_ledger=ledger,L1_product_share_distance=float(result.fun),
        backyard_hatch_fraction=float(I/H) if H else np.nan,
        whole_ME_MJ=float(table.whole_ME_MJ.sum()),predicted_annual_mean_heads=float(table.predicted_annual_mean_heads.sum()),
        selection='minimum_source_product_share_L1_no_feed_resource_inputs',
        farm_waste_assumption='zero_unobserved_farm_waste_sensitivity_not_measured_zero')


def flock_from_national_laying_hens(*,meat_kg,biological_egg_kg,
        laying_hens,egg_counts,broiler_carcass_kg,parameters,dressing,
        source_id,laying_days,breeder_laying_days,industrial_males,
        backyard_males,backyard_temperature):
    """Reconcile national laying hens and biological eggs to the complete flock.

The national Commercial category includes table layers and both commercial
breeder populations. Retain the independent broiler carcass prior and breeder
egg rate. The remaining commercial hens and egg count determine the layer
egg rate, rather than assigning the aggregate rate to broiler breeders.
National Backyard hens/count determine its own rate. Meat remaining after
broilers and all layer culls determines backyard hatching and young surplus.

The three source egg-weight ratios are preserved and scaled together to the
independent biological egg mass. No resource or feed-quality input is read.
Counts are interpreted as hen-years by the calling source contract; a dated
point census is not substituted. Biological eggs include unquantified farm
waste, so food and net eggs excluding that waste remain unknown.
    """
    systems={'Backyard','Layer','Broiler'};categories={'Backyard','Commercial'}
    if set(laying_hens)!=categories or set(egg_counts)!=categories:
        raise ValueError('Exactly Backyard and Commercial chicken hen/count observations required')
    if set(parameters)!=systems or set(dressing)!=systems or not source_id:
        raise ValueError('Complete explicit chicken system source parameters required')
    H={k:float(v) for k,v in laying_hens.items()};N={k:float(v) for k,v in egg_counts.items()}
    meat=float(meat_kg);egg=float(biological_egg_kg);B=float(broiler_carcass_kg)
    values=[meat,egg,B,*H.values(),*N.values(),*dressing.values()]
    if not np.isfinite(values).all() or min(values)<=0 or B>=meat or any(v>1 for v in dressing.values()):
        raise ValueError('Positive finite national observations and non-total broiler prior required')
    p={k:dict(v) for k,v in parameters.items()}
    old_weights=np.array([p[s]['egg_weight'] for s in ['Backyard','Layer','Broiler']],float)
    if not np.isfinite(old_weights).all() or (old_weights<=0).any():raise ValueError('Positive source egg weights required')
    p['Backyard']['eggs_year']=N['Backyard']/H['Backyard']
    kwargs=dict(breeder_laying_days=breeder_laying_days,male_to_female_ratio=industrial_males,source_id=source_id)
    broiler=broiler_flock_from_meat(B,p['Broiler'],dressing_fraction=dressing['Broiler'],**kwargs)
    Hb=broiler['breeder_hens_annual_mean'];Nb=Hb*p['Broiler']['eggs_year']
    Hl=H['Commercial']-Hb;Nl=N['Commercial']-Nb
    if min(Hl,Nl)<=0:
        raise ValueError('Independent broiler breeders exceed commercial hens or biological eggs')
    p['Layer']['eggs_year']=Nl/Hl
    if any(not 0<p[s]['eggs_year']<=365 for s in systems):
        raise ValueError('Source-implied annual laying rate exceeds one egg per day boundary')
    scale=egg/(N['Backyard']*old_weights[0]+Nl*old_weights[1]+Nb*old_weights[2])
    for s,w in zip(['Backyard','Layer','Broiler'],old_weights):p[s]['egg_weight']=w*scale
    # Egg weights affect energy, but not broiler count/meat closure. Recompute
    # the complete breeder/grow-out energy with the common mass conversion.
    broiler=broiler_flock_from_meat(B,p['Broiler'],dressing_fraction=dressing['Broiler'],**kwargs)
    unit=layer_flock_from_eggs(1.,p['Layer'],laying_days=laying_days,**kwargs)
    market_layer_eggs=Hl/(unit['laying_hens_annual_mean']+unit['breeder_hens_annual_mean'])
    layer=layer_flock_from_eggs(market_layer_eggs,p['Layer'],laying_days=laying_days,**kwargs)
    layer_carcass=layer_cull_carcass_kg(layer,p['Layer'],dressing_fraction=dressing['Layer'],
        breeder_laying_days=breeder_laying_days,male_to_female_ratio=industrial_males)
    backyard_carcass=meat-B-layer_carcass
    by=backyard_activity_coefficients(p['Backyard'],male_to_female_ratio=backyard_males,
        temperature_C=backyard_temperature,source_id=source_id)
    f=(backyard_carcass/dressing['Backyard']/H['Backyard']-by['K0'])/by['K1']
    if not by['fmin']<=f<=1:
        raise ValueError('National hen/egg/meat observations incompatible with source broiler prior and backyard demography')
    backyard=backyard_flock_from_products_young_surplus(backyard_carcass/dressing['Backyard'],
        H['Backyard']*by['E']*(1-f),p['Backyard'],male_to_female_ratio=backyard_males,
        temperature_C=backyard_temperature,source_id=source_id)
    budgets={'Backyard':backyard,'Layer':layer,'Broiler':broiler}
    rows=[]
    for s,b in budgets.items():
        market=b.get('market_egg_mass_kg',0.)
        rows.append(dict(system=s,carcass_kg={'Backyard':backyard_carcass,'Layer':layer_carcass,'Broiler':B}[s],
            biological_egg_kg=b['egg_mass_kg'],egg_count=b['egg_mass_kg']/p[s]['egg_weight'],
            nonhatching_egg_before_unknown_farm_waste_kg=market,
            hatching_egg_kg=b['egg_mass_kg']-market,whole_ME_MJ=b['metabolizable_energy_MJ'],
            productive_hens=b['breeder_hens_annual_mean']+b.get('laying_hens_annual_mean',0.),
            predicted_annual_mean_heads=b['predicted_annual_mean_heads']))
    table=pd.DataFrame(rows);lookup=table.set_index('system');checks=[]
    expected=[('Backyard_laying_hens',H['Backyard'],lookup.loc['Backyard','productive_hens']),
        ('Commercial_laying_hens',H['Commercial'],lookup.loc[['Layer','Broiler'],'productive_hens'].sum()),
        ('Backyard_biological_egg_count',N['Backyard'],lookup.loc['Backyard','egg_count']),
        ('Commercial_biological_egg_count',N['Commercial'],lookup.loc[['Layer','Broiler'],'egg_count'].sum()),
        ('whole_carcass_kg',meat,table.carcass_kg.sum()),
        ('whole_biological_egg_kg',egg,table.biological_egg_kg.sum()),
        ('source_broiler_prior_carcass_kg',B,lookup.loc['Broiler','carcass_kg'])]
    for label,target,actual in expected:
        checks.append(dict(quantity=label,observed_or_declared=target,model_value=actual,residual=actual-target,
            passes=bool(np.isclose(actual,target,rtol=1e-11,atol=1e-5))))
    if not all(c['passes'] for c in checks):raise ValueError('National hen/count/product closure failed')
    ledger=dict(reported_scope=BIOLOGICAL,biological_egg_mass_kg=egg,
        hatching_egg_kg=float(table.hatching_egg_kg.sum()),
        nonhatching_egg_before_unquantified_farm_waste_kg=float(table.nonhatching_egg_before_unknown_farm_waste_kg.sum()),
        farm_waste_egg_kg=np.nan,gross_egg_excluding_farm_waste_kg=np.nan,
        net_egg_before_postfarm_uses_kg=np.nan,food_consumption_kg=np.nan,
        farm_waste_quantity_unresolved=True,source_id=source_id,
        food_boundary='requires_independent_FBS_food_trade_stock_loss_and_other_use_ledger')
    return dict(publishable=False,status='national_laying_hen_and_physical_products_close',
        budgets=budgets,systems=table,parameters=p,egg_ledger=ledger,
        physical_closure_audit=pd.DataFrame(checks),backyard_hatch_fraction=f,
        common_egg_weight_scale=scale,whole_ME_MJ=float(table.whole_ME_MJ.sum()),
        predicted_annual_mean_heads=float(table.predicted_annual_mean_heads.sum()),
        selection='fixed_independent_broiler_product_prior_and_national_hen_count_egg_count_meat_identities_no_resource_inputs')
