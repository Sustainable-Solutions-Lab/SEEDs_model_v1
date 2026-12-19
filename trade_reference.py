"""Production-controlled uses and minimum-change gross trade reference.

Protected feed/seed stay fixed; adjustable uses retain their country shares.
Net trade follows the shared ledger. Gross two-way trade is the least-squares
closest feasible pair to recorded imports/exports. Adjustments are estimates.
"""
import numpy as np
import pandas as pd


def calibrate_trade_accounts(frame):
    out=frame.copy()
    cols=['production','imports','exports']
    if out.duplicated(['region','commodity']).any():raise ValueError('Duplicate trade reference accounts')
    if not np.isfinite(out[cols].to_numpy(float)).all() or (out[cols]<0).any().any():
        raise ValueError('Invalid production/trade reference value')
    for c in cols:out['original_'+c]=out[c]
    out['original_absorption']=out.production+out.imports-out.exports
    if 'demand_reference' not in out:out['demand_reference']=out.original_absorption.clip(lower=0)
    if 'minimum_use' not in out:out['minimum_use']=0.
    if not np.isfinite(out[['demand_reference','minimum_use']].to_numpy(float)).all() or (out[['demand_reference','minimum_use']]<0).any().any():
        raise ValueError('Invalid reference demand or protected use')
    out['arithmetic_zero_boundary_restored']=False
    out['arithmetic_zero_boundary_bound_t']=0.
    for commodity,g in out.groupby('commodity',sort=False):
        q=g.production.to_numpy(float);fixed=g.minimum_use.to_numpy(float)
        desired=np.maximum(g.demand_reference.to_numpy(float)-fixed,0.)
        remaining=float(q.sum()-fixed.sum())
        if remaining < -max(1e-6,float(q.sum())*1e-9):
            raise ValueError(f'{commodity}: protected seed/feed exceed global production')
        remaining=max(remaining,0.)
        if desired.sum()>0:
            if q.sum()==0:raise ValueError(f'{commodity}: positive uses without modeled production; external source required')
            factor=remaining/float(desired.sum());absorption=fixed+desired*factor
        elif remaining>0:
            factor=np.nan;absorption=fixed+remaining*q/q.sum()
        else:factor=1.;absorption=fixed.copy()
        net=absorption-q
        observed_import=g.imports.to_numpy(float);observed_export=g.exports.to_numpy(float)
        # The shared ledger is calibrated again for CES. A few rounding ULPs
        # must not turn an observed zero into a new origin or block regional
        # import entry. Only absent flows on this arithmetic boundary qualify;
        # small observed flows and resolved changes above it remain positive.
        boundary_error=4.*(np.spacing(q)+np.spacing(absorption)
                          +np.spacing(observed_import)+np.spacing(observed_export))
        net_roundoff=(observed_import==0)&(observed_export==0)&(net!=0)&(np.abs(net)<=boundary_error)
        net=np.where(net_roundoff,0.,net)
        min_import=np.maximum(net,0.);min_export=np.maximum(-net,0.)
        # I=min_import+c, X=min_export+c. The unconstrained least-squares
        # optimum is the mean residual of the two observed gross flows.
        common=np.maximum((observed_import+observed_export-np.abs(net))/2.,0.)
        common_cap=np.maximum(q-min_export,0.)
        common=np.minimum(common,common_cap)
        common_roundoff=((observed_import==0)|(observed_export==0))&(common>0)&(common<=boundary_error)&(np.maximum(observed_import,observed_export)>boundary_error)
        common=np.where(common_roundoff,0.,common)
        # Gross exports are reconstructed from volume/net trade at CES entry.
        # That subtraction can put an exact production-boundary export a few
        # ULPs below q. Apply the same arithmetic bound on both comparisons;
        # requiring observed_export >= q recreated spurious positive origins.
        upper_roundoff=((q-observed_export)<=boundary_error)&(q>boundary_error)&(common_cap>common)&((common_cap-common)<=boundary_error)
        at_capacity=(common>=common_cap)|upper_roundoff
        out.loc[g.index,'arithmetic_zero_boundary_restored']=net_roundoff|common_roundoff|upper_roundoff
        out.loc[g.index,'arithmetic_zero_boundary_bound_t']=boundary_error
        # Preserve the exact production boundary instead of subtracting and
        # adding two large flows to reconstruct an import-only account.
        out.loc[g.index,'imports']=np.where(at_capacity,absorption,min_import+common)
        out.loc[g.index,'exports']=np.where(at_capacity,q,min_export+common)
        out.loc[g.index,'use_calibration_factor']=factor
        out.loc[g.index,'reference_unclassified_use']=remaining*q/q.sum() if desired.sum()==0 and q.sum()>0 else 0.
    out['domestic_sales']=out.production-out.exports
    out['absorption']=out.domestic_sales+out.imports
    out['common_flow_removed']=np.maximum(np.minimum(out.original_imports,out.original_exports)-np.minimum(out.imports,out.exports),0.)
    out['exports_exceed_total_supply']=np.maximum(out.original_exports-out.production-out.original_imports,0.)
    for c in ['imports','exports','absorption']:out['adjustment_'+c]=out[c]-out['original_'+c]
    out['observed_import_support']=out.original_imports.gt(0)
    out['inferred_import_counterpart']=out.original_imports.eq(0)&out.imports.gt(1e-9)
    out['inferred_export_counterpart']=out.original_exports.eq(0)&out.exports.gt(1e-9)
    out['reference_source_status']=np.where(out.inferred_import_counterpart|out.inferred_export_counterpart,
        'inferred_account_balance_counterpart','adjusted_existing_sources')
    out['calibration_rule']='production_controlled_shared_uses_protected_seed_feed_least_squares_gross_trade_v5_reconstructed_zero_boundary'
    if (out.domestic_sales<-1e-6).any():raise ValueError('Negative domestic reference sales')
    gap=out.groupby('commodity').imports.sum()-out.groupby('commodity').exports.sum()
    scale=out.groupby('commodity').production.sum().clip(lower=1)
    if (gap.abs()>1e-8*scale).any():raise ValueError('Global trade calibration did not balance')
    return out
