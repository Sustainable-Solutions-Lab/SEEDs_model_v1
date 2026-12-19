"""Disaggregate recorded feed categories with an explicit ingredient proxy.

Category quantities stay unchanged. Regional recipe proportions and primary
ingredient energy coefficients determine quality without a resource-cap input.
Missing category shares or nutrient values remain unknown, never zero energy.
"""
import numpy as np
import pandas as pd


def category_recipe_quality(categories, recipe, nutrients):
    """Calculate one country/system's quality from independently given inputs.

    categories: feed_category, source_DM_kg; recipe: feed_category, material,
    share, source_id; nutrients: material, ME_MJ_kgDM, source_id. Shares need not
    sum to one across categories, because only within-category fractions matter.
    Exact source zeros are retained and need no positive recipe composition.
    """
    if categories.feed_category.duplicated().any() or nutrients.material.duplicated().any():
        raise ValueError('Duplicate category quantity or material coefficient')
    if (~np.isfinite(categories.source_DM_kg)|categories.source_DM_kg.lt(0)).any():
        raise ValueError('Invalid source category dry matter')
    if (~np.isfinite(recipe.share)|recipe.share.lt(0)).any():raise ValueError('Invalid recipe proportions')
    n=nutrients.set_index('material'); rows=[];missing=[]
    for cat in categories.itertuples():
        if cat.source_DM_kg==0:continue
        r=recipe[recipe.feed_category.eq(cat.feed_category)&recipe.share.gt(0)]
        if r.empty:
            missing.append(dict(feed_category=cat.feed_category,reason='unknown_positive_category_ingredient_composition',source_DM_kg=cat.source_DM_kg));continue
        denominator=float(r.share.sum())
        for item in r.itertuples():
            dm=cat.source_DM_kg*float(item.share)/denominator
            value=float(n.loc[item.material,'ME_MJ_kgDM']) if item.material in n.index else np.nan
            source=str(n.loc[item.material,'source_id']) if item.material in n.index else 'unknown_not_zero'
            if not np.isfinite(value):missing.append(dict(feed_category=cat.feed_category,material=item.material,source_DM_kg=dm,reason='unknown_material_ME_not_zero'))
            rows.append(dict(feed_category=cat.feed_category,material=item.material,conditional_share=float(item.share)/denominator,source_DM_kg=dm,ME_MJ_kgDM=value,ME_MJ=dm*value,recipe_source_id=item.source_id,nutrient_source_id=source))
    detail=pd.DataFrame(rows)
    total=float(categories.source_DM_kg.sum())
    reconstructed=float(detail.source_DM_kg.sum()) if len(detail) else 0.
    if not missing and not np.isclose(total,reconstructed,rtol=1e-12,atol=1e-5):raise ValueError('Category reconstruction lost source mass')
    complete=not missing and total>0
    quality=float(detail.ME_MJ.sum()/total) if complete else np.nan
    return dict(source_DM_kg=total,reconstructed_DM_kg=reconstructed,ME_MJ_kgDM=quality,complete=complete),detail,pd.DataFrame(missing)


def energy_intake_window(annual_ME_MJ, independent_quality_values):
    """Independent ME divided by a predeclared set of whole-ration qualities.

    Every endpoint must be finite and positive. No feed quantity or resource
    capacity enters this calculation; differences in actual feed selection are
    left to the separately audited energy/nutrient-constrained recipe problem.
    """
    q=np.asarray(independent_quality_values,dtype=float)
    if not np.isfinite(annual_ME_MJ) or annual_ME_MJ<0 or q.size==0 or (~np.isfinite(q)| (q<=0)).any():
        raise ValueError('Finite physical ME and independently sourced positive quality endpoints required')
    return dict(lower_DM_kg=float(annual_ME_MJ/q.max()),upper_DM_kg=float(annual_ME_MJ/q.min()),
                quality_lower_MJ_kgDM=float(q.min()),quality_upper_MJ_kgDM=float(q.max()))
