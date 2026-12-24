"""Paired field statistics with explicit sampling strata."""
import math
from statistics import NormalDist
import numpy as np

def root_means(root_ids, values):
    ids=tuple(root_ids);a=np.asarray(values,dtype=np.float64)
    assert len(ids)>=2 and len(set(ids))==len(ids)
    assert a.ndim in (1,2) and len(a)==len(ids) and np.isfinite(a).all()
    if a.ndim==2:
        assert a.shape[1]>=1
        a=a.mean(1)
    return ids,a

def paired_summary(root_ids, method_costs, baseline_costs, *, seed, resamples=10000):
    ids,m=root_means(root_ids,method_costs);_,b=root_means(root_ids,baseline_costs)
    assert type(resamples) is int and resamples>=1000
    d=m-b
    indexes=np.random.default_rng(seed).integers(0,len(ids),size=(resamples,len(ids)))
    low,high=np.quantile(d[indexes].mean(1),[.025,.975])
    return dict(independent_roots=len(ids),seed_aggregation="within each root before pairing",
        mean_method_cost=float(m.mean()),mean_baseline_cost=float(b.mean()),
        mean_difference=float(d.mean()),ci95_percentile=[float(low),float(high)],
        relative_mean_difference=None if b.mean()<=0 else float(d.mean()/b.mean()),
        lower_difference_favors="method",bootstrap_seed=int(seed),bootstrap_resamples=resamples,
        limits="Root variation only; development-selected comparisons remain exploratory. No failure/slow-root exclusion permitted.")

def power_plan(root_ids, method_costs, baseline_costs, *, fraction=.05, alpha=.05, power=.8,
               minimum=36, maximum=60, strata=4):
    ids,m=root_means(root_ids,method_costs);_,b=root_means(root_ids,baseline_costs)
    assert 0<fraction<1 and 0<alpha<1 and .5<power<1
    assert minimum==36 and maximum==60 and strata==4
    assert np.all(b>=0) and b.mean()>0,"5% absolute effect undefined for nonpositive baseline"
    delta=fraction*float(b.mean());sd=float(np.std(m-b,ddof=1))
    z=NormalDist().inv_cdf(1-alpha/2)+NormalDist().inv_cdf(power)
    required=max(1,math.ceil((z*sd/delta)**2))
    requested=max(minimum,strata*math.ceil(required/strata))
    chosen=min(maximum,requested)
    return dict(development_roots=len(ids),paired_difference_sd=sd,practical_absolute_effect=delta,
        fraction=fraction,alpha=alpha,target_power=power,normal_approximation_required=required,
        preregistration_candidate_n=chosen,original_minimum_n=minimum,hard_maximum_n=maximum,
        capped=chosen<requested,root_selection="First chosen_n/4 canonical IDs per frozen slice; original first9 remain included",
        limits="Prospective approximation based on development variance. Achieved power and task-slice coverage at 0.03 require separate evaluation.")

def holm_adjust(p_values):
    p=np.asarray(p_values,dtype=float)
    assert p.ndim==1 and len(p)>0 and np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    order=np.argsort(p,kind="stable")
    adjusted=np.minimum(1.,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    result=np.empty_like(adjusted);result[order]=adjusted
    return result
