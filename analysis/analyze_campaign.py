#!/usr/bin/env python3
"""Summarize the authorized IC/BC campaign and exactly integrate FEM differences.

Read-only numerical postprocessing: no training or PDE evolution.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'code'))
from case_definitions import AUTHORIZED_CASES, SEEDS

QUANTITIES = ('density','velocity','temperature')
REGIONS = ('global','left_core','right_core')


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def exact_integral(x,t,d):
    """Exact integral of square of a tensor-product P1 reconstruction."""
    h=np.diff(x)[None,:,None]
    a,b=d[:,:-1,:],d[:,1:,:]
    n=np.sum(h*(a*a+a*b+b*b)/3.,axis=1)
    cross=np.sum(h*(2*a[:-1]*a[1:]+a[:-1]*b[1:]+b[:-1]*a[1:]+2*b[:-1]*b[1:])/6.,axis=1)
    return np.sum(np.diff(t)[:,None]*(n[:-1]+cross+n[1:])/3.,axis=0)


def field(path):
    with np.load(path,allow_pickle=False) as z:
        out={k:z[k].copy() for k in ('x','t','q')}
    out['interpolate']=RegularGridInterpolator((out['t'],out['x']),out['q'],bounds_error=True)
    return out


def difference(a,b,lo,hi,scales):
    x=np.unique(np.r_[lo,hi,a['x'][(a['x']>lo)&(a['x']<hi)],b['x'][(b['x']>lo)&(b['x']<hi)]])
    t=np.unique(np.r_[a['t'],b['t']])
    tt,xx=np.meshgrid(t,x,indexing='ij')
    query=np.stack((tt,xx),axis=-1)
    av=a['interpolate'](query)*scales
    bv=b['interpolate'](query)*scales
    measure=(hi-lo)*(t[-1]-t[0])
    rms=np.sqrt(exact_integral(x,t,av-bv)/measure)
    ref=np.sqrt(exact_integral(x,t,bv)/measure)
    return rms,100*rms/ref


def pl_integral_square(x,y):
    h=np.diff(x)
    return np.sum(h*(y[..., :-1]**2+y[..., :-1]*y[...,1:]+y[...,1:]**2)/3.,axis=-1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True,help='Directory of freshly generated or explicitly imported run results')
    p.add_argument('--output',type=Path,default=HERE.parent/'build'/'analysis')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    input_records=[]
    def remember(path):
        input_records.append(dict(path=str(path),bytes=path.stat().st_size,
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    # Verify the integration operation on a nonconstant bilinear polynomial.
    x=np.array([0.,.07,.41,1.]);t=np.array([0.,.23,.61,1.])
    tt,xx=np.meshgrid(t,x,indexing='ij')
    integral=float(exact_integral(x,t,(1+xx+2*tt+3*xx*tt)[...,None])[0])
    assert np.isclose(integral,73/6,rtol=1e-14,atol=1e-14)
    per_run=[];summaries=[];resolution=[];controls=[];run_records=[]
    max_metric_difference=0.
    for case in AUTHORIZED_CASES:
        dest=a.results/case
        spec=json.loads((dest/'case.json').read_text());remember(dest/'case.json')
        cfg=spec['neural_config'];scales=np.array([cfg['rho_s'],cfg['u_s'],cfg['T_ref']])
        bounds={'global':(0.,1.),'left_core':(0.,8*cfg['ell_left']),
                'right_core':(1-8*cfg['ell_right'],1.)}
        with np.load(dest/'temperature_evaluation_quadrature.npz') as z:
            X,w=z['X'].copy(),z['weights'].copy()
        remember(dest/'temperature_evaluation_quadrature.npz')
        first_seed_errors={}
        all_u0=[];all_ur=[]
        for seed in SEEDS:
            rd=dest/f'seed_{seed}'
            result=json.loads((rd/'result.json').read_text());remember(rd/'result.json')
            assert result['completed'] and result['seed']==seed
            assert result['fixed_iteration_budget']==500 and result['iterations']<=500
            assert result['case_sha256']==hashlib.sha256((dest/'case.json').read_bytes()).hexdigest()
            assert result['replay_metadata']['controls_sha256']==result['controls_sha256']
            assert not result['replay_metadata']['observations_assimilated']
            with np.load(rd/'evaluation_fields.npz') as z:
                neural,fem=z['neural'].copy(),z['fem'].copy()
            remember(rd/'evaluation_fields.npz')
            assert neural.shape==fem.shape==(len(X),3)
            for region,(lo,hi) in bounds.items():
                mask=(X[:,0]>=lo)&(X[:,0]<=hi)
                ww=w[mask]/w[mask].sum()
                rms=np.sqrt(np.sum(ww[:,None]*((neural[mask]-fem[mask])*scales)**2,axis=0))
                ref=np.sqrt(np.sum(ww[:,None]*(fem[mask]*scales)**2,axis=0))
                for k,q in enumerate(QUANTITIES):
                    old=result['metrics'][region][q]
                    max_metric_difference=max(max_metric_difference,abs(float(rms[k])-old['rms']))
                    assert np.isclose(rms[k],old['rms'],rtol=2e-13,atol=1e-15)
                    per_run.append(dict(case=case,seed=seed,region=region,quantity=q,
                                        rms=float(rms[k]),relative_percent=float(100*rms[k]/ref[k])))
                    if seed==SEEDS[0]:first_seed_errors[(region,q)]=float(rms[k])
            with np.load(rd/'frozen_controls.npz') as z:
                if seed==SEEDS[0]:cx,ct=z['x'].copy(),z['t'].copy()
                else:assert np.array_equal(cx,z['x']) and np.array_equal(ct,z['t'])
                all_u0.append(z['u0'].copy()*cfg['u_s']);all_ur.append(z['u_right'].copy()*cfg['u_s'])
            remember(rd/'frozen_controls.npz')
            run_records.append(dict(case=case,seed=seed,iterations=result['iterations'],
                 evaluations=result['evaluations'],training_seconds=result['training_elapsed_seconds'],
                 optimizer_success=result['optimizer_success'],optimizer_message=result['optimizer_message'],
                 final_loss=result['final_loss'],neural_tracking_K=result['neural_tracking_K'],
                 FEM_tracking_K=result['FEM_tracking_K'],
                 maximum_neural_local_Mach=result['maximum_neural_local_Mach'],
                 maximum_FEM_local_Mach=result['replay_metadata']['maximum_local_Mach'],
                 minimum_neural_density=result['minimum_neural_density'],
                 minimum_neural_temperature=result['minimum_neural_temperature']))
        for region in REGIONS:
            for q in QUANTITIES:
                rs=[r for r in per_run if r['case']==case and r['region']==region and r['quantity']==q]
                assert len(rs)==5
                ab=np.array([r['rms'] for r in rs]);rel=np.array([r['relative_percent'] for r in rs])
                summaries.append(dict(case=case,region=region,quantity=q,n_runs=5,
                    mean_rms=float(ab.mean()),sample_sd_rms=float(ab.std(ddof=1)),
                    mean_relative_percent=float(rel.mean()),sample_sd_relative_percent=float(rel.std(ddof=1)),
                    min_relative_percent=float(rel.min()),max_relative_percent=float(rel.max())))
        for name,grid,profiles in [('u0',cx,np.asarray(all_u0)),('u_right',ct,np.asarray(all_ur))]:
            mean=profiles.mean(axis=0)
            spread=float(np.sqrt(np.sum(pl_integral_square(grid,profiles-mean))/(len(SEEDS)-1)))
            mean_norm=float(np.sqrt(pl_integral_square(grid,mean)))
            controls.append(dict(case=case,control=name,n_runs=5,integrated_sample_sd_m_s=spread,
                         relative_to_mean_profile_RMS_percent=100*spread/mean_norm,
                         max_pointwise_range_m_s=float(np.max(np.ptp(profiles,axis=0)))))
            table=[]
            for i,coordinate in enumerate(grid):
                row={'coordinate':coordinate}
                row.update({f'seed_{seed}_m_s':profiles[j,i] for j,seed in enumerate(SEEDS)})
                table.append(row)
            write_csv(a.output/f'{case}_{name}_all_runs.csv',table)
        pairs=[('target',dest/'target_coarse.npz',dest/'target_fine.npz')]
        for kind in ('spatial','temporal','combined'):
            pairs.append((kind,dest/f'seed_{SEEDS[0]}'/'fem_replay.npz',dest/'refinements'/(kind+'.npz')))
        for kind,pa,pb in pairs:
            remember(pa);remember(pb)
            fa,fb=field(pa),field(pb)
            for region,(lo,hi) in bounds.items():
                rms,relative=difference(fa,fb,lo,hi,scales)
                for k,q in enumerate(QUANTITIES):
                    resolution.append(dict(case=case,comparison=kind,region=region,quantity=q,
                         exact_reconstruction_RMS_difference=float(rms[k]),relative_to_fine_RMS_percent=float(relative[k]),
                         ratio_to_first_seed_PINN_FEM_RMS_percent=(float(100*rms[k]/first_seed_errors[(region,q)])
                                                                  if kind!='target' else ''),
                         coarse_time_levels=len(fa['t']),fine_time_levels=len(fb['t'])))
            print(case,kind,'exact FEM reconstruction comparison complete',flush=True)
    for name,rows in [('complete_state_per_run',per_run),('complete_state_summary',summaries),
                      ('refinement_summary',resolution),('control_consistency',controls),('run_summary',run_records)]:
        write_csv(a.output/(name+'.csv'),rows)
    manifest=dict(scope='Four authorized known-data variants, five seeds each; no material/domain cases',
                  cases=list(AUTHORIZED_CASES),seeds=list(SEEDS),all_runs=20,
                  metrics='Physical RMS and relative-to-FEM RMS, global and each eight-scale boundary core',
                  mean_and_sample_sd='Across five whole runs; ddof=1; quadrature points are not statistical replicates',
                  exact_FEM_difference_integration='Tensor-product P1 mass integration on union of spatial/time breakpoints',
                  integration_polynomial_check=integral,
                  maximum_recomputed_principal_metric_difference=max_metric_difference,
                  inputs=input_records)
    (a.output/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Verified all 20 runs and summarized complete-state and refinement metrics.',flush=True)


if __name__=='__main__':main()
