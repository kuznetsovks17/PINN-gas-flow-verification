#!/usr/bin/env python3
"""Reproduce verification diagnostics from compact saved arrays; no model training/PDE solve."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def write_json(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def write_csv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stats(v):
    a=np.asarray(v,dtype=float)
    return dict(n=int(len(a)),mean=float(a.mean()),sample_sd=float(a.std(ddof=1)),minimum=float(a.min()),maximum=float(a.max()))
def square_integral(grid,y):
    return np.sum(np.diff(grid)*(y[...,:-1]**2+y[...,:-1]*y[...,1:]+y[...,1:]**2)/3,axis=-1)
def gauss(grid,order):
    z,w=np.polynomial.legendre.leggauss(order);h=np.diff(grid)/2
    return ((grid[:-1,None]+grid[1:,None])/2+h[:,None]*z).ravel(),(h[:,None]*w).ravel()
def recovery_error(grid,y,truth,order=16):
    x,w=gauss(grid,order);return float(np.sqrt(w@((np.interp(x,grid,y)-truth(x))**2)))


def analyze(inputs,out):
    if (out/'summary.json').exists():raise FileExistsError('Choose a new --output; completed diagnostics are not silently overwritten.')
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((inputs/'provenance.json').read_text())
    for name,item in manifest['input_files'].items():assert sha(inputs/name)==item['sha256']
    meta=json.loads((inputs/'metadata.json').read_text());physical=meta['physical']
    us,Ts,eps=(physical[k] for k in ('u_s_m_s','T_ref_K','startup_eps'))
    def ramp(t):return (t+eps*np.expm1(-t/eps))/(1+eps*np.expm1(-1/eps))
    def true_initial(x):return us*(.5+.02*np.sin(np.pi*x)**2*np.sin(6*np.pi*x))
    def true_right(t):return us*(.5-.025*ramp(t))
    # Known-control errors: continuous known generator versus exported P1 functions.
    controls=load(inputs/'control_A_arrays.npz');seeds=controls['seeds'];control_rows=[];control_summary={};point_rows=[];control_plot=[]
    for control,grid,values,truth in [('u0',controls['x'],controls['initial_m_s'],true_initial),('uR',controls['tau'],controls['right_m_s'],true_right)]:
        baseline_error=recovery_error(grid,np.full(len(grid),us*.5),truth)
        mean=values.mean(axis=0);sd=values.std(axis=0,ddof=1)
        spread=float(np.sqrt(np.sum(square_integral(grid,values-mean))/9))
        rows=[]
        for i,seed in enumerate(seeds):
            err=recovery_error(grid,values[i],truth);err8=recovery_error(grid,values[i],truth,8)
            assert abs(err-err8)<1e-11
            row=dict(case='A',seed=int(seed),control=control,RMS_error_m_s=err,generating_variation_RMS_m_s=baseline_error,
                constant_half_speed_RMS_error_m_s=baseline_error,error_percent_of_generating_variation=100*err/baseline_error)
            rows.append(row);control_rows.append(row)
        control_summary[control]=dict(RMS_error_m_s=stats([r['RMS_error_m_s'] for r in rows]),
            error_percent_of_generating_variation=stats([r['error_percent_of_generating_variation'] for r in rows]),
            generating_variation_RMS_m_s=baseline_error,integrated_sample_spread_m_s=spread,
            ensemble_mean_control_RMS_error_m_s=recovery_error(grid,mean,truth),
            constant_half_speed_closer_in_all_runs=all(r['RMS_error_m_s']>baseline_error for r in rows))
        for j,s in enumerate(grid):
            control_plot.append(dict(control=control,coordinate=float(s),true_m_per_s=float(truth(s)),
                mean_m_per_s=float(mean[j]),sample_sd_m_per_s=float(sd[j]),
                **{f'seed_{int(seed)}_m_per_s':float(values[i,j]) for i,seed in enumerate(seeds)}))
    assert abs(control_summary['u0']['generating_variation_RMS_m_s']-us*.02*np.sqrt(3)/4)<1e-12
    for i,seed in enumerate(seeds):
        for x in (5/12,7/12):
            point_rows.append(dict(seed=int(seed),x=x,known_initial_m_s=float(true_initial(x)),
                recovered_initial_m_s=float(np.interp(x,controls['x'],controls['initial_m_s'][i]))))
    write_csv(out/'case_A_control_errors.csv',control_rows);write_csv(out/'case_A_point_values.csv',point_rows)
    write_csv(out/'control_A_plot.csv',control_plot)
    # Signed changes: interior core edge minus the corresponding wall at BOTH sides.
    core=load(inputs/'core_velocity_samples.npz');wt=core['wt']/core['wt'].sum();tq=core['t_quad'];tp=core['t_plot']
    assert np.all(wt>0) and len(wt)==120 and len(tp)==401
    core_rows=[];plot_rows=[];quad_rows=[];core_summary={}
    for ci,case in enumerate(core['cases']):
        core_summary[str(case)]={}
        for side,iw,ie in [('left',0,1),('right',3,2)]:
            sub=[]
            for si,seed in enumerate(core['seeds']):
                n=core['neural_quad'][ci,si,:,ie]-core['neural_quad'][ci,si,:,iw]
                f=core['fem_quad'][ci,si,:,ie]-core['fem_quad'][ci,si,:,iw];error=n-f
                row=dict(case=str(case),seed=int(seed),side=side,discrepancy_RMS_m_s=float(np.sqrt(wt@error**2)),
                    PINN_change_RMS_m_s=float(np.sqrt(wt@n**2)),FEM_change_RMS_m_s=float(np.sqrt(wt@f**2)),
                    PINN_signed_time_mean_m_s=float(wt@n),FEM_signed_time_mean_m_s=float(wt@f),
                    signed_discrepancy_time_mean_m_s=float(wt@error))
                sub.append(row);core_rows.append(row)
                for ti,t in enumerate(tq):quad_rows.append(dict(case=str(case),seed=int(seed),side=side,tau=float(t),weight=float(wt[ti]),pinn_change_m_per_s=float(n[ti]),fem_change_m_per_s=float(f[ti])))
                np_=core['neural_plot'][ci,si,:,ie]-core['neural_plot'][ci,si,:,iw]
                fp=core['fem_plot'][ci,si,:,ie]-core['fem_plot'][ci,si,:,iw]
                for ti,t in enumerate(tp):plot_rows.append(dict(case=str(case),seed=int(seed),side=side,tau=float(t),pinn_change_m_per_s=float(np_[ti]),fem_change_m_per_s=float(fp[ti])))
            core_summary[str(case)][side]={k:stats([r[k] for r in sub]) for k in ('discrepancy_RMS_m_s','PINN_change_RMS_m_s','FEM_change_RMS_m_s','PINN_signed_time_mean_m_s','FEM_signed_time_mean_m_s')}
    write_csv(out/'core_velocity_change_metrics.csv',core_rows)
    write_csv(out/'core_velocity_change_quadrature.csv',quad_rows);write_csv(out/'core_velocity_change_plot.csv',plot_rows)
    # Tracking and paired responses on the SAME original physical quadrature.
    temp=load(inputs/'temperature_samples.npz');w=temp['weights']/temp['weights'].sum();X=temp['X']
    assert np.all(w>0) and len(w)==23040
    tracking=[];tracking_summary={}
    for ci,case in enumerate(temp['cases']):
        sub=[]
        for si,seed in enumerate(temp['seeds']):
            n=Ts*(temp['neural_theta'][ci,si]-temp['target_theta'][ci])
            f=Ts*(temp['fem_theta'][ci,si]-temp['target_theta'][ci])
            d=Ts*(temp['neural_theta'][ci,si]-temp['fem_theta'][ci,si])
            Jn,Jf,D2=(float(w@v**2) for v in (n,f,d))
            row=dict(case=str(case),seed=int(seed),PINN_tracking_RMS_K=np.sqrt(Jn),FEM_tracking_RMS_K=np.sqrt(Jf),PINN_FEM_discrepancy_RMS_K=np.sqrt(D2),PINN_tracking_squared_K2=Jn,FEM_tracking_squared_K2=Jf)
            assert abs(row['PINN_tracking_RMS_K']-row['FEM_tracking_RMS_K'])<=row['PINN_FEM_discrepancy_RMS_K']+1e-12
            sub.append(row);tracking.append(row)
        Jn=np.mean([r['PINN_tracking_squared_K2'] for r in sub]);Jf=np.mean([r['FEM_tracking_squared_K2'] for r in sub])
        tracking_summary[str(case)]={k:stats([r[k] for r in sub]) for k in ('PINN_tracking_RMS_K','FEM_tracking_RMS_K','PINN_FEM_discrepancy_RMS_K')}
        tracking_summary[str(case)].update(mean_PINN_squared_tracking_K2=float(Jn),mean_FEM_squared_tracking_K2=float(Jf),
            mean_squared_tracking_increase_percent=float(100*(Jf/Jn-1)),
            mean_tracking_RMS_increase_percent=float(100*(np.mean([r['FEM_tracking_RMS_K'] for r in sub])/np.mean([r['PINN_tracking_RMS_K'] for r in sub])-1)),
            mean_discrepancy_relative_to_8_575_K_percent=float(100*np.mean([r['PINN_FEM_discrepancy_RMS_K'] for r in sub])/8.575))
    write_csv(out/'tracking_per_run.csv',tracking)
    delta=Ts*(temp['warmed_target_theta']-temp['target_theta'][1]);norm2=float(w@delta**2);norm=np.sqrt(norm2)
    analytic=.343*np.sin(np.pi*X[:,0])**2*np.sin(np.pi*X[:,1])**2
    assert np.max(np.abs(delta-analytic))<1e-12 and abs(norm-.343*3/8)<1e-10
    paired=[];paired_summary={}
    for si,seed in enumerate(temp['seeds']):
        for solver,warmkey,basekey in [('PINN','warmed_neural_theta','neural_theta'),('FEM','warmed_fem_theta','fem_theta')]:
            response=Ts*(temp[warmkey][si]-temp[basekey][1,si]);dot=float(w@(response*delta));err2=float(w@(response-delta)**2)
            paired.append(dict(seed=int(seed),solver=solver,target_increment_RMS_K=float(norm),alpha=dot/norm2,
                pattern_error_RMS_K=float(np.sqrt(err2)),eta=float(np.sqrt(err2/norm2)),response_RMS_K=float(np.sqrt(w@response**2))))
    for solver in ('PINN','FEM'):
        sub=[r for r in paired if r['solver']==solver]
        paired_summary[solver]={k:stats([r[k] for r in sub]) for k in ('alpha','pattern_error_RMS_K','eta','response_RMS_K')}
        paired_summary[solver]['positive_projection_runs']=sum(r['alpha']>0 for r in sub)
    write_csv(out/'paired_response_per_run.csv',paired)
    baseline_difference=Ts*(temp['generating_FEM_theta']-temp['target_theta'][1]);Jbaseline=float(w@baseline_difference**2);Rbaseline=float(np.sqrt(Jbaseline))
    B=tracking_summary['B'];baseline=dict(tracking_B_RMS_K=Rbaseline,squared_tracking_B_K2=Jbaseline,
        reference=meta['baseline'],B_recovered_FEM_mean_RMS_K=B['FEM_tracking_RMS_K']['mean'],
        mean_RMS_reduction_percent=100*(1-B['FEM_tracking_RMS_K']['mean']/Rbaseline),
        mean_squared_objective_reduction_percent=100*(1-B['mean_FEM_squared_tracking_K2']/Jbaseline),
        all10_replays_improve_on_existing_controller=B['FEM_tracking_RMS_K']['maximum']<Rbaseline)
    summary=dict(scope='Saved-data postprocessing only; no new training or PDE solves.',control_A=control_summary,
        signed_core_velocity_changes=core_summary,paired_response=dict(target_increment_RMS_K=float(norm),summary=paired_summary),
        tracking=tracking_summary,existing_generating_controller_B_comparison=baseline,
        interpretation=dict(core_change='Net velocity change over the fixed eight-length reference core, interior minus wall; not wall shear or an asymptotic jump.',
            paired='alpha is the signed projection; eta is relative RMS error of the complete requested pattern. Each seed pair is calculated before ensemble summaries.',
            control='Between-run spread and generating-control discrepancy are distinct. No uniqueness or cause-of-recovery-error inference is made.',
            tracking='Squared tracking objective change is distinct from temperature-field relative error.',
            baseline='The existing Case-A generating controller is admissible and unoptimized for B. No optimality or constant-control comparison is implied.'))
    write_json(out/'summary.json',summary)
    files={str(p.relative_to(out)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(out.iterdir()) if p.is_file()}
    write_json(out/'result_manifest.json',dict(analysis_script_sha256=sha(Path(__file__)),input_provenance_sha256=sha(inputs/'provenance.json'),
        new_training=0,new_PDE_solves=0,files=files))
    print(json.dumps({'core_discrepancy_RMS_m_s':{c:{side:v['discrepancy_RMS_m_s'] for side,v in sides.items()} for c,sides in core_summary.items()},
        'paired_response':summary['paired_response'],'baseline_B_RMS_K':Rbaseline},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,default=HERE/'inputs');p.add_argument('--output',type=Path,default=HERE.parent/'build'/'diagnostics')
    a=p.parse_args();analyze(a.inputs.resolve(),a.output.resolve())
