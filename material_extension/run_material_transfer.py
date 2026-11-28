#!/usr/bin/env python3
"""Reproduce the approved single-run argon/case-B transfer experiment.

Exactly one inverse training and two independent FEM replays are performed by
--all.  Target values are analytical, so no target-generation solve is needed.
Existing results cannot be overwritten; use a new --output for reproduction.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np
import scipy
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
sys.path.insert(0, str(PACKAGE/'code'))
from case_definitions import CasePhysics, make_neural_config, physics_grid, temperature_grid, mesh
from neural_loss import ExtensionObjective

CASE_ID = 'argon_B'
SEED = 150001
CHECKPOINTS = (0,25,50,100,200,350,500)
OPTIMIZER = dict(maxiter=500, maxfun=1500, maxcor=50, maxls=30, ftol=1e-14, gtol=1e-9)
QUANTITIES = ('density','velocity','temperature')
DERIVED = ('pressure','mass_flux','total_energy_density')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def write_csv(path, rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def grid(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def target(X, c):
    x,t=np.asarray(X).T
    g=10*x**3-15*x**4+6*x**5
    return 1-c.drop*g-c.drop*c.ramp(t)+.005*np.sin(np.pi*x)**2*np.sin(np.pi*t)**2


def predict(obj,w,X,batch=1024):
    return np.concatenate([obj.predict(w,X[i:i+batch]) for i in range(0,len(X),batch)])


def material_configuration(archive):
    source=PACKAGE/'gas_proposal/proposed_materials_and_scales.csv'
    rows=list(csv.DictReader(source.open()))
    row=next(r for r in rows if r['name']=='argon_higher_Re_proposal')
    R,cp,cv,mu,k=(float(row[n]) for n in ('R_J_kg_K','cp_J_kg_K','cv_J_kg_K','mu_Pa_s','conductivity_W_m_K'))
    gamma=cp/cv; Pr=mu*cp/k
    T_ref,rho_s,Re,Ma,Sh=343.,2.,5e7,1.,1.
    u_s=Ma*np.sqrt(gamma*R*T_ref)
    length=Re*mu/(rho_s*u_s); duration=Sh*length/u_s
    c=CasePhysics(Re=Re,Pe=Re*Pr,gamma=gamma,Ma=Ma,Sh=Sh,T_ref=T_ref,
                  rho_s=rho_s,u_s=float(u_s),X_phys=float(length),T_phys=float(duration)).validate()
    material=dict(name='argon',model='constant-property ideal gas',reference_temperature_K=T_ref,
                  R=R,cp=cp,cv=cv,viscosity=mu,conductivity=k,
                  property_convention='Recorded NIST Shomate heat capacity and dilute-gas transport values frozen at 343 K; no rounding before calculation',
                  source='gas_proposal/proposed_materials_and_scales.csv: argon_higher_Re_proposal',
                  source_sha256=sha(source))
    cfg=make_neural_config(archive,c,SEED)
    cfg['material']=material.copy()
    cfg['target_kind']='analytic_case_B'
    cfg['target_B_amplitude']=.005
    assert abs(cp-cv-R)<1e-12
    assert np.isclose(c.Re,rho_s*u_s*length/mu,rtol=2e-15)
    assert np.isclose(c.Pe,rho_s*cp*u_s*length/k,rtol=2e-15)
    assert np.isclose(c.Sh,duration*u_s/length,rtol=2e-15)
    assert max(32*cfg['ell_left'],32*cfg['ell_right'])<.02
    return c,material,cfg


def prepare(archive,dest):
    if (dest/'case.json').exists():raise FileExistsError('Case already prepared; choose a new output directory.')
    dest.mkdir(parents=True,exist_ok=True)
    c,material,cfg=material_configuration(archive)
    spec=dict(case_id=CASE_ID,physics=asdict(c),material=material,neural_config=cfg,
              seeds=[SEED],iteration_budget=500,target='Analytical case-B target',
              target_formula='1-d*(10*x**3-15*x**4+6*x**5)-d*r(tau)+0.005*sin(pi*x)**2*sin(pi*tau)**2',
              target_generation_FEM_solves=0,target_velocity_density_labels_used=False,
              baseline=dict(elements=672,time_steps=400),combined_refinement=dict(elements=1344,time_steps=800),
              architecture_parameters=3661,optimizer=dict(method='L-BFGS-B',**OPTIMIZER),
              controls_export=dict(spatial_nodes=2689,temporal_nodes=1601,interpolant='piecewise linear'),
              output_times='Every internal FEM time level; no sparse-time reconstruction in this transfer experiment',
              statistical_scope='One prespecified initialization; deterministic transfer example, no ensemble statistics',
              approved_scope='One inverse training, one baseline FEM replay, one combined-refined FEM replay',
              software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
              code_sha256={str(p.relative_to(PACKAGE)):sha(p) for p in [Path(__file__),*sorted((PACKAGE/'code').glob('*.py'))]})
    write_json(dest/'case.json',spec)
    for name,g in [('physics_grid',physics_grid(cfg)),('temperature_training_quadrature',temperature_grid(cfg)),
                   ('temperature_evaluation_quadrature',temperature_grid(cfg,evaluation=True))]:
        if 'weights' in g:g['theta_d']=target(g['X'],c)
        np.savez_compressed(dest/(name+'.npz'),**g)
    write_json(dest/'prepared.json',dict(completed=True,case_sha256=sha(dest/'case.json'),
                                       analytical_target=True,FEM_target_generation_count=0))
    print('Prepared argon case with analytical B target; no flow solve.',flush=True)


def make_objective(archive,dest):
    spec=json.loads((dest/'case.json').read_text());cfg=spec['neural_config']
    pg=grid(dest/'physics_grid.npz');tg=grid(dest/'temperature_training_quadrature.npz')
    return ExtensionObjective(archive,tg['theta_d'],cfg=cfg,physics_grid=pg,temperature_grid=tg)


def hard_checks(obj,w,c):
    x=np.linspace(0,1,257);t=np.linspace(0,1,201)
    ini=predict(obj,w,np.c_[x,0*x]);left=predict(obj,w,np.c_[0*t,t]);right=predict(obj,w,np.c_[1+0*t,t])
    expected_initial=np.c_[c.initial_density(x),c.initial_temperature(x)]
    expected_left=np.asarray([c.left_values(ti) for ti in t])
    expected_right=np.asarray([c.right_temperature(ti) for ti in t])
    checks=dict(initial_density_temperature_max_abs=float(np.max(np.abs(ini[:,[0,2]]-expected_initial))),
                left_state_max_abs=float(np.max(np.abs(left-expected_left))),
                right_temperature_max_abs=float(np.max(np.abs(right[:,2]-expected_right))),
                velocity_corner_u0_left_abs=float(abs(ini[0,1]-expected_left[0,1])),
                velocity_corner_u0_right_abs=float(abs(ini[-1,1]-right[0,1])),
                analytic_target_initial_max_abs=float(np.max(np.abs(target(np.c_[x,0*x],c)-c.initial_temperature(x)))),
                analytic_target_left_max_abs=float(np.max(np.abs(target(np.c_[0*t,t],c)-expected_left[:,2]))),
                analytic_target_right_max_abs=float(np.max(np.abs(target(np.c_[1+0*t,t],c)-expected_right))))
    assert max(checks.values())<2e-12,checks
    return checks


def preflight(obj,initial,c):
    checks=hard_checks(obj,initial,c)
    diagonal=np.asarray(obj.diagonal);z0=initial/diagonal
    val,grad,_=obj.value_gradient(initial);gz=grad*diagonal
    rng=np.random.default_rng(20261125)
    directions=[]
    for i in range(3):
        direction=rng.normal(size=len(initial));direction/=np.linalg.norm(direction)
        analytic=float(gz@direction)
        differences=[]
        for h in (1e-4,3e-5,1e-5):
            plus=obj.value((z0+h*direction)*diagonal)[0]
            minus=obj.value((z0-h*direction)*diagonal)[0]
            finite=(plus-minus)/(2*h)
            relative=abs(finite-analytic)/max(abs(finite),abs(analytic),1e-10)
            differences.append(dict(step=h,finite_difference=finite,analytic_directional_derivative=analytic,relative_error=relative))
        assert min(d['relative_error'] for d in differences)<2e-6,differences
        directions.append(dict(direction_index=i,checks=differences))
    return dict(passed=True,hard_conditions=checks,gradient_directions=directions,
                initial_loss=float(val),parameter_count=int(len(initial)),
                note='Directional finite differences of the scalar objective independently check the reverse-mode gradient; no optimizer or PDE solve was run for this check.')


def train(archive,dest):
    if not (dest/'prepared.json').exists():raise RuntimeError('Prepare case first.')
    run=dest/f'seed_{SEED}'
    if run.exists():raise FileExistsError('Training directory already exists; no silent restart or overwrite.')
    run.mkdir(parents=True)
    spec=json.loads((dest/'case.json').read_text());c=CasePhysics(**spec['physics']).validate();cfg=spec['neural_config']
    obj=make_objective(archive,dest)
    source=archive/'experiments/convergence_revision/results/A_original'/f'seed_{SEED}'/'initial_weights.npz'
    with np.load(source,allow_pickle=False) as z:initial=z['parameters'].copy()
    diagonal=np.asarray(obj.diagonal)
    assert initial.shape==diagonal.shape==(3661,)
    np.savez_compressed(run/'initial_weights.npz',parameters=initial)
    write_json(run/'model.json',dict(config=cfg,parameters=3661,seed=SEED,
                initial_source=str(source.relative_to(archive)),initial_source_sha256=sha(source),
                initial_parameters_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
                fitted_parameters_used_as_start=False))
    pre=preflight(obj,initial,c);write_json(run/'preflight_checks.json',pre)
    print('Preflight passed: known-data liftings, target traces, and 3 directional gradient checks.',flush=True)
    ev=grid(dest/'temperature_evaluation_quadrature.npz')
    state={};history=[];iteration=0;evaluations=0;objective_seconds=0.
    started=time.perf_counter()
    def loss_grad(z):
        nonlocal evaluations,objective_seconds
        tic=time.perf_counter();loss,grad,parts=obj.value_gradient(z*diagonal)
        objective_seconds+=time.perf_counter()-tic;evaluations+=1
        if not np.isfinite(loss) or not np.isfinite(grad).all():raise FloatingPointError('Nonfinite objective/gradient.')
        state.update(z=z.copy(),loss=float(loss),parts={k:float(v) for k,v in parts.items()})
        return float(loss),grad*diagonal
    def record(z):
        if not np.array_equal(z,state['z']):loss_grad(z)
        values=predict(obj,z*diagonal,ev['X'])
        tracking=cfg['T_ref']*np.sqrt(ev['weights']@((values[:,2]-ev['theta_d'])**2))
        history.append(dict(iteration=iteration,evaluations=evaluations,loss=state['loss'],parts=state['parts'],
                            neural_tracking_K=float(tracking),elapsed_seconds=time.perf_counter()-started))
        np.savez_compressed(run/f'checkpoint_{iteration:04d}.npz',parameters=z*diagonal)
        write_json(run/'history.json',history)
        print(CASE_ID,SEED,'iteration',iteration,'loss',state['loss'],'seconds',time.perf_counter()-started,flush=True)
    def callback(z):
        nonlocal iteration
        iteration+=1
        if iteration in CHECKPOINTS:record(z)
    z0=initial/diagonal;loss_grad(z0);record(z0)
    res=minimize(loss_grad,z0,jac=True,method='L-BFGS-B',callback=callback,options=OPTIMIZER)
    if history[-1]['iteration']!=iteration:record(res.x)
    w=res.x*diagonal;training_seconds=time.perf_counter()-started
    np.savez_compressed(run/'final_parameters.npz',parameters=w)
    np.savez_compressed(run/'weights.npz',**{f'v{i:03d}':a for i,a in enumerate(obj.arrays(w))})
    final_hard=hard_checks(obj,w,c);write_json(run/'final_hard_conditions.json',final_hard)
    neural=predict(obj,w,ev['X'])
    assert np.isfinite(neural).all() and np.min(neural[:,[0,2]])>0
    xc,tc=mesh(c,4),np.linspace(0,1,1601)
    controls=run/'frozen_controls.npz'
    np.savez_compressed(controls,x=xc,t=tc,u0=predict(obj,w,np.c_[xc,0*xc])[:,1],
                        u_right=predict(obj,w,np.c_[1+0*tc,tc])[:,1])
    np.savez_compressed(run/'neural_evaluation.npz',neural=neural)
    result=dict(case=CASE_ID,seed=SEED,completed=True,iterations=iteration,evaluations=evaluations,
                inverse_training_count=1,fixed_iteration_budget=500,training_elapsed_seconds=training_seconds,
                objective_evaluation_seconds=objective_seconds,final_loss=float(res.fun),
                optimizer_success=bool(res.success),optimizer_status=int(res.status),optimizer_message=str(res.message),
                controls_sha256=sha(controls),case_sha256=sha(dest/'case.json'),
                neural_tracking_K=float(cfg['T_ref']*np.sqrt(ev['weights']@((neural[:,2]-ev['theta_d'])**2))),
                minimum_neural_density=float(neural[:,0].min()),minimum_neural_temperature=float(neural[:,2].min()),
                maximum_neural_local_Mach=float(np.max(cfg['Ma']*np.abs(neural[:,1])/np.sqrt(neural[:,2]))))
    write_json(run/'training_result.json',result)
    print('Inverse training complete.',json.dumps(result),flush=True)


def replay(dest,kind):
    if kind not in ('baseline','refined'):raise ValueError(kind)
    run=dest/f'seed_{SEED}';output=run/f'fem_{kind}.npz';controls=run/'frozen_controls.npz'
    if output.exists() or output.with_suffix('.json').exists():raise FileExistsError('FEM result already exists.')
    trained=json.loads((run/'training_result.json').read_text())
    assert trained['completed'] and sha(controls)==trained['controls_sha256']
    factor,steps=(1,400) if kind=='baseline' else (2,800)
    cmd=[sys.executable,str(PACKAGE/'code/fem_case_worker.py'),'--case-file',str(dest/'case.json'),
         '--controls',str(controls),'--output',str(output),'--factor',str(factor),'--steps',str(steps),
         '--role',f'Independent {kind} FEM verification of the single argon inverse case; frozen controls; analytical target not read']
    with output.with_suffix('.log').open('w') as log:subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
    meta=json.loads(output.with_suffix('.json').read_text())
    assert meta['completed'] and not meta['observations_assimilated'] and not meta['neural_checkpoint_read']
    assert meta['saved_all_internal_time_levels'] and meta['controls_sha256']==sha(controls)==trained['controls_sha256']
    print(kind,'FEM complete:',meta['elements'],'elements,',meta['steps'],'steps,',meta['elapsed_seconds'],'seconds',flush=True)


def field(path):
    out=grid(path);out['interpolate']=RegularGridInterpolator((out['t'],out['x']),out['q'],bounds_error=True)
    return out


def masks(X,cfg):
    x=X[:,0]
    return {'global':np.ones(len(x),dtype=bool),'left_strip':x<.02,'interior':(x>=.02)&(x<=.98),'right_strip':x>.98,
            'left_core':x<8*cfg['ell_left'],'right_core':x>1-8*cfg['ell_right']}


def dimensional_quantities(q,cfg,gas):
    rho,u,T=(q*np.array([cfg['rho_s'],cfg['u_s'],cfg['T_ref']])).T
    return dict(density=rho,velocity=u,temperature=T,pressure=rho*gas['R']*T,
                mass_flux=rho*u,total_energy_density=rho*(gas['cv']*T+.5*u*u))


def metric_rows(neural,comp,ev,cfg,gas,resolution):
    nn,ff=dimensional_quantities(neural,cfg,gas),dimensional_quantities(comp,cfg,gas)
    rows=[]
    for region,mask in masks(ev['X'],cfg).items():
        ww=ev['weights'][mask]/ev['weights'][mask].sum()
        for quantity in (*QUANTITIES,*DERIVED):
            delta=nn[quantity][mask]-ff[quantity][mask]
            rms=float(np.sqrt(ww@(delta**2)));ref=float(np.sqrt(ww@(ff[quantity][mask]**2)))
            rows.append(dict(case=CASE_ID,seed=SEED,FEM_resolution=resolution,region=region,quantity=quantity,
                             dimensional_RMS=rms,relative_RMS_percent=100*rms/ref,FEM_RMS=ref,
                             sampled_max_abs=float(np.max(np.abs(delta))),verification_nodes=int(mask.sum())))
    return rows


def exact_integral(x,t,d):
    h=np.diff(x)[None,:,None]
    a,b=d[:,:-1,:],d[:,1:,:]
    n=np.sum(h*(a*a+a*b+b*b)/3.,axis=1)
    cross=np.sum(h*(2*a[:-1]*a[1:]+a[:-1]*b[1:]+b[:-1]*a[1:]+2*b[:-1]*b[1:])/6.,axis=1)
    return np.sum(np.diff(t)[:,None]*(n[:-1]+cross+n[1:])/3.,axis=0)


def exact_state_difference(a,b,lo,hi,scales):
    x=np.unique(np.r_[lo,hi,a['x'][(a['x']>lo)&(a['x']<hi)],b['x'][(b['x']>lo)&(b['x']<hi)]])
    t=np.unique(np.r_[a['t'],b['t']]);tt,xx=np.meshgrid(t,x,indexing='ij');query=np.stack((tt,xx),axis=-1)
    av=a['interpolate'](query)*scales;bv=b['interpolate'](query)*scales
    rms=np.sqrt(exact_integral(x,t,av-bv)/((hi-lo)*(t[-1]-t[0])))
    ref=np.sqrt(exact_integral(x,t,bv)/((hi-lo)*(t[-1]-t[0])))
    return rms,100*rms/ref


def analyze(dest):
    spec=json.loads((dest/'case.json').read_text());cfg=spec['neural_config'];gas=spec['material']
    run=dest/f'seed_{SEED}';ev=grid(dest/'temperature_evaluation_quadrature.npz');neural=grid(run/'neural_evaluation.npz')['neural']
    baseline,refined=(field(run/f'fem_{kind}.npz') for kind in ('baseline','refined'))
    bb=baseline['interpolate'](ev['X'][:,[1,0]]);rr=refined['interpolate'](ev['X'][:,[1,0]])
    np.savez_compressed(run/'evaluation_fields.npz',neural=neural,fem_baseline=bb,fem_refined=rr)
    rows=metric_rows(neural,bb,ev,cfg,gas,'672/400')+metric_rows(neural,rr,ev,cfg,gas,'1344/800')
    analysis=dest/'analysis';analysis.mkdir(exist_ok=True)
    write_csv(analysis/'complete_state_and_derived_metrics.csv',rows)
    old={(r['region'],r['quantity']):r for r in rows if r['FEM_resolution']=='672/400'}
    sensitivity=[]
    for r in rows:
        if r['FEM_resolution']!='1344/800':continue
        o=old[r['region'],r['quantity']]
        sensitivity.append(dict(case=CASE_ID,region=r['region'],quantity=r['quantity'],
             baseline_PINN_FEM_RMS=o['dimensional_RMS'],refined_PINN_FEM_RMS=r['dimensional_RMS'],
             signed_RMS_change=r['dimensional_RMS']-o['dimensional_RMS'],
             signed_relative_RMS_change_percent=100*(r['dimensional_RMS']-o['dimensional_RMS'])/o['dimensional_RMS'],
             baseline_relative_RMS_percent=o['relative_RMS_percent'],refined_relative_RMS_percent=r['relative_RMS_percent']))
    write_csv(analysis/'refinement_metric_sensitivity.csv',sensitivity)
    # Independent exact integration check for the bilinear reconstruction operation.
    x=np.array([0.,.07,.41,1.]);t=np.array([0.,.23,.61,1.]);tt,xx=np.meshgrid(t,x,indexing='ij')
    assert np.isclose(exact_integral(x,t,(1+xx+2*tt+3*xx*tt)[...,None])[0],73/6,rtol=1e-14,atol=1e-14)
    bounds={'global':(0.,1.),'left_strip':(0.,.02),'interior':(.02,.98),'right_strip':(.98,1.),
            'left_core':(0.,8*cfg['ell_left']),'right_core':(1-8*cfg['ell_right'],1.)}
    refinement=[];scales=np.array([cfg['rho_s'],cfg['u_s'],cfg['T_ref']])
    for region,(lo,hi) in bounds.items():
        rms,rel=exact_state_difference(baseline,refined,lo,hi,scales)
        for i,q in enumerate(QUANTITIES):
            refinement.append(dict(case=CASE_ID,region=region,quantity=q,exact_FEM_difference_RMS=float(rms[i]),
              relative_to_refined_FEM_RMS_percent=float(rel[i]),
              ratio_to_baseline_PINN_FEM_RMS_percent=100*float(rms[i])/old[region,q]['dimensional_RMS']))
    write_csv(analysis/'exact_FEM_refinement_comparison.csv',refinement)
    track={name:float(cfg['T_ref']*np.sqrt(ev['weights']@((q[:,2]-ev['theta_d'])**2)))
           for name,q in [('PINN',neural),('FEM_baseline',bb),('FEM_refined',rr)]}
    for name,q in [('FEM_baseline',bb),('FEM_refined',rr)]:
        discrepancy=cfg['T_ref']*np.sqrt(ev['weights']@((neural[:,2]-q[:,2])**2))
        assert abs(track['PINN']-track[name])<=discrepancy+1e-12
    metas={kind:json.loads((run/f'fem_{kind}.json').read_text()) for kind in ('baseline','refined')}
    training=json.loads((run/'training_result.json').read_text())
    summary=dict(completed=True,case=CASE_ID,seed=SEED,calculations=dict(inverse_trainings=1,FEM_replays=2,FEM_target_generation=0),
                 tracking_RMS_K=track,training=training,FEM=metas,
                 baseline_metrics=[r for r in rows if r['FEM_resolution']=='672/400'],
                 refined_metrics=[r for r in rows if r['FEM_resolution']=='1344/800'],
                 maximum_absolute_metric_change_percent={
                   'global_state':max(abs(r['signed_relative_RMS_change_percent']) for r in sensitivity if r['region']=='global' and r['quantity'] in QUANTITIES),
                   'core_state':max(abs(r['signed_relative_RMS_change_percent']) for r in sensitivity if r['region'] in ('left_core','right_core') and r['quantity'] in QUANTITIES),
                   'global_derived':max(abs(r['signed_relative_RMS_change_percent']) for r in sensitivity if r['region']=='global' and r['quantity'] in DERIVED),
                   'core_derived':max(abs(r['signed_relative_RMS_change_percent']) for r in sensitivity if r['region'] in ('left_core','right_core') and r['quantity'] in DERIVED)},
                 exact_FEM_refinement=refinement,notes=['Single prespecified initialization; no sample SD or confidence interval.',
                    'Combined refinement is a sensitivity check, not separate spatial/temporal observed orders.',
                    'All targets analytical and all FEM internal time levels saved.'])
    write_json(analysis/'summary.json',summary)
    files={str(f.relative_to(HERE)) if HERE in f.parents else str(f.relative_to(dest.parent)):{'bytes':f.stat().st_size,'sha256':sha(f)}
           for f in sorted(dest.rglob('*')) if f.is_file() and f.name!='experiment_manifest.json'}
    write_json(dest/'experiment_manifest.json',dict(scope=spec['approved_scope'],calculations=summary['calculations'],files=files))
    print('Analysis complete:',json.dumps({'tracking_RMS_K':track,'global_baseline':[r for r in summary['baseline_metrics'] if r['region']=='global'],
               'max_metric_change_percent':summary['maximum_absolute_metric_change_percent']}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=PACKAGE/'archive_inputs')
    parser.add_argument('--output',type=Path,default=PACKAGE/'runs'/CASE_ID)
    actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--all',action='store_true');actions.add_argument('--prepare',action='store_true')
    actions.add_argument('--train',action='store_true');actions.add_argument('--replay',choices=('baseline','refined'))
    actions.add_argument('--analyze',action='store_true')
    args=parser.parse_args();archive=args.archive.resolve();dest=args.output.resolve()
    if (archive/'archived-study').is_dir():archive=archive/'archived-study'
    if args.all:
        prepare(archive,dest);train(archive,dest);replay(dest,'baseline');replay(dest,'refined');analyze(dest)
    elif args.prepare:prepare(archive,dest)
    elif args.train:train(archive,dest)
    elif args.replay:replay(dest,args.replay)
    else:analyze(dest)


if __name__=='__main__':main()
