"""Run the approved physical-data campaign using shared case definitions.

Every case uses a new forward-generated temperature target; only temperature
labels enter inverse training. Independent replay reads frozen velocity traces.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from dataclasses import asdict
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
from case_definitions import (AUTHORIZED_CASES, SEEDS, MATERIAL, make_physics,
                              make_neural_config, physics_grid, temperature_grid, mesh)

HERE = Path(__file__).resolve().parent
CHECKPOINTS = (0,25,50,100,200,350,500)
REFINEMENTS = {'spatial':(2,400),'temporal':(1,800),'combined':(2,800)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def run_fem(case_dir, output, *, controls=None, factor=1, steps=400, role):
    if output.exists() or output.with_suffix('.json').exists():
        raise FileExistsError(f'Forward result already exists: {output}')
    output.parent.mkdir(parents=True,exist_ok=True)
    cmd = [sys.executable, str(HERE/'fem_case_worker.py'), '--case-file',str(case_dir/'case.json'),
           '--output',str(output),'--factor',str(factor),'--steps',str(steps),'--role',role]
    if controls is not None:
        cmd += ['--controls',str(controls)]
    with output.with_suffix('.log').open('w') as log:
        subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
    meta = json.loads(output.with_suffix('.json').read_text())
    assert meta['completed'] and not meta['observations_assimilated']
    if controls is not None:
        assert meta['controls_sha256']==sha(controls)
    return meta


def load_field(path):
    with np.load(path,allow_pickle=False) as z:
        data = {k:z[k].copy() for k in ('x','t','q')}
    data['interpolate'] = RegularGridInterpolator((data['t'],data['x']),data['q'],bounds_error=True)
    return data


def prepare(archive, output, case):
    dest = output/case
    if (dest/'case.json').exists():
        raise FileExistsError(f'Case already prepared: {dest}')
    dest.mkdir(parents=True,exist_ok=True)
    c = make_physics(case)
    cfg = make_neural_config(archive,c)
    specification = dict(case_id=case,physics=asdict(c),material=MATERIAL,
        neural_config=cfg,seeds=list(SEEDS),iteration_budget=500,
        target='Piecewise-bilinear temperature from the new 1344-element/800-step generating-control FEM solution',
        initial_generating_velocity='0.5+0.02*sin(pi*x)^2*sin(6*pi*x)',
        right_generating_velocity='initial_velocity+left_velocity_ramp*r_startup_eps(tau)',
        target_velocity_density_labels_used=False,
        snapshots='All internal time levels retained for targets and independent replay',
        temporal_grid_rule='Original panels plus startup_eps/2, startup_eps, 2*startup_eps when needed',
        architecture_parameters=3661,optimizer=dict(method='L-BFGS-B',maxiter=500,maxfun=1500,
                    maxcor=50,maxls=30,ftol=1e-14,gtol=1e-9),
        code_sha256={p.name:sha(p) for p in sorted(HERE.glob('*.py'))},
        software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__))
    write_json(dest/'case.json',specification)
    for name,g in [('physics_grid',physics_grid(cfg)),
                   ('temperature_training_quadrature',temperature_grid(cfg)),
                   ('temperature_evaluation_quadrature',temperature_grid(cfg,evaluation=True))]:
        np.savez_compressed(dest/(name+'.npz'),**g)
    for name,factor,steps in [('target_coarse',1,400),('target_fine',2,800)]:
        meta = run_fem(dest,dest/(name+'.npz'),factor=factor,steps=steps,
                       role='Prescribed-control target generation and refinement check')
        print(case,name,'completed',meta['elapsed_seconds'],flush=True)
    fine = load_field(dest/'target_fine.npz')
    for name in ('temperature_training_quadrature','temperature_evaluation_quadrature'):
        path = dest/(name+'.npz')
        with np.load(path) as z:
            g = {k:z[k].copy() for k in z.files}
        g['theta_d'] = fine['interpolate'](g['X'][:,[1,0]])[:,2]
        np.savez_compressed(path,**g)
    write_json(dest/'prepared.json',dict(completed=True,target_sha256=sha(dest/'target_fine.npz'),
                                       case_sha256=sha(dest/'case.json')))


def load_grid(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


def predict(obj, w, points, batch=1024):
    return np.concatenate([obj.predict(w,points[i:i+batch]) for i in range(0,len(points),batch)])


def region_metrics(neural,fem,grid,cfg):
    x,w = grid['X'][:,0],grid['weights']
    scales = np.array([cfg['rho_s'],cfg['u_s'],cfg['T_ref']])
    masks = {'global':np.ones(len(x),dtype=bool),'left_core':x<8*cfg['ell_left'],
             'right_core':x>1-8*cfg['ell_right']}
    result = {}
    for name,mask in masks.items():
        ww = w[mask]/w[mask].sum()
        delta = (neural[mask]-fem[mask])*scales
        rms = np.sqrt(np.sum(ww[:,None]*delta**2,axis=0))
        ref = np.sqrt(np.sum(ww[:,None]*(fem[mask]*scales)**2,axis=0))
        result[name] = {key:dict(rms=float(rms[i]),relative_percent=float(100*rms[i]/ref[i]),
                                fem_rms=float(ref[i]),sampled_max_abs=float(np.max(np.abs(delta[:,i]))))
                        for i,key in enumerate(('density','velocity','temperature'))}
    return result


def train(archive,output,case,seed):
    from neural_loss import ExtensionObjective
    dest = output/case
    if not (dest/'prepared.json').exists():
        raise RuntimeError('Prepare and verify the generating targets first.')
    run = dest/f'seed_{seed}'
    if (run/'result.json').exists():
        raise FileExistsError(f'Completed run exists: {run}')
    run.mkdir(parents=True,exist_ok=True)
    spec = json.loads((dest/'case.json').read_text())
    c = make_physics(case)
    cfg = make_neural_config(archive,c,seed)
    physics = load_grid(dest/'physics_grid.npz')
    training = load_grid(dest/'temperature_training_quadrature.npz')
    ev = load_grid(dest/'temperature_evaluation_quadrature.npz')
    source = archive/'experiments/convergence_revision/results/A_original'/f'seed_{seed}'/'initial_weights.npz'
    with np.load(source) as z:
        initial = z['parameters'].copy()
    np.savez_compressed(run/'initial_weights.npz',parameters=initial)
    obj = ExtensionObjective(archive,training['theta_d'],cfg=cfg,
                             physics_grid=physics,temperature_grid=training)
    diagonal = np.asarray(obj.diagonal)
    if initial.shape != (3661,) or diagonal.shape != initial.shape:
        raise ValueError('Architecture or initial parameter vector differs from the agreed fixed network.')
    write_json(run/'model.json',dict(config=cfg,parameters=3661,seed=seed,
                initial_source_sha256=sha(source),initial_weights_sha256=hashlib.sha256(initial.tobytes()).hexdigest()))
    state = {}; history=[]; iteration=0; evaluations=0; objective_seconds=0.
    started = time.perf_counter()
    def loss_grad(z):
        nonlocal evaluations,objective_seconds
        tic = time.perf_counter()
        loss,grad,parts = obj.value_gradient(z*diagonal)
        objective_seconds += time.perf_counter()-tic
        evaluations += 1
        if not np.isfinite(loss) or not np.isfinite(grad).all():
            raise FloatingPointError('Nonfinite objective or gradient.')
        state.update(z=z.copy(),loss=float(loss),parts={k:float(v) for k,v in parts.items()})
        return float(loss),grad*diagonal
    def record(z):
        if not np.array_equal(z,state['z']):
            loss_grad(z)
        values = predict(obj,z*diagonal,ev['X'])
        track = cfg['T_ref']*np.sqrt(np.dot(ev['weights'],(values[:,2]-ev['theta_d'])**2))
        history.append(dict(iteration=iteration,evaluations=evaluations,loss=state['loss'],
                            parts=state['parts'],neural_tracking_K=float(track),
                            elapsed_seconds=time.perf_counter()-started))
        np.savez_compressed(run/f'checkpoint_{iteration:04d}.npz',parameters=z*diagonal)
        write_json(run/'history.json',history)
        print(case,seed,'iteration',iteration,'loss',state['loss'],'seconds',time.perf_counter()-started,flush=True)
    def callback(z):
        nonlocal iteration
        iteration += 1
        if iteration in CHECKPOINTS:
            record(z)
    z0 = initial/diagonal
    loss_grad(z0); record(z0)
    res = minimize(loss_grad,z0,jac=True,method='L-BFGS-B',callback=callback,
                   options=dict(maxiter=500,maxfun=1500,maxcor=50,maxls=30,ftol=1e-14,gtol=1e-9))
    if history[-1]['iteration'] != iteration:
        record(res.x)
    w = res.x*diagonal
    train_seconds = time.perf_counter()-started
    arrays = obj.arrays(w)
    np.savez_compressed(run/'weights.npz',**{f'v{i:03d}':a for i,a in enumerate(arrays)})
    neural = predict(obj,w,ev['X'])
    if np.min(neural[:,[0,2]]) <= 0:
        raise FloatingPointError('Nonpositive final neural thermodynamic state on the verification grid.')
    xc,tc = mesh(c,4),np.linspace(0,1,1601)
    controls = run/'frozen_controls.npz'
    np.savez_compressed(controls,x=xc,t=tc,
        u0=predict(obj,w,np.c_[xc,0*xc])[:,1],
        u_right=predict(obj,w,np.c_[np.ones_like(tc),tc])[:,1])
    meta = run_fem(dest,run/'fem_replay.npz',controls=controls,
                   role='Independent forward replay of frozen inverse PINN velocity controls')
    field = load_field(run/'fem_replay.npz')
    fem = field['interpolate'](ev['X'][:,[1,0]])
    np.savez_compressed(run/'evaluation_fields.npz',neural=neural,fem=fem)
    result = dict(case=case,seed=seed,completed=True,iterations=iteration,evaluations=evaluations,
        fixed_iteration_budget=500,training_elapsed_seconds=train_seconds,
        objective_evaluation_seconds=objective_seconds,final_loss=float(res.fun),
        optimizer_success=bool(res.success),optimizer_status=int(res.status),optimizer_message=str(res.message),
        controls_sha256=sha(controls),target_sha256=sha(dest/'target_fine.npz'),
        case_sha256=sha(dest/'case.json'),metrics=region_metrics(neural,fem,ev,cfg),
        neural_tracking_K=float(cfg['T_ref']*np.sqrt(ev['weights']@(neural[:,2]-ev['theta_d'])**2)),
        FEM_tracking_K=float(cfg['T_ref']*np.sqrt(ev['weights']@(fem[:,2]-ev['theta_d'])**2)),
        minimum_neural_density=float(neural[:,0].min()),minimum_neural_temperature=float(neural[:,2].min()),
        maximum_neural_local_Mach=float(np.max(cfg['Ma']*np.abs(neural[:,1])/np.sqrt(neural[:,2]))),
        replay_metadata=meta)
    write_json(run/'result.json',result)
    print(case,seed,'complete',json.dumps(result['metrics']['global']),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',choices=AUTHORIZED_CASES,required=True)
    task = p.add_mutually_exclusive_group(required=True)
    task.add_argument('--prepare',action='store_true')
    task.add_argument('--seed',type=int,choices=SEEDS)
    task.add_argument('--refine',choices=REFINEMENTS)
    a = p.parse_args()
    archive = a.archive.resolve()
    if (archive/'archived-study').is_dir(): archive=archive/'archived-study'
    output = a.output.resolve()
    if a.prepare:
        prepare(archive,output,a.case)
    elif a.seed is not None:
        train(archive,output,a.case,a.seed)
    else:
        factor,steps = REFINEMENTS[a.refine]
        dest = output/a.case
        run_fem(dest,dest/'refinements'/(a.refine+'.npz'),
                 controls=dest/f'seed_{SEEDS[0]}'/'frozen_controls.npz',factor=factor,steps=steps,
                 role=f'Independent {a.refine} refinement of prespecified seed {SEEDS[0]}')


if __name__ == '__main__':
    main()
