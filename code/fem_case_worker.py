"""Independent FEM process for a fully specified case and optional frozen controls.

No PINN checkpoint, target observation, or neural implementation is read here.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from case_definitions import CasePhysics, CaseP1Solver, mesh, generating_initial_velocity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case-file', type=Path, required=True)
    p.add_argument('--controls', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--factor', type=int, default=1)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--role', required=True)
    a = p.parse_args()
    spec = json.loads(a.case_file.read_text())
    c = CasePhysics(**spec['physics']).validate()
    controls_hash = None
    if a.controls:
        controls_hash = hashlib.sha256(a.controls.read_bytes()).hexdigest()
        with np.load(a.controls, allow_pickle=False) as z:
            cx, ct, cu, cr = (z[k].copy() for k in ('x','t','u0','u_right'))
        u0 = lambda x: np.interp(x,cx,cu)
        ur = lambda t: float(np.interp(t,ct,cr))
    else:
        u0 = lambda x: generating_initial_velocity(x,c)
        ur = c.generating_right_velocity
    solver = CaseP1Solver(mesh(c,a.factor), c, u0=u0, u_right=ur,
                          stabilization='supg', time_scheme='bdf2', quad_order=3)
    t, q, logs = solver.solve(a.steps, snapshot_times=np.linspace(0,1,a.steps+1), progress=0)
    if not np.isfinite(q).all() or np.min(q[:,:,[0,2]]) <= 0:
        raise FloatingPointError('Nonfinite or nonpositive forward state.')
    if any(name in sys.modules for name in ('tensorflow','model_extension','neural_loss','pinn_ad')):
        raise RuntimeError('Independent FEM worker imported a neural implementation.')
    solver.last_solve.update(case_id=spec['case_id'], role=a.role,
        case_file_sha256=hashlib.sha256(a.case_file.read_bytes()).hexdigest(),
        controls_sha256=controls_hash, observations_assimilated=False,
        neural_checkpoint_read=False, saved_all_internal_time_levels=True,
        minimum_density=float(q[:,:,0].min()), minimum_temperature=float(q[:,:,2].min()),
        minimum_velocity=float(q[:,:,1].min()), maximum_velocity=float(q[:,:,1].max()),
        maximum_local_Mach=float(np.max(c.Ma*np.abs(q[:,:,1])/np.sqrt(q[:,:,2]))))
    solver.save(a.output,t,q,logs)
    if a.controls and hashlib.sha256(a.controls.read_bytes()).hexdigest()!=controls_hash:
        raise RuntimeError('Frozen velocity controls changed during replay.')
    print(json.dumps(solver.last_solve,indent=2))


if __name__ == '__main__':
    main()
