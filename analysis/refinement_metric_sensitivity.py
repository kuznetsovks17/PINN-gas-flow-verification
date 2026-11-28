#!/usr/bin/env python3
"""Evaluate the unchanged PINN-vs-FEM metrics against the saved finer replays."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.interpolate import RegularGridInterpolator

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'code'))
from case_definitions import AUTHORIZED_CASES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True,help='Directory of freshly generated or explicitly imported run results')
    p.add_argument('--output',type=Path,default=HERE.parent/'build'/'analysis')
    a=p.parse_args();rows=[]
    for case in AUTHORIZED_CASES:
        d=a.results/case
        cfg=json.loads((d/'case.json').read_text())['neural_config']
        scales=np.array([cfg['rho_s'],cfg['u_s'],cfg['T_ref']])
        with np.load(d/'temperature_evaluation_quadrature.npz') as z:
            X,w=z['X'],z['weights']
        with np.load(d/'seed_150001/evaluation_fields.npz') as z:
            neural,baseline=z['neural'],z['fem']
        regions={'global':np.ones(len(X),dtype=bool),'left_core':X[:,0]<8*cfg['ell_left'],
                 'right_core':X[:,0]>1-8*cfg['ell_right']}
        for kind in ('spatial','temporal','combined'):
            with np.load(d/'refinements'/(kind+'.npz')) as z:
                finer=RegularGridInterpolator((z['t'],z['x']),z['q'])(X[:,[1,0]])
            for region,mask in regions.items():
                ww=w[mask]/w[mask].sum()
                old=np.sqrt(np.sum(ww[:,None]*((neural[mask]-baseline[mask])*scales)**2,axis=0))
                new=np.sqrt(np.sum(ww[:,None]*((neural[mask]-finer[mask])*scales)**2,axis=0))
                for i,q in enumerate(('density','velocity','temperature')):
                    rows.append(dict(case=case,refinement=kind,region=region,quantity=q,
                                principal_RMS=float(old[i]),refined_comparator_RMS=float(new[i]),
                                signed_RMS_change=float(new[i]-old[i]),
                                signed_relative_change_percent=float(100*(new[i]-old[i])/old[i])))
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'refinement_metric_sensitivity.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for kind in ('spatial','temporal','combined'):
        for group in ('global','core'):
            candidates=[r for r in rows if r['refinement']==kind and
                        (r['region']=='global' if group=='global' else r['region']!='global')]
            best=max(candidates,key=lambda r:abs(r['signed_relative_change_percent']))
            print(kind,group,json.dumps(best))


if __name__=='__main__':main()
