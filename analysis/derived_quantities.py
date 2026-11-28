#!/usr/bin/env python3
"""Apply the approved pressure, mass-flux and energy metrics to all new cases."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True,help='Directory of freshly generated or explicitly imported run results')
    p.add_argument('--output',type=Path,default=HERE.parent/'build'/'analysis')
    a=p.parse_args();rows=[];summary=[]
    for dest in sorted(a.results.iterdir()):
        if not (dest/'case.json').exists():continue
        spec=json.loads((dest/'case.json').read_text());cfg=spec['neural_config'];gas=spec['material']
        scales=np.array([cfg['rho_s'],cfg['u_s'],cfg['T_ref']])
        with np.load(dest/'temperature_evaluation_quadrature.npz') as z:
            x,w=z['X'][:,0],z['weights']
        regions={'global':np.ones(len(x),dtype=bool),'left_core':x<8*cfg['ell_left'],
                 'right_core':x>1-8*cfg['ell_right']}
        def quantities(q):
            rho,u,T=(q*scales).T
            return {'pressure':rho*gas['R']*T,'mass_flux':rho*u,
                    'total_energy_density':rho*(gas['cv']*T+.5*u*u)}
        for seed in spec['seeds']:
            with np.load(dest/f'seed_{seed}'/'evaluation_fields.npz') as z:
                neural,fem=quantities(z['neural']),quantities(z['fem'])
            for region,mask in regions.items():
                ww=w[mask]/w[mask].sum()
                for q in neural:
                    rms=float(np.sqrt(ww@(neural[q][mask]-fem[q][mask])**2))
                    ref=float(np.sqrt(ww@fem[q][mask]**2))
                    rows.append(dict(case=dest.name,seed=seed,region=region,quantity=q,
                                     rms=rms,relative_percent=100*rms/ref))
        for region in regions:
            for q in neural:
                values=[r for r in rows if r['case']==dest.name and r['region']==region and r['quantity']==q]
                ab=np.array([r['rms'] for r in values]);rel=np.array([r['relative_percent'] for r in values])
                summary.append(dict(case=dest.name,region=region,quantity=q,n_runs=len(values),
                                    mean_rms=float(ab.mean()),sample_sd_rms=float(ab.std(ddof=1)),
                                    mean_relative_percent=float(rel.mean()),sample_sd_relative_percent=float(rel.std(ddof=1))))
    a.output.mkdir(parents=True,exist_ok=True)
    for name,data in [('derived_quantities_per_run',rows),('derived_quantities_summary',summary)]:
        with (a.output/(name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    for q in ('pressure','mass_flux','total_energy_density'):
        rs=[r for r in summary if r['region']=='global' and r['quantity']==q]
        print(q,'maximum global mean relative RMS percent',max(r['mean_relative_percent'] for r in rs))


if __name__=='__main__':main()
