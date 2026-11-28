"""Independent vectorized P1/Newton FEM for the attached open high-Re gas model.

Fields are (rho,u,theta); the original physical PDE and prescribed traces are
unchanged. Initial velocity and right velocity are supplied functions. Default
functions generate NEW synthetic observations; they are not an old FEM cache.

Backward Euler startup and BDF2 (or optional all-BE) advance all three fields
simultaneously. Consistent streamline stabilization includes the element strong
time/advection residual; P1 second spatial derivatives vanish within elements.
Its mesh-dependent parameter also accounts for physical diffusion. The optional
``spatial_gls`` mode retains the spatial-only operator used by the old FreeFEM
example, but is not a byte-identical reproduction of its nodal coefficient
interpolation/Picard implementation. Every accuracy claim needs h/dt refinement.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import time

import numpy as np
from scipy.linalg import solve_banded


@dataclass
class Physics:
    Re: float = 50_000_000.
    Pe: float = 34891218.25231137
    gamma: float = 1007.668 / 720.568
    Ma: float = 1.
    Sh: float = 1.
    drop: float = .025
    startup_eps: float = .05
    rho_left: float = .8
    initial_velocity: float = .5
    T_ref: float = 343.
    rho_s: float = 2.
    u_s: float = 371.09483016203285
    X_phys: float = 1.3765753615509804
    T_phys: float = .003709497545276823

    @classmethod
    def from_config(cls, config):
        values = {name: float(getattr(config, name)) for name in cls.__dataclass_fields__
                  if hasattr(config, name)}
        if hasattr(config, 'chi'):
            values['gamma'] = float(config.chi)
        return cls(**values)

    def validate(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError('All model parameters must be finite.')
        if min(self.Re, self.Pe, self.Ma, self.Sh, self.startup_eps,
               self.rho_left, self.T_ref, self.rho_s, self.u_s,
               self.X_phys, self.T_phys) <= 0 or self.gamma <= 1:
            raise ValueError('Invalid positive transport/physical scales or gamma.')
        if not 0 <= self.drop < .4:
            raise ValueError('Temperature-drop scale must lie in [0,.4).')
        return self

    def ramp(self, t):
        t = np.asarray(t)
        e = self.startup_eps
        return (t+e*np.expm1(-t/e))/(1+e*np.expm1(-1/e))

    def left_values(self, t):
        f = self.drop*self.ramp(t)
        return np.array([self.rho_left, self.initial_velocity-f, 1-f], dtype=float)

    def right_temperature(self, t):
        return float(1-self.drop-self.drop*self.ramp(t))

    def generating_right_velocity(self, t):
        return self.initial_velocity-self.drop*self.ramp(t)

    def initial_temperature(self, x):
        x = np.asarray(x)
        return 1-self.drop*(10*x**3-15*x**4+6*x**5)


def stationary_scales(c=None):
    c = (c or Physics()).validate()
    values = []
    for side, theta in [('left',1.),('right',1-c.drop)]:
        rho, u = c.rho_left/theta, c.initial_velocity
        a = np.array([[u-theta/(c.gamma*c.Ma**2*u), 1/(c.gamma*c.Ma**2)],
                      [(c.gamma-1)*theta, u]])
        d = np.array([1/(rho*c.Re), c.gamma/(rho*c.Pe)])
        eig = np.linalg.eigvals(a/d[:,None]).real
        k = eig.min() if side == 'left' else eig.max()
        values.append(1/abs(k))
    return tuple(values)


def graded_mesh(c=None, *, core_cells=48, tail_cells=96, bulk_cells=384,
                core_span=8., tail_extent=.02):
    """Nested integer refinements retain the same physical grading extents."""
    c = (c or Physics()).validate()
    if any(isinstance(n,bool) or int(n)!=n or n<2 for n in (core_cells,tail_cells,bulk_cells)):
        raise ValueError('Mesh counts must be integers >=2.')
    if not 0 < tail_extent < .5 or core_span <= 0:
        raise ValueError('Invalid fixed grading extents.')
    left,right = stationary_scales(c)
    def wall(ell):
        extent=ell*core_span
        if extent >= tail_extent:
            raise ValueError('Stationary core overlaps the fixed tail extent.')
        return np.r_[np.linspace(0,extent,int(core_cells)+1),
                     np.geomspace(extent,tail_extent,int(tail_cells)+1)[1:]]
    xl,xr = wall(left),wall(right)
    return np.r_[xl, np.linspace(tail_extent,1-tail_extent,int(bulk_cells)+1)[1:-1],
                 1-xr[::-1]]


class FastP1Solver:
    def __init__(self, x, c=None, *, u0=None, u_right=None,
                 stabilization='supg', time_scheme='bdf2', quad_order=3):
        self.c = (c or Physics()).validate()
        self.x = np.asarray(x,dtype=float)
        if self.x.ndim!=1 or len(self.x)<3 or not np.isfinite(self.x).all():
            raise ValueError('Expected a finite 1-D mesh.')
        if np.any(np.diff(self.x)<=0) or self.x[0]!=0 or self.x[-1]!=1:
            raise ValueError('Mesh must increase strictly from 0 to 1.')
        if stabilization not in ('supg','spatial_gls','none') or time_scheme not in ('bdf2','be'):
            raise ValueError('Unknown stabilization or time scheme.')
        self.stabilization, self.time_scheme = stabilization,time_scheme
        self.u0,self.u_right = u0,u_right
        self.n,self.ne = len(self.x),len(self.x)-1
        self.h = np.diff(self.x)
        z,w=np.polynomial.legendre.leggauss(int(quad_order))
        z=(z+1)/2
        self.N=np.c_[1-z,z]
        self.Nx=np.array([-1.,1.])[None,:]/self.h[:,None]
        self.qw=self.h[:,None]*w[None,:]/2
        self.connectivity=np.c_[np.arange(self.ne),np.arange(1,self.n)]
        self.dof=(3*self.connectivity[:,:,None]+np.arange(3)[None,None,:]).reshape(self.ne,6)
        rows=np.broadcast_to(self.dof[:,:,None],(self.ne,6,6))
        cols=np.broadcast_to(self.dof[:,None,:],(self.ne,6,6))
        self.band_rows=(5+rows-cols).ravel()
        self.band_cols=cols.ravel()
        self.fixed=np.array([0,1,2,3*(self.n-1)+1,3*(self.n-1)+2])
        self.free=np.setdiff1d(np.arange(3*self.n),self.fixed)
        self.fixed_band=[]
        for row in self.fixed:
            col=np.arange(max(0,row-5),min(3*self.n,row+6))
            self.fixed_band.append((5+row-col,col))
        # For mapping band entries to physical matrix row scales.
        bc=np.broadcast_to(np.arange(3*self.n),(11,3*self.n))
        br=bc+np.arange(-5,6)[:,None]
        self.valid_band=(br>=0)&(br<3*self.n)
        self.matrix_rows=br[self.valid_band]
        self.last_solve=None

    def initial(self):
        theta=self.c.initial_temperature(self.x)
        u=(np.full(self.n,self.c.initial_velocity) if self.u0 is None
           else np.asarray(self.u0(self.x),dtype=float))
        u=np.broadcast_to(u,(self.n,)).copy()
        q=np.c_[self.c.rho_left/theta,u,theta]
        if abs(q[0,1]-self.c.initial_velocity)>2e-8:
            raise ValueError('Initial velocity violates the known left corner value.')
        right=self.right_velocity(0.)
        if abs(q[-1,1]-right)>2e-8:
            raise ValueError('Initial/right velocity controls disagree at their corner.')
        self.impose(q,0.)
        return q

    def right_velocity(self,t):
        return float(self.c.generating_right_velocity(t) if self.u_right is None else self.u_right(t))

    def boundary_values(self,t):
        return np.r_[self.c.left_values(t),self.right_velocity(t),self.c.right_temperature(t)]

    def impose(self,q,t):
        q.ravel()[self.fixed]=self.boundary_values(t)
        return q

    def element_residual(self,local,old,older,dt,first):
        c=self.c
        q=np.einsum('gi,eik->egk',self.N,local)
        qx=np.einsum('ei,eik->ek',self.Nx,local)
        rate=((local-old) if first or self.time_scheme=='be' else
              1.5*local-2*old+.5*older)/(c.Sh*dt)
        qt=np.einsum('gi,eik->egk',self.N,rate)
        r,u,T=np.moveaxis(q,-1,0)
        rt,ut,Tt=np.moveaxis(qt,-1,0)
        rx,ux,Tx=(a[:,None] for a in qx.T)
        p=r*T
        pc=1/(c.gamma*c.Ma*c.Ma)
        heat=c.gamma*(c.gamma-1)*c.Ma*c.Ma/c.Re
        zero=np.empty_like(q); flux=np.empty_like(q)
        zero[:,:,0]=rt
        flux[:,:,0]=-r*u
        zero[:,:,1]=r*(ut+u*ux)
        flux[:,:,1]=ux/c.Re-pc*p
        zero[:,:,2]=r*(Tt+u*Tx)+(c.gamma-1)*p*ux-heat*ux*ux
        flux[:,:,2]=c.gamma*Tx/c.Pe
        if self.stabilization!='none':
            waves=np.sqrt(u*u+1e-16)+np.sqrt(T)/c.Ma
            invtau2=(2/(c.Sh*dt))**2+(2*waves/self.h[:,None])**2
            if self.stabilization=='supg':
                diffusion=max(1/c.Re,c.gamma/c.Pe)/r
                invtau2+=(4*diffusion/self.h[:,None]**2)**2
            tau=1/np.sqrt(invtau2)
            L0=u*rx+r*ux
            L1=u*ux+pc*(T*rx/r+Tx)
            L2=u*Tx+(c.gamma-1)*T*ux
            if self.stabilization=='supg':
                L0=L0+rt; L1=L1+ut; L2=L2+Tt-heat*ux*ux/r
            flux[:,:,0]+=tau*(u*L0+pc*T*L1)
            flux[:,:,1]+=tau*(r*L0+r*u*L1+r*(c.gamma-1)*T*L2)
            flux[:,:,2]+=tau*(r*pc*L1+r*u*L2)
        return (np.einsum('eg,gi,egk->eik',self.qw,self.N,zero)
                +np.einsum('eg,ei,egk->eik',self.qw,self.Nx,flux))

    def residual(self,q,old,older,t,dt,first):
        values=self.element_residual(q[self.connectivity],old[self.connectivity],older[self.connectivity],dt,first)
        R=np.zeros_like(q)
        R[:-1]+=values[:,0]; R[1:]+=values[:,1]
        # Natural outflow contribution to conservative continuity. The left
        # density test vanishes because rho is essential at the inflow.
        R[-1,0]+=q[-1,0]*q[-1,1]
        R.ravel()[self.fixed]=q.ravel()[self.fixed]-self.boundary_values(t)
        return R.ravel()

    def residual_and_jacobian(self,q,old,older,t,dt,first):
        loc=q[self.connectivity]; oldloc=old[self.connectivity]; olderloc=older[self.connectivity]
        values=self.element_residual(loc,oldloc,olderloc,dt,first)
        R=np.zeros_like(q); R[:-1]+=values[:,0]; R[1:]+=values[:,1]
        J=np.empty((self.ne,6,6))
        eps=1e-30
        for j in range(6):
            probe=loc.astype(complex)
            probe[:,j//3,j%3]+=1j*eps
            J[:,:,j]=self.element_residual(probe,oldloc,olderloc,dt,first).reshape(self.ne,6).imag/eps
        band=np.zeros((11,3*self.n))
        np.add.at(band,(self.band_rows,self.band_cols),J.ravel())
        last=3*(self.n-1)
        R[-1,0]+=q[-1,0]*q[-1,1]
        band[5,last]+=q[-1,1]
        band[4,last+1]+=q[-1,0]
        R.ravel()[self.fixed]=q.ravel()[self.fixed]-self.boundary_values(t)
        for rb,cb in self.fixed_band: band[rb,cb]=0
        band[5,self.fixed]=1
        scales=np.zeros(3*self.n)
        np.maximum.at(scales,self.matrix_rows,np.abs(band[self.valid_band]))
        scales=np.maximum(scales,1e-30)
        return R.ravel(),band,scales

    def advance(self,old,older,t,dt,first,*,tolerance=2e-9,max_iterations=14):
        q=self.impose(old.copy() if first else 2*old-older,t)
        initial_norm=None
        for iteration in range(max_iterations):
            R,band,scale=self.residual_and_jacobian(q,old,older,t,dt,first)
            norm=float(np.max(np.abs(R/scale)))
            initial_norm=norm if initial_norm is None else initial_norm
            if norm<tolerance:
                return q,iteration,norm
            # Scale each physical matrix row before its banded direct solve.
            scaled=band.copy()
            scaled[self.valid_band]/=scale[self.matrix_rows]
            delta=solve_banded((5,5),scaled,-R/scale,overwrite_ab=True,check_finite=False).reshape(self.n,3)
            if not np.isfinite(delta).all():
                raise FloatingPointError('Nonfinite Newton correction.')
            damping=1.
            for _ in range(15):
                trial=self.impose(q+damping*delta,t)
                if np.min(trial[:,[0,2]])<=.05 or not np.isfinite(trial).all():
                    damping*=.5; continue
                new=self.residual(trial,old,older,t,dt,first)
                newnorm=float(np.max(np.abs(new/scale)))
                if newnorm<=(1-1e-4*damping)*norm or newnorm<tolerance:
                    q=trial; break
                damping*=.5
            else:
                raise RuntimeError(f'Newton line search failed t={t:g}; scaled residual={norm:.4g}.')
        raise RuntimeError(f'Newton failed t={t:g}; initial={initial_norm:.4g}, residual={norm:.4g}.')

    def solve(self,steps=200,snapshot_times=None,*,progress=50,tolerance=2e-9,max_iterations=14):
        if isinstance(steps,bool) or int(steps)!=steps or steps<1:
            raise ValueError('steps must be a positive integer.')
        steps=int(steps); dt=1/steps
        ts=np.asarray([0.,.1,.25,.5,.75,1.] if snapshot_times is None else snapshot_times,dtype=float)
        ids=np.rint(ts/dt).astype(int)
        if ts.ndim!=1 or len(ts)<1 or np.any(np.diff(ts)<=0) or ts[0]<0 or ts[-1]>1:
            raise ValueError('Snapshot times must increase in [0,1].')
        if np.max(np.abs(ids*dt-ts))>2e-12:
            raise ValueError('Snapshot times must lie on the time grid.')
        selected=set(ids.tolist()); old=self.initial(); older=old.copy()
        times=[0.] if 0 in selected else []; states=[old.copy()] if 0 in selected else []
        logs=[]; started=time.perf_counter()
        for k in range(1,steps+1):
            q,its,res=self.advance(old,older,k*dt,dt,k==1,tolerance=tolerance,max_iterations=max_iterations)
            rate=((q-old) if k==1 or self.time_scheme=='be' else 1.5*q-2*old+.5*older)/(self.c.Sh*dt)
            mass_defect=float(np.trapezoid(rate[:,0],self.x)+q[-1,0]*q[-1,1]-q[0,0]*q[0,1])
            logs.append(dict(step=k,time=k*dt,newton_iterations=its,scaled_nonlinear_residual=res,
                             mass_balance_defect=mass_defect))
            older,old=old,q
            if k in selected: times.append(k*dt); states.append(q.copy())
            if progress and (k%progress==0 or k==steps):
                print(f'P1 cells={self.ne} step={k}/{steps} Newton={its} residual={res:.3g} elapsed={time.perf_counter()-started:.2f}s',flush=True)
        self.last_solve=dict(method='Coupled P1 FEM; complex-step Newton Jacobian; banded direct linear solve',
            stabilization=self.stabilization,time_scheme=self.time_scheme,physics=asdict(self.c),
            elements=self.ne,steps=steps,dt=dt,minimum_h=float(self.h.min()),maximum_h=float(self.h.max()),
            elapsed_seconds=time.perf_counter()-started,completed=True,
            max_Newton_iterations=max(r['newton_iterations'] for r in logs),
            max_scaled_nonlinear_residual=max(r['scaled_nonlinear_residual'] for r in logs),
            max_absolute_mass_balance_defect=max(abs(r['mass_balance_defect']) for r in logs),
            controls='Prescribed caller velocity functions' if self.u0 is not None or self.u_right is not None else 'Known generating controls for newly regenerated synthetic target',
            old_target_cache_reproduced=False,refinement_compared=False)
        return np.asarray(times),np.asarray(states),logs

    def save(self,path,t,q,logs):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,x=self.x,t=t,q=q)
        path.with_suffix('.json').write_text(json.dumps(self.last_solve,indent=2)+'\n')
        path.with_name(path.stem+'_nonlinear_history.json').write_text(json.dumps(logs,indent=2)+'\n')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path(__file__).with_name('fem_target_pilot.npz'))
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--factor',type=int,default=1)
    p.add_argument('--stabilization',choices=['supg','spatial_gls','none'],default='supg')
    p.add_argument('--time-scheme',choices=['be','bdf2'],default='bdf2')
    a=p.parse_args()
    x=graded_mesh(core_cells=48*a.factor,tail_cells=96*a.factor,bulk_cells=384*a.factor)
    solver=FastP1Solver(x,stabilization=a.stabilization,time_scheme=a.time_scheme)
    t,q,logs=solver.solve(a.steps,snapshot_times=np.linspace(0,1,41),progress=50)
    solver.save(a.output,t,q,logs)
    print(json.dumps(solver.last_solve,indent=2))
