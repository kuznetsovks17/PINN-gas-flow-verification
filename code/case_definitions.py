"""Common prescribed physical data for the authorized four-case extension.

The archived differential/variational operators are unchanged. New gas/domain
configurations require an explicit material definition and are not registered
until the author has selected them.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np
from fast_fem import Physics, FastP1Solver, graded_mesh


@dataclass
class CasePhysics(Physics):
    initial_temperature_bump: float = 0.
    initial_pressure_bump: float = 0.
    pressure_initial: float = .8
    temperature_left_initial: float = 1.
    left_temperature_ramp: float = -.025
    right_temperature_ramp: float = -.025
    left_velocity_ramp: float = -.025

    def validate(self):
        super().validate()
        if abs(self.pressure_initial - self.rho_left * self.temperature_left_initial) > 1e-14:
            raise ValueError('Known initial and left boundary pressure must agree at the corner.')
        x = np.linspace(0., 1., 501)
        if min(np.min(self.initial_temperature(x)), np.min(self.initial_pressure(x))) <= 0:
            raise ValueError('Prescribed initial state must be positive.')
        if min(self.temperature_left_initial + self.left_temperature_ramp,
               self.temperature_left_initial - self.drop + self.right_temperature_ramp) <= 0:
            raise ValueError('Prescribed boundary temperature must be positive.')
        return self

    @staticmethod
    def bump(x):
        x = np.asarray(x)
        return 64*x**3*(1-x)**3

    def initial_temperature(self, x):
        x = np.asarray(x)
        g = 10*x**3-15*x**4+6*x**5
        return self.temperature_left_initial-self.drop*g+self.initial_temperature_bump*self.bump(x)

    def initial_pressure(self, x):
        x = np.asarray(x)
        return self.pressure_initial*(1+self.initial_pressure_bump*self.bump(x))

    def initial_density(self, x):
        return self.initial_pressure(x)/self.initial_temperature(x)

    def left_values(self, t):
        r = self.ramp(t)
        return np.array([self.rho_left, self.initial_velocity+self.left_velocity_ramp*r,
                         self.temperature_left_initial+self.left_temperature_ramp*r], dtype=float)

    def right_temperature(self, t):
        return float(self.temperature_left_initial-self.drop+self.right_temperature_ramp*self.ramp(t))

    def generating_right_velocity(self, t):
        return self.initial_velocity+self.left_velocity_ramp*self.ramp(t)


class CaseP1Solver(FastP1Solver):
    """Archived FEM, with the general prescribed thermodynamic initial state."""
    def initial(self):
        theta = self.c.initial_temperature(self.x)
        u = (np.full(self.n, self.c.initial_velocity) if self.u0 is None
             else np.asarray(self.u0(self.x), dtype=float))
        u = np.broadcast_to(u, (self.n,)).copy()
        q = np.c_[self.c.initial_density(self.x), u, theta]
        if abs(q[0,1]-self.c.initial_velocity)>2e-8:
            raise ValueError('Initial velocity violates the known left corner value.')
        if abs(q[-1,1]-self.right_velocity(0.))>2e-8:
            raise ValueError('Initial/right velocity controls disagree at their corner.')
        return self.impose(q, 0.)


CASE_OVERRIDES = {
    'baseline': {},
    'thermal_ic': {'initial_temperature_bump': .01},
    'pressure_ic': {'initial_pressure_bump': .02},
    'fast_startup': {'startup_eps': .01},
    'independent_thermal_bc': {'right_temperature_ramp': .0125},
}
AUTHORIZED_CASES = tuple(k for k in CASE_OVERRIDES if k != 'baseline')
SEEDS = tuple(150001+1000*i for i in range(5))
MATERIAL = dict(name='original air model', R=287.1, cp=1007.668, cv=720.568,
                viscosity=2.04336e-5, conductivity=.0295064)


def make_physics(case):
    if case not in CASE_OVERRIDES:
        raise ValueError('Unregistered physical case; gas/domain selections require author agreement.')
    return CasePhysics(**CASE_OVERRIDES[case]).validate()


def generating_initial_velocity(x, c):
    x = np.asarray(x)
    return c.initial_velocity+.02*np.sin(np.pi*x)**2*np.sin(6*np.pi*x)


def mesh(c, factor=1):
    return graded_mesh(c, core_cells=48*factor, tail_cells=96*factor, bulk_cells=384*factor)


def make_neural_config(archive, c, seed=150001):
    archive = Path(archive)
    if (archive/'archived-study').is_dir():
        archive = archive/'archived-study'
    reference = archive/'experiments/convergence_revision/results/A_original/seed_150001/model.json'
    cfg = json.loads(reference.read_text())['config']
    cfg.update(asdict(c))
    cfg.update(chi=c.gamma, temperature_drop=c.drop, velocity_left_initial=c.initial_velocity,
               seed=int(seed), target_split_seed=int(seed)+303, n_fourier=0)
    for side, theta in [('left', c.temperature_left_initial),
                        ('right', c.temperature_left_initial-c.drop)]:
        rho, u = c.pressure_initial/theta, c.initial_velocity
        A = np.array([[u-theta/(c.gamma*c.Ma**2*u), 1/(c.gamma*c.Ma**2)],
                      [(c.gamma-1)*theta, u]])
        D = np.array([1/(rho*c.Re), c.gamma/(rho*c.Pe)])
        eig, vectors = np.linalg.eig(A/D[:,None])
        k = int(np.argmin(eig.real) if side=='left' else np.argmax(eig.real))
        v = np.array([-rho/u, 1., vectors[1,k].real/vectors[0,k].real])
        basis = np.column_stack((v, cfg['perpendicular_scale']*np.array([1.,0.,0.]),
                                  cfg['perpendicular_scale']*np.array([0.,0.,1.])))
        cfg['ell_'+side] = float(1/abs(eig[k].real))
        cfg['mode_'+side] = v.tolist()
        cfg['C_'+side] = basis.tolist()
    cfg['diffusivity'] = max(1/(c.rho_left*c.Re), c.gamma/(c.rho_left*c.Pe))
    cfg['Pr'] = c.Pe/c.Re
    cfg['material'] = MATERIAL.copy()
    return cfg


def composite_gauss(knots, order):
    knots = np.unique(np.asarray(knots, dtype=float))
    z, w = np.polynomial.legendre.leggauss(int(order))
    half = np.diff(knots)/2
    return ((knots[:-1,None]+knots[1:,None])/2+half[:,None]*z).ravel(), (half[:,None]*w).ravel()


def spatial_knots(cfg):
    def wall(ell):
        return np.r_[ell*np.array([0,.5,1,2,4,8,16,32]), np.geomspace(32*ell,.02,10)[1:]]
    return np.unique(np.r_[wall(cfg['ell_left']), np.linspace(.02,.98,17),
                           1-wall(cfg['ell_right'])[::-1]])


def physics_grid(cfg):
    knots = spatial_knots(cfg)
    x, wx = composite_gauss(knots, 3)
    # Retain all original panels; include the same half/one/two startup scales
    # when epsilon changes. Baseline is bitwise identical to the archived grid.
    tk = np.unique(np.r_[[0,.025,.05,.1,.25,.5,.75,1],
                        cfg['startup_eps']*np.array([.5,1.,2.])])
    if tk[0] != 0 or tk[-1] != 1:
        raise ValueError('Startup time panels must lie in the unit interval.')
    t, wt = composite_gauss(tk, 2)
    regions = np.where(x<.02,0,np.where(x>.98,2,1))
    pde_w = np.zeros_like(x)
    for k in range(3):
        mask = regions==k
        pde_w[mask] = 1/(3*mask.sum())
    allx = np.r_[x,0.,1.]
    X = np.c_[np.repeat(allx,len(t)), np.tile(t,len(allx))]
    return dict(x=x, wx=wx, t=t, wt=wt, X=X, pde_w=pde_w, knots=knots,
                time_knots=tk, space_order=3, time_order=2, bulk_panels=16)


def temperature_grid(cfg, *, evaluation=False):
    knots = spatial_knots(cfg)
    x_order, t_order = (4,3) if evaluation else (3,2)
    x, wx = composite_gauss(knots, x_order)
    # All original 40 time panels are retained; faster startup boundaries are
    # inserted. This keeps physical integration weights and improves resolution.
    tk = np.linspace(0.,1.,41)
    if cfg['startup_eps'] != .05:
        tk = np.unique(np.r_[tk, cfg['startup_eps']*np.array([.5,1.,2.])])
    t, wt = composite_gauss(tk, t_order)
    X = np.c_[np.repeat(x,len(t)), np.tile(t,len(x))]
    w = (wx[:,None]*wt).ravel()
    if not np.isclose(w.sum(),1.,rtol=0,atol=2e-14):
        raise ValueError('Quadrature does not cover the unit space-time domain.')
    return dict(X=X, weights=w/w.sum(), x=x, t=t, wx=wx, wt=wt, knots=knots,
                time_knots=tk, x_order=x_order, t_order=t_order)
