"""Pressure-primary PINN with case-specific exact known-data liftings.

Shaped kernel/bias parameters follow v000...v033 in the original weights.npz.
The reverse-mode module differentiates with respect to these parameters. Cached
features and trial multipliers depend only on fixed coordinates and constants.
The architecture, free initial/right velocity traces, and trial correction
structure are unchanged. Only the prescribed thermodynamic and inlet data
are parameterized. Original configurations remain supported exactly.
"""
from collections import OrderedDict
from types import SimpleNamespace
import numpy as np
import pinn_ad as ad


class Jet:
    """Value and (x, xx, tau) derivatives, with a common leading point axis."""
    __slots__ = ('v', 'x', 'xx', 't')

    def __init__(self, v, x, xx, t):
        self.v, self.x, self.xx, self.t = v, x, xx, t

    @property
    def arrays(self):
        return (self.v, self.x, self.xx, self.t)

    def __getitem__(self, index):
        return Jet(*(a[index] for a in self.arrays))

    def __add__(self, other):
        if isinstance(other, Jet):
            return Jet(*(a + b for a, b in zip(self.arrays, other.arrays)))
        return Jet(self.v + other, self.x, self.xx, self.t)

    __radd__ = __add__

    def __neg__(self):
        return Jet(*(-a for a in self.arrays))

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if isinstance(other, Jet):
            return Jet(self.v * other.v, self.x * other.v + self.v * other.x,
                       self.xx * other.v + 2 * self.x * other.x + self.v * other.xx,
                       self.t * other.v + self.v * other.t)
        return Jet(*(a * other for a in self.arrays))

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self * (reciprocal(other) if isinstance(other, Jet) else 1 / other)

    def __rtruediv__(self, other):
        return reciprocal(self) * other


def compose(z, value, d, dd):
    return Jet(value, d * z.x, d * z.xx + dd * z.x * z.x, d * z.t)


def reciprocal(z):
    v = 1 / z.v
    return compose(z, v, -v*v, 2*v*v*v)


def exp(z):
    if not isinstance(z, Jet):
        return np.exp(z)
    v = np.exp(z.v)
    return compose(z, v, v, v)


def sqrt(z):
    if not isinstance(z, Jet):
        return np.sqrt(z)
    v = np.sqrt(z.v)
    return compose(z, v, .5/v, -.25/(z.v*v))


def join(seq, axis=1):
    if isinstance(seq[0], Jet):
        return Jet(*(ad.concatenate(parts, axis=axis) for parts in zip(*(a.arrays for a in seq))))
    return ad.concatenate(seq, axis=axis)


def affine(z, kernel, bias=None):
    if isinstance(z, Jet):
        n = z.v.shape[0]
        combined = ad.concatenate(z.arrays, axis=0) @ kernel
        a, b, c, d = (combined[k*n:(k+1)*n] for k in range(4))
        return Jet(a if bias is None else a+bias, b, c, d)
    v = z @ kernel
    return v if bias is None else v+bias


def activate(z):
    if not isinstance(z, Jet):
        return ad.tanh(z)
    v = ad.tanh(z.v)
    d = 1 - v*v
    return compose(z, v, d, -2*v*d)


def constant(template, value):
    v = template.v if isinstance(template, Jet) else template
    a = np.full_like(v, value)
    if isinstance(template, Jet):
        zeros = np.zeros_like(v)
        return Jet(a, zeros, zeros, zeros)
    return a


def ramp(t, eps):
    den = 1 + eps*np.expm1(-1/eps)
    tv = t.v if isinstance(t, Jet) else t
    val = (tv + eps*np.expm1(-tv/eps))/den
    if isinstance(t, Jet):
        return compose(t, val, -np.expm1(-tv/eps)/den, np.exp(-tv/eps)/(eps*den))
    return val


def envelope(d, width):
    # Both permitted widths are small enough for exp(-1/width) to underflow
    # throughout Q; retain the full archived expression for other widths.
    tail = exp(-1 / width) if isinstance(width, Jet) else np.exp(-1 / width)
    return (exp(-d/width) - tail) / (1 - tail)


def wall_features(d, t, ell, diff):
    features = [2*t-1]
    for width in (ell, diff):
        xi = d/width
        e = exp(-xi)
        features += [2*xi/(1+xi)-1, e, xi*e, exp(-xi*xi)]
    return join(features)


def inputs(x, t, jet, fixed_x=False):
    if jet:
        z = np.zeros_like(x); o = np.ones_like(x)
        return Jet(x, z if fixed_x else o, z, z), Jet(t, z, z, o)
    return x, t


_KNOWN_DATA_DEFAULTS = {
    'temperature_drop': .025,
    'initial_temperature_bump': 0.,
    'initial_pressure_bump': 0.,
    'pressure_initial': .8,
    'rho_left': .8,
    'temperature_left_initial': 1.,
    'velocity_left_initial': .5,
    'left_temperature_ramp': -.025,
    'right_temperature_ramp': -.025,
    'left_velocity_ramp': -.025,
}


def known_data(c):
    """Return the serializable known-data parameters, with archived defaults."""
    return {name: float(getattr(c, name, default))
            for name, default in _KNOWN_DATA_DEFAULTS.items()}


def baseline_field(x, t, c):
    """Exact lifting of p(x,0), theta(x,0), rho_L, u_L and theta_L/theta_R."""
    k = known_data(c)
    r = ramp(t, c.startup_eps)
    x2 = x*x; x3 = x2*x; x4 = x3*x; x5 = x4*x
    g = 10*x3-15*x4+6*x5
    # Retain the operation order of the original trial field for the original
    # known data, including a changed startup time scale.
    if all(k[name] == default for name, default in _KNOWN_DATA_DEFAULTS.items()):
        theta0 = 1 - .025*g
        return join((.8-(1-x)*.8*.025*r,
                     c.velocity_guess+(1-x)*(.5-.025*r-c.velocity_guess),
                     theta0-.025*r))
    one_minus_x = 1-x
    psi = 64*x3*one_minus_x*one_minus_x*one_minus_x
    theta0 = k['temperature_left_initial'] - k['temperature_drop']*g + k['initial_temperature_bump']*psi
    p0 = k['pressure_initial']*(1+k['initial_pressure_bump']*psi)
    b_left = k['left_temperature_ramp']*r
    b_right = k['right_temperature_ramp']*r
    # The initial pressure and left density/temperature must satisfy the
    # corner condition; the constructor checks it before planning any field.
    pressure = p0 + one_minus_x*k['rho_left']*b_left
    velocity = c.velocity_guess + one_minus_x*(k['velocity_left_initial'] + k['left_velocity_ramp']*r - c.velocity_guess)
    temperature = theta0 + one_minus_x*b_left + x*b_right
    return join((pressure, velocity, temperature))


def make_plan(X, c, jet):
    xv, tv = X[:, :1], X[:, 1:2]
    time, index = np.unique(tv[:, 0], return_inverse=True)
    time = time[:, None]
    x, t = inputs(xv, tv, jet)
    x0, t0 = inputs(np.zeros_like(time), time, jet, fixed_x=True)
    x1 = x0 + 1
    gate = join((t, constant(t, 1.), t))
    baseline = baseline_field(x, t, c)
    therm = np.array([[0., 0., 1.]])
    bulk_inputs = join((join((2*x-1,2*t-1)), join((2*x0-1,2*t0-1)),
                        join((2*x1-1,2*t0-1))), axis=0)
    diff = sqrt(c.diffusivity*(t+c.time_eps)); diff0 = sqrt(c.diffusivity*(t0+c.time_eps))
    walls = []
    for side, d, ell in (('left',x,c.ell_left), ('right',1-x,c.ell_right)):
        features = join((wall_features(d,t,ell,diff), wall_features(x0,t0,ell,diff0)), axis=0)
        E, ET = envelope(d,ell), envelope(d,diff)
        def reshape_coef(coef):
            return (gate*c.wall_scale)*coef
        jumpcoef = E - (1-x) if side=='left' else E-x*therm
        walls.append((features, reshape_coef(jumpcoef), reshape_coef(E*(1-E)), reshape_coef(ET*(1-ET))))
    return (len(xv), len(time), index, baseline, bulk_inputs,
            gate*c.bulk_scale, -(gate*c.bulk_scale)*(1-x), -(gate*c.bulk_scale)*x*therm, walls)


_plans = OrderedDict()


def get_plan(X, cfg, jets):
    # The training grid and data grid stay fixed for an optimizer invocation.
    # Keep the point array alongside the key to prevent Python id reuse.
    key = (id(X), jets, cfg.ell_left, cfg.ell_right, cfg.startup_eps, cfg.time_eps,
           cfg.diffusivity, cfg.velocity_guess, cfg.bulk_scale, cfg.wall_scale,
           tuple(known_data(cfg).values()))
    if key not in _plans:
        _plans[key] = (X, make_plan(X,cfg,jets))
        if len(_plans) > 12:
            _plans.popitem(last=False)
    _plans.move_to_end(key)
    return _plans[key][1]


class PressureModel:
    def __init__(self, cfg, params):
        self.cfg = SimpleNamespace(**cfg) if isinstance(cfg, dict) else cfg
        if self.cfg.n_fourier != 0 or len(params)!=34:
            raise ValueError('Expected the fixed original 34-array pressure PINN.')
        k = known_data(self.cfg)
        if not np.isclose(k['pressure_initial'], k['rho_left']*k['temperature_left_initial'], rtol=0, atol=2e-15):
            raise ValueError('Initial pressure and known left density/temperature violate the corner condition.')
        if k['temperature_left_initial'] <= 0 or k['temperature_left_initial']-k['temperature_drop'] <= 0:
            raise ValueError('Reference endpoint temperatures must be positive.')
        self.params = params
        left=np.array(self.cfg.C_left, dtype=float, copy=True)
        right=np.array(self.cfg.C_right, dtype=float, copy=True)
        theta_left = k['temperature_left_initial']
        theta_right = theta_left-k['temperature_drop']
        rho_right = k['pressure_initial']/theta_right
        left[0] = theta_left*left[0]+k['rho_left']*left[2]
        right[0] = theta_right*right[0]+rho_right*right[2]
        self.maps = (left.T,right.T)

    def hidden(self, h, indices):
        for i in indices:
            h = activate(affine(h,self.params[i],self.params[i+1]))
        return h

    def head(self,h,i):
        return affine(h,self.params[i],self.params[i+1])

    def primary(self, X, jets):
        n, nt, ix, baseline, bulk, cm, cl, cr, walls = get_plan(X,self.cfg,jets)
        H = self.head(self.hidden(bulk, (0,2,4,6)),8)
        out = baseline + cm*H[:n] + cl*H[n:n+nt][ix] + cr*H[n+nt:][ix]
        for i,(features, cj, ci, ct) in enumerate(walls):
            start, j = (10,22) if i == 0 else (16,28)
            h = self.hidden(features,(start,start+2,start+4))
            jh = affine(self.head(h[n:],j), self.maps[i])[ix]
            out = out + cj*jh + ci*self.head(h[:n],j+2) + ct*self.head(h[:n],j+4)
        return out

    def values(self, X):
        f = self.primary(X,False)
        return join((f[:,:1]/f[:,2:3],f[:,1:2],f[:,2:3]))

    def temperature(self, X):
        return self.primary(X,False)[:,2]

    def jets(self, X):
        f = self.primary(X,True)
        return join((f[:,:1]/f[:,2:3],f[:,1:2],f[:,2:3])).arrays
