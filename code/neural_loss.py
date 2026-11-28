"""Unchanged eight-term pressure-PINN objective on supplied case-aware grids.

The caller supplies physical scales, known data, the strong/moment grid and
temperature quadrature. Architecture, parameter scaling, loss coefficients,
positivity penalty, and the 0.025 strong/moment normalizer are retained from
the original study. Gradients are with respect to unscaled weights; multiply
by the archived transport diagonal when optimizing z.
"""
import json
from pathlib import Path

import numpy as np

import pinn_ad as ad


COMPONENTS = ("strong_momentum", "strong_continuity", "strong_temperature",
              "moments_mass", "moments_momentum", "moments_energy",
              "temperature_tracking", "positivity")


def load_grid(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


class ExtensionObjective:
    def __init__(self, archive_root, target_on_training_nodes, *, cfg,
                 physics_grid, temperature_grid):
        root = Path(archive_root)
        if (root / "archived-study").is_dir():
            root = root / "archived-study"
        self.archive_root = root
        group = root / "experiments" / "convergence_revision" / "results" / "A_original"
        run = group / "seed_150001"
        self.cfg = dict(cfg) if isinstance(cfg, dict) else vars(cfg).copy()
        self.config = self.cfg
        with np.load(run / "weights.npz", allow_pickle=False) as weights:
            self.shapes = tuple(weights[f"v{i:03d}"].shape for i in range(len(weights.files)))
        self.offsets = np.cumsum([0] + [int(np.prod(s)) for s in self.shapes])
        scaling = json.loads((root / "solver" / "runs" / "pressure_refined" /
                              "parameter_scaling.json").read_text())
        if tuple(tuple(v["shape"]) for v in scaling) != self.shapes:
            raise ValueError("Archived parameter scaling does not match layer shapes.")
        self.diagonal = np.concatenate([np.full(v["shape"], float(v["optimizer_scale"])).ravel()
                                        for v in scaling])
        train = temperature_grid
        self.train_X = np.asarray(train["X"], dtype=np.float64)
        self.train_weights = np.asarray(train["weights"], dtype=np.float64)
        if (self.train_X.shape != (len(self.train_weights), 2)
                or not np.isfinite(self.train_X).all()
                or not np.isfinite(self.train_weights).all()
                or np.any(self.train_weights <= 0)
                or not np.isclose(self.train_weights.sum(), 1., rtol=0, atol=2e-12)):
            raise ValueError('Expected a finite positive unit-measure temperature quadrature.')
        target = target_on_training_nodes(self.train_X) if callable(target_on_training_nodes) else target_on_training_nodes
        self.target = np.asarray(target, dtype=np.float64)
        if self.target.shape != self.train_weights.shape or not np.isfinite(self.target).all():
            raise ValueError("Expected a finite dimensionless temperature at each training node.")

        grid = physics_grid
        self.jet_X = np.asarray(grid["X"], dtype=np.float64)
        self.nq, self.nt = len(grid["x"]), len(grid["t"])
        expected = ((self.nq + 2) * self.nt, 2)
        if self.jet_X.shape != expected or self.offsets[-1] != 3661:
            raise ValueError("Unexpected coordinate layout or parameter count.")
        self.wt = np.asarray(grid["wt"], dtype=np.float64)
        pde_w = np.asarray(grid["pde_w"], dtype=np.float64)
        x, wx = (np.asarray(grid[name], dtype=np.float64) for name in ("x", "wx"))
        t = np.asarray(grid['t'], dtype=np.float64)
        expected_X = np.column_stack((np.repeat(np.r_[x, 0., 1.], self.nt),
                                      np.tile(t, self.nq+2)))
        if not np.array_equal(self.jet_X, expected_X):
            raise ValueError('Physics grid must use x-major ordering with left/right boundary rows last.')
        for name, weights, count in [('wt', self.wt, self.nt), ('wx', wx, self.nq), ('pde_w', pde_w, self.nq)]:
            if (weights.shape != (count,) or not np.isfinite(weights).all()
                    or np.any(weights <= 0) or not np.isclose(weights.sum(), 1., rtol=0, atol=2e-12)):
                raise ValueError(f'Invalid positive unit-measure {name} weights.')
        if (not np.isfinite(self.jet_X).all() or np.any(self.jet_X < 0)
                or np.any(self.jet_X > 1)):
            raise ValueError('Physics coordinates must lie in the unit space-time domain.')
        self.sw = pde_w[:, None] * self.wt[None, :]
        c = self.cfg
        left, right = c["ell_left"], c["ell_right"]
        self.factor = 1 / (1 + (1 / left - 1) * np.exp(-x / (8 * left))
                                + (1 / right - 1) * np.exp(-(1 - x) / (8 * right)))[:, None] / .025
        k = np.arange(9)[:, None]
        self.psi = np.cos(np.pi * k * x[None, :]) * wx
        self.psix = -np.pi * k * np.sin(np.pi * k * x[None, :]) * wx
        self.right_flux = (-1.) ** k

    def arrays(self, flat_weights):
        flat = np.asarray(flat_weights, dtype=np.float64)
        if flat.shape != (self.offsets[-1],):
            raise ValueError(f"Expected {self.offsets[-1]} unscaled weights.")
        return [flat[a:b].reshape(shape) for a, b, shape in zip(self.offsets[:-1], self.offsets[1:], self.shapes)]

    def _model(self, parameters):
        from model_extension import PressureModel
        return PressureModel(self.cfg, parameters)

    def predict(self, flat_weights, X):
        return self._model(self.arrays(flat_weights)).values(np.asarray(X, dtype=np.float64))

    def jets(self, flat_weights, X):
        return self._model(self.arrays(flat_weights)).jets(np.asarray(X, dtype=np.float64))

    def components(self, parameters):
        model = self._model(parameters)
        nq, nt = self.nq, self.nt
        Y, Yx, Yxx, Yt = [v.reshape(nq + 2, nt, 3) for v in model.jets(self.jet_X)]
        rho, u, th = (Y[:, :, j] for j in range(3))
        rx, ux, tx = (Yx[:, :, j] for j in range(3))
        rt, ut, tt = (Yt[:, :, j] for j in range(3))
        safe = ad.maximum(rho, .1)
        c = self.cfg
        Re, Pe, Sh, Ma, gamma = (c[name] for name in ("Re", "Pe", "Sh", "Ma", "chi"))
        B = gamma * (gamma - 1) * Ma**2
        M = ut / Sh + u * ux - Yxx[:, :, 1] / (safe * Re) + (tx + th * rx / safe) / (gamma * Ma**2)
        C = rt / Sh + u * rx + rho * ux
        T = (tt / Sh + u * tx - gamma * Yxx[:, :, 2] / (safe * Pe)
             - B * ux**2 / (safe * Re) + (gamma - 1) * th * ux)
        terms = [ad.sum_(self.sw * (self.factor * r[:nq])**2) for r in (M, C, T)]

        pressure = rho * th
        rates = (rt / Sh, (rt * u + rho * ut) / Sh,
                 (rt * th + rho * tt + .5 * B * rt * u * u + B * rho * u * ut) / Sh)
        fluxes = (rho * u, rho * u * u + pressure / (gamma * Ma**2) - ux / Re,
                  u * (gamma * pressure + .5 * B * rho * u * u) - gamma * tx / Pe - B * u * ux / Re)
        for rate, flux in zip(rates, fluxes):
            residual = (self.psi @ rate[:nq] - self.psix @ flux[:nq]
                        + self.right_flux * flux[-1:] - flux[-2:-1])
            terms.append(ad.mean(ad.sum_(self.wt * (residual / .025)**2, axis=1)))

        observed = (model.temperature(self.train_X) if hasattr(model, "temperature")
                    else model.values(self.train_X)[:, 2])
        observed = observed.reshape(len(self.train_X))
        data = ad.sum_(self.train_weights * ((observed - self.target) / c["target_scale"])**2)
        positivity = 1e5 * ad.mean(ad.maximum(0., .2 - rho)**2 + ad.maximum(0., .2 - th)**2)
        return terms + [data, positivity]

    def value(self, flat_weights):
        terms = self.components(self.arrays(flat_weights))
        return float(sum(terms)), dict(zip(COMPONENTS, map(float, terms)))

    def value_gradient(self, flat_weights):
        leaves = [ad.Var(arr) for arr in self.arrays(flat_weights)]
        terms = self.components(leaves)
        loss = sum(terms)
        loss.backward()
        grad = np.concatenate([leaf.grad.ravel() for leaf in leaves])
        return float(loss.value), grad, dict(zip(COMPONENTS, (float(ad.value(x)) for x in terms)))
