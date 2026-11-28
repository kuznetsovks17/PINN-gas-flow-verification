"""The directly prescribed case B temperature on the dimensionless unit square."""
import numpy as np

REFERENCE_K = 343.0
DROP = 0.025
WARMING = 0.005
EPSILON = 0.05

def temperature(points, warming=WARMING):
    points = np.asarray(points, dtype=np.float64)
    x, tau = points[..., 0], points[..., 1]
    g = x**3 * (10.0 + x * (-15.0 + 6.0 * x))
    ramp = (tau + EPSILON * np.expm1(-tau / EPSILON)) / (1.0 + EPSILON * np.expm1(-1.0 / EPSILON))
    return 1.0 - DROP * (g + ramp) + warming * np.sin(np.pi * x)**2 * np.sin(np.pi * tau)**2

def rms_metrics(prediction, grid, warming=WARMING):
    error = np.asarray(prediction) - temperature(grid['X'], warming)
    squared = float(np.dot(grid['weights'], error**2))
    return {'J_dimensionless': squared, 'RMS_K': REFERENCE_K*np.sqrt(squared),
            'max_abs_K_on_evaluation_nodes': float(REFERENCE_K*np.max(np.abs(error)))}
