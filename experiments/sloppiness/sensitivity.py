"""Common-noise trajectory differences and objective profiles."""

import numpy as np

from .simulator import observables, paths, tangent_paths

COMPENSATION = np.array([0, 1, -1, 0, 0, 0], dtype=np.float64) / np.sqrt(2)
PROFILE_NAMES = ("Stiffest", "Intermediate (rank 3)", "Sloppiest", "β–γ compensation")


def reference_variances(reference):
    centered = reference - reference[:, :1]
    return centered.var(axis=1)


def objective(observed, reference, variance, loss_factor=0.5):
    squared_error = np.mean(np.square(observed - reference), axis=-1)
    if np.any((variance == 0) & (squared_error > 0)):
        raise ValueError("A varying trajectory cannot be normalized by zero reference variance")
    return loss_factor * np.divide(squared_error, variance, out=np.zeros_like(squared_error),
                                   where=variance > 0)


def finite_difference(theta, noise, initial, burn_in, reference, step, method,
                      linear_chartist=False):
    jacobian = np.empty((*reference.shape, theta.size), dtype=np.float64)
    if method == "forward":
        upper_factor, lower_factor, denominator = 1 + step, 1, np.log1p(step)
    elif method == "centered":
        upper_factor, lower_factor, denominator = np.exp(step), np.exp(-step), 2 * step
    elif method == "tangent":
        state = paths(theta, noise, initial)
        return observables(tangent_paths(theta, noise, state), burn_in)
    else:
        raise ValueError(f"Unknown differentiation method {method}")
    for column in range(theta.size):
        upper = theta.copy()
        upper[column] *= upper_factor
        upper_values = observables(paths(upper, noise, initial, linear_chartist), burn_in)
        if method == "centered":
            lower = theta.copy()
            lower[column] *= lower_factor
            lower_values = observables(paths(lower, noise, initial, linear_chartist), burn_in)
        else:
            lower_values = reference
        jacobian[:, :, column] = (upper_values - lower_values) / denominator
    return jacobian


def normalized_jacobians(jacobian, variance, loss_factor):
    if not np.all(np.isfinite(jacobian)) or not np.all(np.isfinite(variance)):
        raise ValueError("Non-finite trajectories or sensitivities")
    zero = variance == 0
    if np.any(jacobian[zero] != 0):
        raise ValueError("A nonzero derivative cannot be normalized by zero reference variance")
    scale = np.sqrt(jacobian.shape[1] * variance / (2 * loss_factor))
    return np.divide(jacobian, scale[:, None, None], out=np.zeros_like(jacobian),
                     where=scale[:, None, None] > 0)


def directional_profiles(theta, noises, initial, burn_in, offsets, eigenvectors, hessian):
    directions = np.column_stack((eigenvectors[:, [0, 2, -1]], COMPENSATION))
    curvature = np.einsum("pi,pq,qi->i", directions, hessian, directions)
    values = np.empty((len(noises), len(PROFILE_NAMES), len(offsets)), dtype=np.float64)
    for seed, noise in enumerate(noises):
        reference = observables(paths(theta, noise, initial), burn_in)[0]
        variance = reference_variances(reference[None, :])[0]
        for mode, direction in enumerate(directions.T):
            for index, offset in enumerate(offsets):
                perturbed = theta * np.exp(offset * direction)
                observed = observables(paths(perturbed, noise, initial), burn_in)[0]
                values[seed, mode, index] = objective(observed, reference, variance)
    return {
        "offsets": np.array(offsets),
        "directions": directions,
        "curvature": curvature,
        "seed_loss": values,
        "mean_loss": values.mean(axis=0),
        "quadratic": 0.5 * curvature[:, None] * np.square(offsets),
    }
