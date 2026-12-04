"""Monthly trajectories for the de-drifted Eq. (13)."""

import numpy as np
from numba import njit

OBSERVABLES = ("mispricing", "returns", "price", "value")
STATE_NAMES = ("price", "value", "momentum", "previous_return")


def innovations(seed, steps):
    """Use separate streams so changing the horizon preserves both noise prefixes."""
    price_seed, value_seed = np.random.SeedSequence(seed).spawn(2)
    return np.stack([
        np.random.Generator(np.random.PCG64(stream)).standard_normal(steps)
        for stream in (price_seed, value_seed)
    ])


@njit
def paths(theta, noise, initial, linear_chartist=False):
    """State order is P, V, M, r. Row zero stores P0, V0, M0, r0."""
    kappa, beta, gamma, alpha, sigma_n, sigma_v = theta
    state = np.empty((noise.shape[1] + 1, 4), dtype=np.float64)
    state[0] = initial
    for t in range(noise.shape[1]):
        price, value, momentum, previous_return = state[t]
        signal = gamma * momentum
        trend = signal if linear_chartist else np.tanh(signal)
        price_change = kappa * (value - price) + beta * trend + sigma_n * noise[0, t]
        state[t + 1, 0] = price + price_change
        state[t + 1, 1] = value + sigma_v * noise[1, t]
        state[t + 1, 2] = (1 - alpha) * momentum + alpha * previous_return
        state[t + 1, 3] = price_change
    return state


@njit
def tangent_paths(theta, noise, state):
    """Differentiate the reference recurrence in signed log coordinates."""
    kappa, beta, gamma, alpha, sigma_n, sigma_v = theta
    jacobian = np.zeros((state.shape[0], 4, theta.size), dtype=np.float64)
    for t in range(noise.shape[1]):
        price, value, momentum, previous_return = state[t]
        price_grad, value_grad, momentum_grad, lagged_grad = jacobian[t]
        signal = gamma * momentum
        trend = np.tanh(signal)
        slope = beta * (1 - trend * trend)
        return_grad = kappa * (value_grad - price_grad) + slope * gamma * momentum_grad
        return_grad[0] += kappa * (value - price)
        return_grad[1] += beta * trend
        return_grad[2] += slope * signal
        return_grad[4] += sigma_n * noise[0, t]
        jacobian[t + 1, 0] = price_grad + return_grad
        jacobian[t + 1, 1] = value_grad
        jacobian[t + 1, 1, 5] += sigma_v * noise[1, t]
        jacobian[t + 1, 2] = (1 - alpha) * momentum_grad + alpha * lagged_grad
        jacobian[t + 1, 2, 3] += alpha * (previous_return - momentum)
        jacobian[t + 1, 3] = return_grad
    return jacobian


def observables(state, burn_in):
    """Map states or their derivatives to observables on common retained dates."""
    price, value, _, returns = np.moveaxis(state[burn_in + 1:], 1, 0)
    return np.stack((price - value, returns, price, value))
