import numpy as np
from numba import njit

@njit
def chiarella(NIT, N, kappa, beta, gamma, alpha, sigmaN, sigmaV, P0, V0):
    P = np.zeros((NIT, N))
    V = np.zeros((NIT, N))
    M = np.zeros((NIT, N))
    epsilons = np.random.normal(0, sigmaN, (NIT, N))
    etas = np.random.normal(0, sigmaV, (NIT, N))
    P[0, :] = P0
    V[0, :] = V0
    M[0, :] = 0
    M[1, :] = 0
    P[1, :] = P[0, :] + kappa * (V[0, :]-P[0, :]) + beta * np.tanh(gamma * M[0, :]) + epsilons[1, :]
    V[1, :] = V[0, :] + etas[1, :]
    for t in range(1, NIT-1):
        P[t+1, :] = P[t, :] + kappa * (V[t, :]-P[t, :]) + beta * np.tanh(gamma * M[t, :]) + epsilons[t+1, :]
        M[t+1, :] = (1 - alpha) * M[t, :] + alpha * (P[t, :] - P[t-1, :])
        V[t+1, :] = V[t, :] + etas[t+1, :]
    
    return (P, M, V)