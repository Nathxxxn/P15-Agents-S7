import numpy as np
from scipy.optimize import minimize
from scipy.stats import kurtosis

def generate_synthetic_data(N, kappa, gamma, sigma_N, sigma_V, g, alphas, betas, seed=None):
    """
    Simulates the multi-scale extended Chiarella HABM.
    """
    if seed is not None:
        np.random.seed(seed)
        
    K = len(alphas)
    P = np.zeros(N)
    v_tilde = np.zeros(N)
    M = np.zeros((N, K))
    
    # Initialization
    P[0] = 100.0
    v_tilde[0] = 100.0
    
    # Pre-generate noise for efficiency
    eta = np.random.normal(0, sigma_V, N)
    eps = np.random.normal(0, sigma_N, N)
    
    for t in range(N - 1):
        # 1. Hidden State Transition
        v_tilde[t+1] = v_tilde[t] + g + eta[t+1]
        
        # 2. Multi-Scale Trend Signals Update
        delta_P = P[t] - P[t-1] if t > 0 else 0.0
        M[t+1] = (1 - alphas) * M[t] + alphas * delta_P
        
        # 3. Observation Equation (Price Update)
        trend_component = np.sum(betas * np.tanh(gamma * M[t]))
        P[t+1] = P[t] + kappa * (v_tilde[t+1] - P[t]) + trend_component + eps[t+1]
        
    return P, v_tilde, M

def ukf_log_likelihood(theta, P, M, alphas, betas, g):
    """
    Evaluates the predictive log-likelihood of the Unscented Kalman Filter.
    """
    kappa, gamma, sigma_N, sigma_V = theta
    N = len(P)
    
    # Unscented Transform Parameters[cite: 48, 49]
    a = 1.0
    k_ut = 2.0
    b = 0.0
    lambda_ = (a**2) * (1 + k_ut) - 1.0
    
    Wm0 = lambda_ / (lambda_ + 1.0)
    Wc0 = lambda_ / (lambda_ + 1.0) + (1.0 - a**2 + b)
    Wm1 = 1.0 / (2.0 * (lambda_ + 1.0))
    Wc1 = 1.0 / (2.0 * (lambda_ + 1.0))
    
    Wm = np.array([Wm0, Wm1, Wm1])
    Wc = np.array([Wc0, Wc1, Wc1])
    
    v_filter = P[0]
    V_filter = sigma_V**2
    log_likelihood = 0.0
    
    for t in range(N - 1):
        v_pred = v_filter + g
        V_pred = V_filter + sigma_V**2
        
        sigma_offset = np.sqrt((1 + lambda_) * V_pred)
        sigmas = np.array([v_pred, v_pred + sigma_offset, v_pred - sigma_offset])
        
        trend_component = np.sum(betas * np.tanh(gamma * M[t]))
        P_expected = P[t] + kappa * (sigmas - P[t]) + trend_component
        
        p_hat = np.sum(Wm * P_expected)
        S = np.sum(Wc * (P_expected - p_hat)**2) + sigma_N**2
        C = np.sum(Wc * (P_expected - p_hat) * (sigmas - v_pred))
        
        log_likelihood += 0.5 * (np.log(S) + ((P[t+1] - p_hat)**2) / S)
        
        K = C / S
        v_filter = v_pred + K * (P[t+1] - p_hat)
        V_filter = V_pred - (K**2) * S
        
    return log_likelihood

def compute_moments(P):
    """
    Computes a vector of statistical moments from the price series for GMM matching.
    """
    returns = np.diff(P)
    
    # 1. Volatility (Standard Deviation of returns)
    vol = np.std(returns)
    # 2. Kurtosis (Fat tails measurement)
    kurt = kurtosis(returns)
    # 3. Autocorrelation at Lag 1 (Short-term reversal/trend)
    acf_1 = np.corrcoef(returns[:-1], returns[1:])[0, 1] if len(returns) > 1 else 0
    # 4. Autocorrelation at Lag 20 (Medium-term trend matching K=20 horizons)
    acf_20 = np.corrcoef(returns[:-20], returns[20:])[0, 1] if len(returns) > 20 else 0
    
    return np.array([vol, kurt, acf_1, acf_20])

def gmm_objective(theta, true_moments, W_inv, N, alphas, betas, g, num_simulations=3):
    """
    Evaluates the GMM objective function D_W(theta)[cite: 80].
    Runs multiple simulations to reduce simulation noise.
    """
    kappa, gamma, sigma_N, sigma_V = theta
    
    simulated_moments_list = []
    for i in range(num_simulations):
        # Generate new paths using the candidate parameters
        P_sim, _, _ = generate_synthetic_data(N, kappa, gamma, sigma_N, sigma_V, g, alphas, betas, seed=None)
        sim_moms = compute_moments(P_sim)
        simulated_moments_list.append(sim_moms)
        
    avg_sim_moments = np.mean(simulated_moments_list, axis=0)
    
    # Distance calculation: (M_sim - M_true)^T * W_inv * (M_sim - M_true)[cite: 80]
    diff = avg_sim_moments - true_moments
    distance = diff.T @ W_inv @ diff
    
    return distance

def main():
    # Model Constants & Configuration
    np.random.seed(42)
    N = 2000
    K = 20
    g = 0.0
    
    # Multi-scale grid setup[cite: 63]
    l_min, l_max = 1.0, 48.0
    k_indices = np.arange(1, K + 1)
    l_k = l_min * (l_max / l_min) ** ((k_indices - 1) / (K - 1))
    alphas = 1.0 / l_k
    betas = 4.4343e-3 * (alphas ** 0.6205)[cite: 76]
    
    # True Parameters
    theta_true = np.array([0.015, 36.7, 0.043, 0.018])
    
    print("Generating synthetic data...")
    P_true, v_tilde_true, M_true = generate_synthetic_data(N, *theta_true, g, alphas, betas, seed=42)
    
    # Initial Guess (+20% perturbation)
    theta_guess = theta_true * 1.20 
    
    bounds = [
        (1e-4, 0.1),   # kappa
        (10.0, 100.0), # gamma
        (1e-4, 0.2),   # sigma_N
        (1e-4, 0.2)    # sigma_V
    ]
    
    # =========================================================================
    # 1. Unscented Kalman Filter (UKF) Estimation
    # =========================================================================
    print("\nStarting UKF Maximum Likelihood Estimation...")
    ukf_result = minimize(
        fun=ukf_log_likelihood,
        x0=theta_guess,
        args=(P_true, M_true, alphas, betas, g),
        method='L-BFGS-B',
        bounds=bounds,
        options={'disp': False, 'ftol': 1e-6}
    )
    theta_est_ukf = ukf_result.x
    
    # =========================================================================
    # 2. Generalized Method of Moments (GMM) Estimation
    # =========================================================================
    print("Starting GMM Estimation...")
    true_moments = compute_moments(P_true)
    
    # Identity matrix used for weighting to avoid instability of covariance inversion 
    # on small sample sizes (diagonal weighting also standard)[cite: 81]
    W_inv = np.eye(len(true_moments)) 
    
    gmm_result = minimize(
        fun=gmm_objective,
        x0=theta_guess,
        args=(true_moments, W_inv, N, alphas, betas, g, 3), # 3 simulations per evaluation
        method='L-BFGS-B',
        bounds=bounds,
        options={'disp': False, 'ftol': 1e-4, 'eps': 1e-3} # Larger epsilon for finite differences on noisy objective
    )
    theta_est_gmm = gmm_result.x

    # =========================================================================
    # 3. Evaluation and Comparison
    # =========================================================================
    ukf_errors = np.abs(theta_est_ukf - theta_true) / theta_true * 100
    gmm_errors = np.abs(theta_est_gmm - theta_true) / theta_true * 100
    
    print("\n" + "="*85)
    print(f"{'Parameter':<10} | {'True':<10} | {'UKF Est':<10} | {'UKF Err (%)':<12} | {'GMM Est':<10} | {'GMM Err (%)':<12}")
    print("-" * 85)
    
    param_names = ['kappa', 'gamma', 'sigma_N', 'sigma_V']
    for name, t_val, u_est, u_err, g_est, g_err in zip(param_names, theta_true, theta_est_ukf, ukf_errors, theta_est_gmm, gmm_errors):
        print(f"{name:<10} | {t_val:<10.4f} | {u_est:<10.4f} | {u_err:>11.2f}% | {g_est:<10.4f} | {g_err:>11.2f}%")
    print("="*85)
    print("\nComparison Note:")
    print("GMM naturally struggles with identifying unobservable state parameters (kappa, sigma_V) resulting in high relative RMSE[cite: 82, 89], whereas UKF filters the hidden state to achieve superior calibration accuracy.")

if __name__ == "__main__":
    main()