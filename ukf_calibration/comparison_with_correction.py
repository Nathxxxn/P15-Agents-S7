"""
Paired UKF-MLE vs. Optimal GMM Benchmark for the 8-Group Multi-Scale Chiarella HABM.

Aligned bit-for-bit with the GMM notebook (`recovery_optimal_pinv`):
  - Uses the exact 8-group (alpha_k, beta_k) from `calibrated_alpha_beta.csv`
  - Matches `simulate_model_many` identically (g=0, burnin=500, T=2000 levels, lag=0)
  - Reproduces the exact 20 synthetic price paths from `base_seed=123`
  - Uses identical box bounds to GMM: kappa in [1e-4, 0.5], gamma in [1, 150],
    sigma_eps in [1e-4, 0.3], sigma_eta in [1e-4, 0.3]
  - Implements the corrected UKF & RTS smoother (all Appendices B & C errata fixed)
  - Automatically loads `recovery_optimal_GMM_20.csv` (if present) for path-by-path
    paired comparison, otherwise falls back to Table 1 summary stats.
"""

import math
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize


# =============================================================================
# 0. LOAD EXACT 8-GROUP (alpha_k, beta_k) & DIAGNOSTICS
# =============================================================================

DEFAULT_ALPHA_K = np.array([
    0.0075329,  0.01828065, 0.02228814, 0.02709265,
    0.03387841, 0.04420053, 0.0658041,  0.13642758,
], dtype=np.float64)

DEFAULT_BETA_K = np.array([
    0.06315227,  0.14877606,  0.01942541,  0.05206985,
    0.11281017,  0.01576125, -0.12779127, -0.46021372,
], dtype=np.float64)

THETA_TRUE = np.array([0.015, 36.7, 0.043, 0.018], dtype=np.float64)
PARAM_NAMES = ["kappa", "gamma", "sigma_eps", "sigma_eta"]

# Fallback summary from Cell 253 of your GMM notebook if CSV is not in cwd
GMM_SUMMARY_FALLBACK = {
    "kappa":     {"mean_est": 0.019073, "bias":  0.004073, "std": 0.022381, "rel_rmse_%": 151.654681, "log_rmse": 2.223416},
    "gamma":     {"mean_est": 36.692569,"bias": -0.007431, "std": 0.799064, "rel_rmse_%":   2.177379, "log_rmse": 0.021952},
    "sigma_eps": {"mean_est": 0.042780, "bias": -0.000220, "std": 0.000756, "rel_rmse_%":   1.831396, "log_rmse": 0.018515},
    "sigma_eta": {"mean_est": 0.027501, "bias":  0.009501, "std": 0.043399, "rel_rmse_%": 246.813307, "log_rmse": 2.451687},
}


def load_alpha_beta(csv_path: str = "calibrated_alpha_beta.csv", beta_scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        alpha_k = pd.to_numeric(df["alpha_k"], errors="coerce").to_numpy(dtype=np.float64)
        beta_k = pd.to_numeric(df["beta_k"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        alpha_k = DEFAULT_ALPHA_K.copy()
        beta_k = DEFAULT_BETA_K.copy()
    return alpha_k, beta_scale * beta_k


def print_regime_diagnostics(theta_true: np.ndarray, alpha_k: np.ndarray, beta_k: np.ndarray) -> None:
    kappa, gamma, _, _ = theta_true
    q_inst = gamma * float(np.sum(alpha_k * beta_k)) - (kappa + float(np.sum(alpha_k)))
    tf_mask = beta_k > 0.0
    q_stab = kappa - gamma * float(np.sum(alpha_k[tf_mask] * beta_k[tf_mask]))
    # Discrete-time local AR(1) return slope at origin: sum(alpha_k * beta_k * gamma)
    local_ar1_slope = gamma * float(np.sum(alpha_k * beta_k))
    print(
        f"Regime diagnostics: K={len(alpha_k)}, sum(|beta|)={np.sum(np.abs(beta_k)):.4f}, "
        f"sum(beta)={np.sum(beta_k):.4f}, Q_inst={q_inst:.4f}, Q_stab={q_stab:.4f}, "
        f"local_AR1_slope={local_ar1_slope:.3f}"
    )
    if abs(local_ar1_slope) >= 1.0:
        print(
            "  [Warning] |local_AR1_slope| >= 1: unscaled beta_k causes local period-2 "
            "flip oscillation (kept at beta_scale=1.0 for exact GMM parity; set beta_scale < 0.4 "
            "for realistic Kyle's lambda scaling on real TEF data)."
        )


# =============================================================================
# STEP 1: BIT-FOR-BIT MATCH WITH GMM SYNTHETIC DATA GENERATOR
# =============================================================================

def simulate_model_exact_gmm(
    T: int,
    kappa: float,
    gamma: float,
    sigma_eps: float,
    sigma_eta: float,
    alpha_k: np.ndarray,
    beta_k: np.ndarray,
    burnin: int = 500,
    g: float = 0.0,
    kappa3: float = 0.0,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact single-path equivalent of `simulate_model_many` from the GMM notebook
    (n_runs=1, same RNG consumption order -> bit-for-bit identical prices when
    g=0.0 and kappa3=0.0).
    Returns p (length T), v (length T), M_sliced (shape (T, K)).
    """
    rng = np.random.default_rng(seed)
    K = len(alpha_k)
    total_T = T + burnin

    p = np.zeros(total_T, dtype=np.float64)
    v = np.zeros(total_T, dtype=np.float64)
    M = np.zeros((total_T, K), dtype=np.float64)

    # Match exact RNG draw order of `simulate_model_many(n_runs=1)`
    eps_shocks = rng.normal(size=(1, total_T))[0]
    eta_shocks = rng.normal(size=(1, total_T))[0]
    one_minus_a = 1.0 - alpha_k

    for t in range(1, total_T):
        if t >= 2:
            r_prev = p[t - 1] - p[t - 2]
            M[t] = one_minus_a * M[t - 1] + alpha_k * r_prev

        trend = float(np.dot(beta_k, np.tanh(gamma * M[t])))
        dx = v[t - 1] - p[t - 1]
        f_val = kappa * dx + (kappa3 * dx * dx * dx if kappa3 != 0.0 else 0.0)

        p[t] = p[t - 1] + f_val + trend + sigma_eps * eps_shocks[t]
        v[t] = v[t - 1] + g + sigma_eta * eta_shocks[t]

    return p[burnin:], v[burnin:], M[burnin:]


def reconstruct_gmm_experiment_seeds(n_experiments: int = 20, n_starts: int = 3, base_seed: int = 123):
    """
    Reproduce the exact `data_seed` sequence consumed by `recovery_optimal_pinv`
    in Cell 249 of the GMM notebook.
    """
    rng = np.random.default_rng(base_seed)
    data_seeds = []
    for _ in range(n_experiments):
        data_seed = int(rng.integers(0, 2**32 - 1))
        _ = int(rng.integers(0, 2**32 - 1))  # starts_seed
        _ = int(rng.integers(0, 2**32 - 1))  # shocks_eval seed
        for _ in range(n_starts):
            _ = int(rng.integers(0, 2**32 - 1))  # run_seed
        data_seeds.append(data_seed)
    return data_seeds


def compute_momentum_causal(prices: np.ndarray, alpha_k: np.ndarray) -> np.ndarray:
    """
    Causal momentum matrix M_used of shape (T-1, K) matching `simulate_model_many`:
    For step idx in 0..T-2 (predicting p[idx+1] from p[idx]):
        M_used[0]   = 0
        M_used[idx] = (1 - alpha_k) * M_used[idx-1] + alpha_k * (p[idx] - p[idx-1])
    """
    n_steps = len(prices) - 1
    K = len(alpha_k)
    M = np.zeros((n_steps, K), dtype=np.float64)
    one_minus_a = 1.0 - alpha_k
    for idx in range(1, n_steps):
        r_prev = prices[idx] - prices[idx - 1]
        M[idx] = one_minus_a * M[idx - 1] + alpha_k * r_prev
    return M


# =============================================================================
# STEP 2: CORRECTED UNSCENTED KALMAN FILTER (UKF) & RTS SMOOTHER
# =============================================================================

def ukf_filter_and_loglik(
    prices: np.ndarray,
    M_matrix: np.ndarray,
    beta_k: np.ndarray,
    kappa: float,
    gamma: float,
    sigma_eps: float,
    sigma_eta: float,
    g: float = 0.0,
    v_tilde_0: Optional[float] = None,
    sigma_0: float = 1.0,
    kappa3: float = 0.0,
    lik_warmup: int = 150,
    ut_a: float = 1.0,
    ut_k: float = 2.0,
    ut_b: float = 0.0,
    return_states: bool = False,
):
    """
    1D Unscented Kalman Filter (Majewski et al., 2018, Appendix C) with all
    errata corrections applied:
      - Prior init (Errata 1.6): v_pred[0] = v_tilde_0 + g, V_pred[0] = sigma_0^2
      - Observation alignment (Errata 1.5): predicts p[idx+1] from p[idx] and M[idx]
      - Corrected Kalman gain (Errata 2.1): K = C / S  (NOT S / C)
      - Corrected predictive log-likelihood (Errata 1.1 & Eq. C.1)
    """
    n_steps = len(prices) - 1
    if v_tilde_0 is None:
        v_tilde_0 = float(prices[0]) - g

    # Unscented Transform weights (a=1, k=2, b=0 -> lam=2, W=[2/3, 1/6, 1/6])
    lam = (ut_a * ut_a) * (1.0 + ut_k) - 1.0
    denom = 1.0 + lam
    sqrt_denom = math.sqrt(denom)
    wm0 = lam / denom
    wc0 = wm0 + (1.0 - ut_a * ut_a + ut_b)
    wi = 0.5 / denom

    sig_eps_sq = sigma_eps * sigma_eps
    sig_eta_sq = sigma_eta * sigma_eta

    trend_list = (np.tanh(gamma * M_matrix) @ beta_k).tolist()
    p_list = prices.tolist()

    if return_states:
        v_pred_arr = np.empty(n_steps, dtype=np.float64)
        V_pred_arr = np.empty(n_steps, dtype=np.float64)
        v_filt_arr = np.empty(n_steps, dtype=np.float64)
        V_filt_arr = np.empty(n_steps, dtype=np.float64)

    ll_sum = 0.0
    vf = 0.0
    Vf = 0.0

    for idx in range(n_steps):
        if idx == 0:
            vp = v_tilde_0 + g
            Vp = sigma_0 * sigma_0
        else:
            vp = vf + g
            Vp = Vf + sig_eta_sq

        spread = sqrt_denom * math.sqrt(Vp)
        p_prev = p_list[idx]
        u = trend_list[idx]

        dx0 = vp - p_prev
        dx1 = (vp + spread) - p_prev
        dx2 = (vp - spread) - p_prev

        if kappa3 == 0.0:
            py0 = p_prev + kappa * dx0 + u
            py1 = p_prev + kappa * dx1 + u
            py2 = p_prev + kappa * dx2 + u
        else:
            py0 = p_prev + kappa * dx0 + kappa3 * (dx0 * dx0 * dx0) + u
            py1 = p_prev + kappa * dx1 + kappa3 * (dx1 * dx1 * dx1) + u
            py2 = p_prev + kappa * dx2 + kappa3 * (dx2 * dx2 * dx2) + u

        p_hat = wm0 * py0 + wi * (py1 + py2)
        e0 = py0 - p_hat
        e1 = py1 - p_hat
        e2 = py2 - p_hat

        S = wc0 * (e0 * e0) + wi * (e1 * e1 + e2 * e2) + sig_eps_sq
        if S <= 1e-18 or not math.isfinite(S):
            return (-1e12, None) if return_states else -1e12

        C = wi * (e1 - e2) * spread
        K = C / S  # Errata 2.1 fix

        innov = p_list[idx + 1] - p_hat
        vf = vp + K * innov
        Vf = Vp - (K * K) * S
        if Vf < 1e-12:
            Vf = 1e-12

        if idx >= lik_warmup:
            ll_sum += math.log(S) + (innov * innov) / S

        if return_states:
            v_pred_arr[idx] = vp
            V_pred_arr[idx] = Vp
            v_filt_arr[idx] = vf
            V_filt_arr[idx] = Vf

    t_eff = n_steps - lik_warmup
    loglik = -0.5 * t_eff * math.log(2.0 * math.pi) - 0.5 * ll_sum
    if not return_states:
        return loglik

    return loglik, {
        "v_pred": v_pred_arr,
        "V_pred": V_pred_arr,
        "v_filt": v_filt_arr,
        "V_filt": V_filt_arr,
    }


def rts_smoother(states: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Corrected RTS backward smoother (Errata 1.2 & 1.3)."""
    v_pred, V_pred = states["v_pred"], states["V_pred"]
    v_filt, V_filt = states["v_filt"], states["V_filt"]
    n = len(v_filt)
    v_smooth = np.empty(n, dtype=np.float64)
    V_smooth = np.empty(n, dtype=np.float64)
    v_smooth[-1] = v_filt[-1]
    V_smooth[-1] = V_filt[-1]
    for idx in range(n - 2, -1, -1):
        J = V_filt[idx] / V_pred[idx + 1]
        v_smooth[idx] = v_filt[idx] + J * (v_smooth[idx + 1] - v_pred[idx + 1])
        V_smooth[idx] = V_filt[idx] + (J * J) * (V_smooth[idx + 1] - V_pred[idx + 1])
    return v_smooth, V_smooth


# =============================================================================
# STEP 3: DIRECT MAXIMUM LIKELIHOOD ESTIMATION (SAME BOUNDS AS GMM)
# =============================================================================

def estimate_ukf_mle(
    prices: np.ndarray,
    alpha_k: np.ndarray,
    beta_k: np.ndarray,
    g: float = 0.0,
    sigma_0: float = 1.0,
    lik_warmup: int = 150,
    n_starts: int = 6,
    seed: int = 42,
) -> Dict:
    """
    Direct MLE of theta = (kappa, gamma, sigma_eps, sigma_eta) using identical
    parameter bounds to your GMM notebook, optimized in log-space via multi-start L-BFGS-B.
    """
    rng = np.random.default_rng(seed)
    M_matrix = compute_momentum_causal(prices, alpha_k)

    # Exact same box bounds as `estimate_gmm` in Cell 232
    bounds = [
        (math.log(1e-4), math.log(0.5)),    # kappa
        (math.log(1.0),  math.log(150.0)),  # gamma
        (math.log(1e-4), math.log(0.3)),    # sigma_eps
        (math.log(1e-4), math.log(0.3)),    # sigma_eta
    ]
    lows = np.array([b[0] for b in bounds])
    highs = np.array([b[1] for b in bounds])

    def neg_loglik(phi: np.ndarray) -> float:
        kappa = math.exp(float(phi[0]))
        gamma = math.exp(float(phi[1]))
        sigma_eps = math.exp(float(phi[2]))
        sigma_eta = math.exp(float(phi[3]))
        return -ukf_filter_and_loglik(
            prices=prices,
            M_matrix=M_matrix,
            beta_k=beta_k,
            kappa=kappa,
            gamma=gamma,
            sigma_eps=sigma_eps,
            sigma_eta=sigma_eta,
            g=g,
            sigma_0=sigma_0,
            lik_warmup=lik_warmup,
            return_states=False,
        )

    # Data-driven start + log-uniform starts across the exact GMM search box
    std_ret = float(np.std(np.diff(prices)))
    starts = [
        np.clip(
            np.log([0.02, 30.0, max(0.5 * std_ret, 1e-3), max(0.25 * std_ret, 1e-3)]),
            lows + 1e-4,
            highs - 1e-4,
        )
    ]
    for _ in range(n_starts - 1):
        starts.append(rng.uniform(lows + 1e-3, highs - 1e-3))

    best_res = None
    for x0 in starts:
        res = minimize(
            neg_loglik,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 400},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    theta_hat = np.exp(best_res.x)
    at_bound = [
        (abs(val - lo) < 1e-3) or (abs(val - hi) < 1e-3)
        for val, (lo, hi) in zip(best_res.x, bounds)
    ]

    ll_opt, states = ukf_filter_and_loglik(
        prices=prices,
        M_matrix=M_matrix,
        beta_k=beta_k,
        kappa=float(theta_hat[0]),
        gamma=float(theta_hat[1]),
        sigma_eps=float(theta_hat[2]),
        sigma_eta=float(theta_hat[3]),
        g=g,
        sigma_0=sigma_0,
        lik_warmup=lik_warmup,
        return_states=True,
    )
    v_smooth, V_smooth = rts_smoother(states)

    return {
        "theta_hat": theta_hat,
        "at_bound": at_bound,
        "loglik": ll_opt,
        "success": bool(best_res.success),
        "v_smooth": v_smooth,
        "V_smooth": V_smooth,
    }


# =============================================================================
# STEP 4: PAIRED EVALUATION & COMPARISON AGAINST GMM
# =============================================================================

def run_paired_ukf_vs_gmm(
    T: int = 2000,
    burnin: int = 500,
    lik_warmup: int = 150,
    n_experiments: int = 20,
    beta_scale: float = 1.0,
    gmm_csv_path: str = "recovery_optimal_GMM_20.csv",
    save_csv_path: str = "recovery_UKF_MLE_20.csv",
    make_plots: bool = False,
) -> pd.DataFrame:
    alpha_k, beta_k = load_alpha_beta(beta_scale=beta_scale)
    print("=" * 98)
    print(f"PAIRED UKF-MLE vs. OPTIMAL GMM BENCHMARK (T={T}, burnin={burnin}, warmup={lik_warmup}, N={n_experiments})")
    print_regime_diagnostics(THETA_TRUE, alpha_k, beta_k)
    print("=" * 98)

    data_seeds = reconstruct_gmm_experiment_seeds(n_experiments=n_experiments, n_starts=3, base_seed=123)

    rows = []
    t_start = time.perf_counter()
    for exp_id, data_seed in enumerate(data_seeds):
        p, v, _ = simulate_model_exact_gmm(
            T=T,
            kappa=THETA_TRUE[0],
            gamma=THETA_TRUE[1],
            sigma_eps=THETA_TRUE[2],
            sigma_eta=THETA_TRUE[3],
            alpha_k=alpha_k,
            beta_k=beta_k,
            burnin=burnin,
            g=0.0,
            seed=data_seed,
        )
        est = estimate_ukf_mle(
            prices=p,
            alpha_k=alpha_k,
            beta_k=beta_k,
            g=0.0,
            sigma_0=1.0,
            lik_warmup=lik_warmup,
            n_starts=6,
            seed=10000 + exp_id,
        )
        th = est["theta_hat"]

        # Latent V_t recovery metrics post-warmup (v_smooth[i] estimates v[i] for i=0..T-2)
        v_true_eval = v[lik_warmup:-1]
        v_hat_eval = est["v_smooth"][lik_warmup:]
        v_rmse = float(np.sqrt(np.mean((v_hat_eval - v_true_eval) ** 2)))
        mis_corr = float(np.corrcoef(p[lik_warmup:-1] - v_true_eval, p[lik_warmup:-1] - v_hat_eval)[0, 1])

        rows.append({
            "exp_id": exp_id,
            "data_seed": data_seed,
            "loglik": est["loglik"],
            "success": est["success"],
            "kappa_hat": th[0],
            "gamma_hat": th[1],
            "sigma_eps_hat": th[2],
            "sigma_eta_hat": th[3],
            "kappa_at_bound": est["at_bound"][0],
            "sigma_eta_at_bound": est["at_bound"][3],
            "v_rmse": v_rmse,
            "mispricing_corr": mis_corr,
        })

    elapsed = time.perf_counter() - t_start
    ukf_df = pd.DataFrame(rows)
    ukf_df.to_csv(save_csv_path, index=False)
    print(f"Completed {n_experiments} UKF-MLE calibrations in {elapsed:.2f}s ({elapsed / n_experiments:.2f}s/path).")
    print(
        f"Latent fundamental tracking (RTS smoother): mean RMSE(V_hat - V) = {ukf_df['v_rmse'].mean():.4f}, "
        f"mean Corr(mispricing) = {ukf_df['mispricing_corr'].mean():.4f}\n"
    )

    # Optional paired load of GMM CSV
    gmm_df = pd.read_csv(gmm_csv_path) if (beta_scale == 1.0 and os.path.exists(gmm_csv_path)) else None

    # Summary comparison table (using exact Cell 253 formulas)
    header = (
        f"{'Param':<10} | {'True':>6} | "
        f"{'GMM Mean':>8} {'GMM RMSE%':>10} {'GMM LogR':>8} | "
        f"{'UKF Mean':>8} {'UKF Med':>8} {'UKF RMSE%':>10} {'UKF LogR':>8} | "
        f"{'RMSE Gain':>9}"
    )
    if gmm_df is not None:
        header += f" | {'UKF Win%':>8}"
    print(header)
    print("-" * len(header))

    for i, name in enumerate(PARAM_NAMES):
        true_val = THETA_TRUE[i]
        u_vals = ukf_df[f"{name}_hat"].to_numpy(dtype=np.float64)
        u_mean = float(np.mean(u_vals))
        u_med = float(np.median(u_vals))
        u_rel_rmse = 100.0 * float(np.sqrt(np.mean(((u_vals - true_val) / true_val) ** 2)))
        u_log_rmse = float(np.sqrt(np.mean((np.log(u_vals / true_val)) ** 2)))

        if gmm_df is not None:
            g_vals = gmm_df[f"{name}_hat"].to_numpy(dtype=np.float64)
            g_mean = float(np.mean(g_vals))
            g_rel_rmse = 100.0 * float(np.sqrt(np.mean(((g_vals - true_val) / true_val) ** 2)))
            g_log_rmse = float(np.sqrt(np.mean((np.log(g_vals / true_val)) ** 2)))
            win_pct = 100.0 * float(np.mean(np.abs(np.log(u_vals / true_val)) < np.abs(np.log(g_vals / true_val))))
        else:
            g_ref = GMM_SUMMARY_FALLBACK[name]
            g_mean, g_rel_rmse, g_log_rmse, win_pct = g_ref["mean_est"], g_ref["rel_rmse_%"], g_ref["log_rmse"], None

        gain = g_rel_rmse / max(u_rel_rmse, 1e-12)
        line = (
            f"{name:<10} | {true_val:>6.3f} | "
            f"{g_mean:>8.4f} {g_rel_rmse:>9.2f}% {g_log_rmse:>8.3f} | "
            f"{u_mean:>8.4f} {u_med:>8.4f} {u_rel_rmse:>9.2f}% {u_log_rmse:>8.3f} | "
            f"{gain:>8.2f}x"
        )
        if win_pct is not None:
            line += f" | {win_pct:>7.1f}%"
        print(line)

    if make_plots:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, i in zip(axes.flat, range(4)):
            name = PARAM_NAMES[i]
            u_vals = ukf_df[f"{name}_hat"].to_numpy()
            if gmm_df is not None:
                g_vals = gmm_df[f"{name}_hat"].to_numpy()
                ax.hist(g_vals, bins=12, alpha=0.45, label="GMM (optimal_pinv)")
            ax.hist(u_vals, bins=12, alpha=0.65, label="UKF-MLE")
            ax.axvline(THETA_TRUE[i], color="red", ls="--", lw=1.8, label="True")
            ax.axvline(np.mean(u_vals), color="black", ls=":", lw=1.8, label="UKF Mean")
            ax.set_title(f"Recovery Distribution: {name}")
            ax.set_xlabel(name)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    return ukf_df


if __name__ == "__main__":
    # Exact paired comparison on the 20 synthetic paths of `recovery_optimal_GMM_20.csv`
    run_paired_ukf_vs_gmm(T=2000, burnin=500, lik_warmup=150, n_experiments=20, beta_scale=1.0, make_plots=False)