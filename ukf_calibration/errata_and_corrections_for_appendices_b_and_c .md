# Errata and Corrections: Appendices B and C

**Reference Paper:** Adam A. Majewski, Stefano Ciliberti, and Jean-Philippe Bouchaud, *"Co-existence of Trend and Value in Financial Markets: Estimating an Extended Chiarella Model"* (arXiv:1807.11751v1, 2018).

## Summary

A line-by-line review of **Appendix B** (Expectation-Maximization algorithm with Kalman filtering/smoothing for the linear state-space model in Eq. (3.8)) and **Appendix C** (direct maximum-likelihood estimation with the Unscented Kalman Filter for the non-linear model in Eq. (4.2)) reveals **five major mathematical errors** and a number of minor index, consistency, and notation errors.

Because the empirical log-likelihoods (Tables 3 and 5) and smoothed fundamental value trajectories (Figures 3, 7, and 16--19) behave sensibly, these mistakes are almost certainly transcription or typesetting errors in the appendices rather than bugs in the authors' underlying estimation code.

For reference, the discrete-time linear state-space model (Eq. (3.8)) is:

$$
\tilde{v}_{t+1} = g + \tilde{v}_t + \tilde{\eta}_{t+1}, \qquad \tilde{\eta}_{t+1} \sim \mathcal{N}(0, \sigma_V^2)
$$

$$
p_{t+1} = p_t + \kappa(\tilde{v}_{t+1} - p_t) + \beta u_{t+1} + \epsilon_{t+1}, \qquad \epsilon_{t+1} \sim \mathcal{N}(0, \sigma_N^2)
$$

## 1. Major Mathematical Errors in Appendix B

### 1.1 Sign and Factor-of-2 Error in the Predictive Log-Likelihood --- Eq. (B.22)

**As written (p. 48):**

$$
\mathcal{L}(\theta) = -\frac{T}{2}\ln 2\pi - \frac{1}{2}\sum_{t=1}^T \left[\ln(\kappa^2 V_t^{t-1} + \sigma_N^2) - \frac{(p_t - p_{t-1} - \mu_t)^2}{2(\kappa^2 V_t^{t-1} + \sigma_N^2)}\right]
$$

where $\mu_t = \kappa(\tilde{v}_t^{t-1} - p_{t-1}) + \beta u_t$.

**What is wrong:**

1. **Wrong sign:** Because $-\frac{1}{2}$ is already factored out in front of the summation, the minus sign inside the brackets produces a *positive* quadratic term $+\frac{(p_t - p_{t-1} - \mu_t)^2}{4(\kappa^2 V_t^{t-1} + \sigma_N^2)}$. Maximizing this expression would drive predictions away from the observed prices.

2. **Extra factor of** $2$**:** The $2$ in the denominator inside the brackets multiplies the $\frac{1}{2}$ outside the sum, yielding $\frac{1}{4}$ instead of $\frac{1}{2}$.

Note that the authors write the analogous Gaussian predictive log-likelihood correctly in Eq. (C.1) directly underneath Eq. (B.22).

**Correction:**

$$
\mathcal{L}(\theta) = -\frac{T}{2}\ln 2\pi - \frac{1}{2}\sum_{t=1}^T \left[\ln(\kappa^2 V_t^{t-1} + \sigma_N^2) + \frac{(p_t - p_{t-1} - \mu_t)^2}{\kappa^2 V_t^{t-1} + \sigma_N^2}\right]
$$

### 1.2 Missing Drift Term in the Kalman Smoother (RTS) Mean Recursion --- Eq. (B.11)

**As written (p. 46):**

$$
\tilde{v}_{t-1}^T = \tilde{v}_{t-1}^{t-1} + J_{t-1}(\tilde{v}_t^T - \tilde{v}_{t-1}^{t-1})
$$

**What is wrong:**
In the Rauch--Tung--Striebel (RTS) backward smoothing recursion, the innovation term inside the parentheses must subtract the **one-step-ahead predicted mean** $\tilde{v}_t^{t-1} = \tilde{v}_{t-1}^{t-1} + g^{(n)}$, not the filtered mean $\tilde{v}_{t-1}^{t-1}$. Subtracting $\tilde{v}_{t-1}^{t-1}$ omits the drift $g^{(n)}$ at every backward step and biases the smoothed trajectory whenever $g^{(n)} \neq 0$.

**Correction:**

$$
\tilde{v}_{t-1}^T = \tilde{v}_{t-1}^{t-1} + J_{t-1}(\tilde{v}_t^T - \tilde{v}_t^{t-1}) = \tilde{v}_{t-1}^{t-1} + J_{t-1}(\tilde{v}_t^T - \tilde{v}_{t-1}^{t-1} - g^{(n)})
$$

### 1.3 Incorrect M-Step Update for Initial Standard Deviation $\sigma_0^{(n+1)}$ --- Eq. (B.21)

**As written (p. 48):**

$$
\sigma_0^{(n+1)} = \sqrt{E_n \tilde{v}_1^2} - (\tilde{v}_0^{(n+1)})^2
$$

**What is wrong:**
In Eq. (B.6), the initial state prior is modeled as $\tilde{v}_1 \sim \mathcal{N}(\tilde{v}_0 + g, \sigma_0^2)$, which yields $\tilde{v}_0^{(n+1)} = E_n\tilde{v}_1 - g^{(n+1)}$ in Eq. (B.20). Differentiating $\mathcal{G}(\theta, \theta_n)$ with respect to $\sigma_0$ and setting the derivative to zero gives:

$$
(\sigma_0^{(n+1)})^2 = E_n\left[(\tilde{v}_1 - \tilde{v}_0^{(n+1)} - g^{(n+1)})^2\right] = E_n\left[(\tilde{v}_1 - E_n\tilde{v}_1)^2\right] = E_n\tilde{v}_1^2 - (\tilde{v}_0^{(n+1)} + g^{(n+1)})^2 = V_1^T
$$

Equation (B.21) contains two errors:

1. It drops $g^{(n+1)}$ from the squared mean term.

2. The square root only covers $E_n\tilde{v}_1^2$ instead of the entire variance difference (which can even produce negative values for $\sigma_0^{(n+1)}$).

**Correction:**

$$
\sigma_0^{(n+1)} = \sqrt{E_n\tilde{v}_1^2 - (\tilde{v}_0^{(n+1)} + g^{(n+1)})^2} = \sqrt{E_n\tilde{v}_1^2 - (E_n\tilde{v}_1)^2} = \sqrt{V_1^T}
$$

*Implementation remark:* Even with the corrected M-step, jointly maximizing over both $\tilde{v}_0$ and $\sigma_0$ on a single time series strictly shrinks the initial variance at every iteration ($V_1^T \le V_1^1 < V_1^0 = (\sigma_0^{(n)})^2$), driving $\sigma_0^{(n)} \to 0$. In practice, $\sigma_0$ is usually fixed to a constant rather than updated inside the M-step.

### 1.4 Shifted Observation Indices in the Kalman Filter Measurement Update --- Eq. (B.10)

**As written (p. 46):**

$$
\tilde{v}_{t+1}^{t+1} = \tilde{v}_{t+1}^t + K_{t+1}\left(p_t - p_{t-1} - \kappa^{(n)}(\tilde{v}_{t+1}^t - p_{t-1}) - \beta^{(n)} u_t\right)
$$

**What is wrong:**
From the observation equation in Eq. (3.8), the observation at time $t+1$ is $p_{t+1} - p_t = \kappa(\tilde{v}_{t+1} - p_t) + \beta u_{t+1} + \epsilon_{t+1}$. Updating the predicted state $\tilde{v}_{t+1}^t$ to the filtered state $\tilde{v}_{t+1}^{t+1}$ requires the innovation from time $t+1$, not time $t$. All observation and control indices ($p_t$, $p_{t-1}$, $u_t$) are shifted backward by one step.

**Correction:**

$$
\tilde{v}_{t+1}^{t+1} = \tilde{v}_{t+1}^t + K_{t+1}\left(p_{t+1} - p_t - \kappa^{(n)}(\tilde{v}_{t+1}^t - p_t) - \beta^{(n)} u_{t+1}\right)
$$

## 2. Major Mathematical Error in Appendix C

### 2.1 Inverted Kalman Gain in the Unscented Kalman Filter --- Eq. (C.6)

**As written (p. 49):**

$$
K_{t+1} = S_{t+1} / C_{t+1}
$$

where $S_{t+1}$ is the predicted variance of the observation $p_{t+1}$ and $C_{t+1}$ is the cross-covariance between the hidden state $\tilde{v}_{t+1}$ and the observation $p_{t+1}$.

**What is wrong:**
The ratio is upside down. In both the linear Kalman filter and the Unscented Kalman Filter (UKF), the filter gain is the cross-covariance divided by the innovation variance:

$$
K_{t+1} = C_{t+1} / S_{t+1}
$$

**Verification:**

1. **Linear special case:** Setting $f(x) = \kappa x$ in Eqs. (C.3)--(C.4) gives $C_{t+1} = \kappa V_{t+1}^t$ and $S_{t+1} = \kappa^2 V_{t+1}^t + \sigma_N^2$. Then $C_{t+1}/S_{t+1} = \frac{\kappa V_{t+1}^t}{\kappa^2 V_{t+1}^t + \sigma_N^2}$, matching Eq. (B.10) exactly. The printed formula $S_{t+1}/C_{t+1}$ is its reciprocal and diverges as $\kappa \to 0$.

2. **Posterior variance consistency:** The third line of Eq. (C.6) is $V_{t+1}^{t+1} = V_{t+1}^t - (K_{t+1})^2 S_{t+1}$. Substituting $K_{t+1} = C_{t+1}/S_{t+1}$ yields $V_{t+1}^{t+1} = V_{t+1}^t - C_{t+1}^2 / S_{t+1} \ge 0$ (by Cauchy--Schwarz). Substituting the printed $S_{t+1}/C_{t+1}$ instead gives $V_{t+1}^t - S_{t+1}^3 / C_{t+1}^2$, which is dimensionally inconsistent and produces negative variances.

**Correction:**

$$
K_{t+1} = C_{t+1} / S_{t+1}
$$

## 3. Minor Index, Consistency, and Notation Errors

| Location | Paper Text / Formula | Issue & Correction | 
| ----- | ----- | ----- | 
| **Page 43, Section B.1, line 1** | $\theta = \{\kappa, \beta, \sigma_N, \sigma_V, g\}$ | Incomplete parameter vector: Sections B.2 and B.4 also treat $\tilde{v}_0$ and $\sigma_0$ as parameters in $\theta$ and maximize over them in Eqs. (B.20)--(B.21). | 
| **Page 43, before Eq. (B.3)** | Defines energy as $-\ln(p_{1:T}, \tilde{v}_{1:T} \mid \theta)$ and calls $\mathcal{F}(Q, \theta)$ "expected energy plus entropy" and "the free energy." | Missing $P$ inside the logarithm, and sign convention error: with energy $E = -\ln P$, $\mathcal{F}(Q,\theta) = -\langle E \rangle + S$ is **negative** expected energy plus entropy---i.e., the **negative** free energy (or ELBO), which is why $\mathcal{F}$ is maximized rather than minimized. | 
| **Page 44, below Eq. (B.5)** | "We compute $P(\tilde{v}_{1:t} \mid p_{1:t}, \theta_n)$ by means of Bayesian filtering." | Conflates filtering and smoothing: the E-step posterior $Q_{n+1} = P(\tilde{v}_{1:T} \mid p_{1:T}, \theta_n)$ in Eq. (B.5) requires Bayesian **smoothing** over $1:T$, not only filtering up to $t$ (correctly clarified in Section B.2). | 
| **Eq. (B.6), line 3 (p. 45)** | $-2g(E_n\tilde{v}_{t+1} - \tilde{v}_0)$ | Free index $t+1$ appears outside any summation. Expanding $E_n[(\tilde{v}_1 - \tilde{v}_0 - g)^2]$ gives $-2g(E_n\tilde{v}_1 - \tilde{v}_0)$. | 
| **Page 45, below Eq. (B.6)** | "...sufficient to know distributions $P(\tilde{v}_t \mid p_{1:T}, \theta_n)$ and $P(\tilde{v}_t, \tilde{v}_{t+1} \mid p_{1:T}, \theta_n)$ for $t = 1, \dots, T-1$." | Truncated index range: while the pairwise distributions run over $t = 1, \dots, T-1$, the marginal $P(\tilde{v}_t \mid p_{1:T}, \theta_n)$ is needed for $t = 1, \dots, T$ (because the first sum in Eq. (B.6) includes $t = T$). | 
| **Page 45, below Eq. (B.8)** | $P(\tilde{v}_{t+1} \mid \tilde{v}_t, \theta_n) = \mathcal{N}(\tilde{v}_t, \sigma_V)$ | Missing drift $g$ and uses standard deviation instead of variance (unlike Eq. (B.9)). Should be $\mathcal{N}(\tilde{v}_t + g, \sigma_V^2)$. | 
| **Eq. (B.10), lines 2 & 5 (p. 46)** | Uses $\tilde{V}_t^t$ and $\tilde{V}_{t+1}^t$ on the right-hand sides. | Stray tildes on the variance symbol; should be $V_t^t$ and $V_{t+1}^t$. | 
| **Page 46, below Eq. (B.10)** | Initializes filter with $\tilde{v}_1^0 = \tilde{v}_0^{(n)}$. | Inconsistent with Eq. (B.6) and Eq. (B.20), which model $\tilde{v}_1 \sim \mathcal{N}(\tilde{v}_0 + g, \sigma_0^2)$. Should be $\tilde{v}_1^0 = \tilde{v}_0^{(n)} + g^{(n)}$. | 
| **Eq. (B.11), line 3 (p. 46)** | $V_{t-1}^T = V_{t-1}^{t-1} + (J_{t-1})^2(V_t^T - V_{t-1}^t)$ | Swapped subscript/superscript on the predicted variance $V_{t-1}^t$. Should be $V_t^{t-1}$. | 
| **Pages 46 & 49 (text & footnote 12)** | Refers to the smoothed value recursion as $\tilde{v}_{t+1}^T$. | Typo; Eq. (B.11) computes $\tilde{v}_{t-1}^T$. | 
| **Page 47, below Eq. (B.12)** | $C_{T-1,T}^T = (1 - \kappa K_T) V_{T-1}^{T-1}$ | Missing iteration superscript on $\kappa$; should be $\kappa^{(n)}$. | 
| **Eq. (B.13) (p. 47)** | $E_n\tilde{v}_{k+1}\tilde{v}_k = C_{k-1,k}^T + \tilde{v}_k^T \tilde{v}_{k+1}^T$ | Shifted covariance index $C_{k-1,k}^T$. Should be $C_{k,k+1}^T + \tilde{v}_k^T \tilde{v}_{k+1}^T$. | 
| **Eq. (C.4), line 1 (p. 49)** | $\hat{P}_{t+1} = \sum_{i=0}^2 W_i^{(m)} \mathcal{P}_{t+1}^{(i)}$ | Capitalization mismatch ($\hat{P}_{t+1}$ vs. $\hat{p}_{t+1}$ used in the rest of Eq. (C.4) and Eq. (C.6)). | 
| **Page 49, closing paragraph** | "Then we approximate the predicting distribution by Gaussian... recursions for $\tilde{v}_{t+1}^T$, $V_{t-1}^T$, $C_{t-1,t}^T$ and $J_{t-1}$ are the same as in (B.11) and (B.12)." | Two issues: (1) Because the state transition is linear-Gaussian, it is the **filtering** distribution $P(\tilde{v}_t \mid p_{1:t}, \theta)$ (after the non-linear observation update) that is approximated as Gaussian by the UKF, which then makes the predicting distribution Gaussian automatically. (2) While the smoother recursions (B.11) and (B.12) hold (once corrected), the linear-model initialization $C_{T-1,T}^T = (1 - \kappa K_T) V_{T-1}^{T-1}$ does **not** hold for the non-linear model (4.2); if lag-one covariances were needed (they are not used for direct MLE or smoothing plots), the UKF initialization is $C_{T-1,T}^T = J_{T-1} V_T^T = \left(1 - \frac{K_T^2 S_T}{V_T^{T-1}}\right) V_{T-1}^{T-1}$. | 

## 4. Clean Reference: Corrected Equations

*(Note: All other derivations in Appendices B and C---including Eqs. (B.1)--(B.5), (B.7)--(B.9), the Shumway--Stoffer recursion in (B.12), the M-step updates in (B.14)--(B.20), and the UKF sigma points and weights in (C.1)--(C.5)---were verified and are mathematically correct.)*

### 4.1 Kalman Filter (Appendix B, Eq. (B.10))

Initialize at $t = 1$ with $\tilde{v}_1^0 = \tilde{v}_0^{(n)} + g^{(n)}$ and $V_1^0 = (\sigma_0^{(n)})^2$. For $t = 0, \dots, T-1$ (applying the prediction step for $t \ge 1$):

$$
\tilde{v}_{t+1}^t = \tilde{v}_t^t + g^{(n)}
$$

$$
V_{t+1}^t = V_t^t + (\sigma_V^{(n)})^2
$$

$$
K_{t+1} = \frac{\kappa^{(n)} V_{t+1}^t}{(\kappa^{(n)})^2 V_{t+1}^t + (\sigma_N^{(n)})^2}
$$

$$
\tilde{v}_{t+1}^{t+1} = \tilde{v}_{t+1}^t + K_{t+1}\left(p_{t+1} - p_t - \kappa^{(n)}(\tilde{v}_{t+1}^t - p_t) - \beta^{(n)} u_{t+1}\right)
$$

$$
V_{t+1}^{t+1} = (1 - \kappa^{(n)} K_{t+1}) V_{t+1}^t
$$

### 4.2 Rauch--Tung--Striebel Smoother & Expectations (Appendix B, Eqs. (B.11)--(B.13))

For $t = T, T-1, \dots, 2$:

$$
J_{t-1} = \frac{V_{t-1}^{t-1}}{V_t^{t-1}}
$$

$$
\tilde{v}_{t-1}^T = \tilde{v}_{t-1}^{t-1} + J_{t-1}\left(\tilde{v}_t^T - \tilde{v}_t^{t-1}\right)
$$

$$
V_{t-1}^T = V_{t-1}^{t-1} + J_{t-1}^2\left(V_t^T - V_t^{t-1}\right)
$$

Lag-one smoothed covariances (initialized with $C_{T-1,T}^T = (1 - \kappa^{(n)} K_T) V_{T-1}^{T-1} = J_{T-1} V_T^T$, and running $t = T, \dots, 3$):

$$
C_{t-2,t-1}^T = V_{t-1}^{t-1} J_{t-2} + J_{t-1}\left(C_{t-1,t}^T - V_{t-1}^{t-1}\right) J_{t-2} = J_{t-2} V_{t-1}^T
$$

Smoothed sufficient statistics:

$$
E_n\tilde{v}_k = \tilde{v}_k^T, \qquad E_n\tilde{v}_k^2 = V_k^T + (\tilde{v}_k^T)^2, \qquad E_n\tilde{v}_{k+1}\tilde{v}_k = C_{k,k+1}^T + \tilde{v}_k^T \tilde{v}_{k+1}^T
$$

### 4.3 Corrected M-Step Initial Variance & Predictive Log-Likelihood (Appendix B, Eqs. (B.21)--(B.22))

$$
\sigma_0^{(n+1)} = \sqrt{E_n\tilde{v}_1^2 - (\tilde{v}_0^{(n+1)} + g^{(n+1)})^2} = \sqrt{E_n\tilde{v}_1^2 - (E_n\tilde{v}_1)^2} = \sqrt{V_1^T}
$$

$$
\mathcal{L}(\theta) = -\frac{T}{2}\ln 2\pi - \frac{1}{2}\sum_{t=1}^T \left[\ln(\kappa^2 V_t^{t-1} + \sigma_N^2) + \frac{(p_t - p_{t-1} - \mu_t)^2}{\kappa^2 V_t^{t-1} + \sigma_N^2}\right]
$$

where $\mu_t = \kappa(\tilde{v}_t^{t-1} - p_{t-1}) + \beta u_t$.

### 4.4 Unscented Kalman Filter Measurement Update (Appendix C, Eq. (C.6))

$$
K_{t+1} = \frac{C_{t+1}}{S_{t+1}}
$$

$$
\tilde{v}_{t+1}^{t+1} = \tilde{v}_{t+1}^t + K_{t+1}(p_{t+1} - \hat{p}_{t+1})
$$

$$
V_{t+1}^{t+1} = V_{t+1}^t - K_{t+1}^2 S_{t+1}
$$