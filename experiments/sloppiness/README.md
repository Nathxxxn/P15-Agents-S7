# Chiarella trajectory sloppiness

This experiment uses the single-timescale, linear-fundamentalist model of
Kurth, Majewski and Bouchaud. Its inputs are the 27 rounded vectors in Table 1
and the common monthly trend rate of 0.2 from Section 4.2.
[PLOS One article](https://doi.org/10.1371/journal.pone.0340409) ·
[Authors' preprint and Appendix B](https://arxiv.org/html/2505.07820v2#A2)

## Reproduction protocol

The de-drifted Eq. (13) has a one-month step. Its transitions are

```text
r[t+1] = -kappa * (P[t] - V[t]) + beta * tanh(gamma * M[t]) + sigma_N * eN[t+1]
M[t+1] = (1 - alpha) * M[t] + alpha * r[t]
V[t+1] = V[t] + sigma_V * eV[t+1]
P[t+1] = P[t] + r[t+1]
```

The noise streams are independent standardized Gaussians. The momentum update
uses the *previous* return, as in the repository's `chiarella_model.py`.
Equation (3), the continuous-time model, adds the same drift to price and value,
and removes it from the return entering momentum. Equation (13) works in
de-drifted coordinates. The repo simulator already runs with zero drift but
draws its own scaled noise and fixes both initial momentum values to zero. This
experiment uses an isolated recurrence with explicit innovations and fixed,
configurable initial conditions. By default it starts with P₀ = M₀ = r₀ = 0 and
the Table 1 V₀. Section 6 gives no initialization recipe.

Section 6 specifies a fixed seed within each perturbation, relative step 0.01,
log derivatives, and reference temporal variance in Eq. (18). Figure 11 states
10,000 observations. Section 6 neither gives the seed nor specifies the
difference stencil, the burn-in length, or a finer simulation timestep.
The baseline uses Eq. (13), one common seed across assets, 10,000 observations,
zero burn-in, and forward differences for the stated perturbation
`theta[i] *= 1 + delta`. Each difference is divided by `log1p(delta)`.
The local PDF and publisher page list S1 Appendices and S2 Code. The publisher
page and PubMed Central mirror expose no attachment links, and the supplement
DOI endpoints did not resolve. The authors' arXiv Appendix B and vector figures
were available. Its source archive contains manuscript source and figures.

Four published β values are negative (CORN, WHEAT, NATGAS and JPBND).
Their sign stays fixed under perturbations. Coordinates are log(|θ|), which
coincide with log(θ) for positive parameters. The paper does not state how it
handled these four values. No rounded Table 1 coefficient is zero.

Eq. (18) has no factor of 1/2. For the reproduction, the normalized Jacobian is
`sqrt(2) * J / sqrt(T * var(y_ref))`. The robustness, observable and profile
analyses use the half-loss convention in the experiment request, with normalized
Jacobian `J / sqrt(T * var(y_ref))`. All variances use the population convention.
Figure 10 normalizes each asset spectrum by its own largest eigenvalue.
Figure 11 uses the arithmetic mean of the **raw** Hessians of the stock indices
before eigendecomposition. The same calculation is provided for all classes.

## Numerical analysis

Every seed generates two independent PCG64 streams. The same two innovation
arrays enter the reference trajectory, every perturbation and each directional
profile. The simulator applies the noise amplitudes to the standardized
innovations. Separate streams for price and value preserve the prefix of each
stream when the horizon changes. All four observables share the same state
trajectories and retained dates. Returns use the simulated price increment,
which equals the difference of adjacent recorded prices up to rounding.

Centered differences use multipliers `exp(±h)` and divide the observable
difference by `2h`. The tangent recurrence differentiates each simulator
update at the reference parameters and provides an independent local derivative
for measuring finite-difference error. Because the residual is zero at the
reference, its Hessian is the column Gram matrix of the normalized Jacobian.

Each Jacobian is QR-compressed and the resulting triangular factor goes into
the SVD. To pool seeds, the factors are stacked with weight `1/sqrt(R)`.
QR preserves the Gram matrix and singular values of this stack to numerical
precision. Class means for the paper use the same operation across assets,
with equal asset weights. Squared singular values give the eigenvalues.

The largest absolute coefficient of each eigenvector is oriented positive.
The reported angle of a singleton uses its absolute cosine. For near ties,
the adjacent ranks are compared as a subspace, merging ranks if the relative
adjacent eigenvalue gap is ≤ 15% in either spectrum. The CSV includes all
principal cosines and the largest principal angle. Cross-observable diagnostics
compare leading and trailing subspaces at every split and flag splits through
near ties or through a numerical null space.

The four relative ranks count eigenvalues strictly above `1e-2, 1e-4, 1e-6,
1e-8` times the largest eigenvalue. Participation is the square of the sum
divided by the sum of squares. Numerical rank uses the float64 singular-value
tolerance `eps * max(row_count, 6) * largest_singular_value`. Condition numbers
are infinite for rank-deficient cases with nonzero sensitivity and undefined
for a zero Hessian. The resolved condition uses the smallest resolved
eigenvalue. A constant reference with zero sensitivity gives an all-zero
Hessian. Zero variance with nonzero sensitivity raises an error. Plots mark
zero and unresolved modes with hollow triangles at a fixed display height.
The arrays preserve unmodified eigenvalues, including residual SVD roundoff.

The main robustness window retains 10,000 monthly observations after 1,000
burn-in steps. Linearizing the lagged monthly state in mispricing, momentum and
previous return gives local decay times of 8.15–50.52 months for the Table 1
vectors, from the spectral radius of the state transition. The burn-in spans
about 20 times the longest local decay time. The no-burn-in and doubled-length
windows use the same seeds and noise prefixes. These are transient checks for
mispricing and returns. Levels integrate the stochastic increments from the
fixed initial state, so their sensitivity still depends on the window.

The profiles use the stiffest, third and last modes of the mean mispricing
Hessian and the product-preserving β–γ direction. Each plotted objective is
the arithmetic seed mean using seed-specific reference variance. The
quadratic curves use the curvature of that same mean Hessian. At the origin
both objectives are exactly zero, which lies outside the logarithmic y-axis.

## Run and regenerate

Run from the repository root with Python, NumPy, Numba and Matplotlib 3.8+
available. The experiment uses the CPU and float64. Each simulation command
creates a new results directory. A custom JSON config overrides the corresponding
keys in [full.json](configs/full.json).

```powershell
python -m unittest discover -s experiments/sloppiness/tests -v
python -m experiments.sloppiness.run_experiment --config smoke --assets US SUGAR CORN --output experiments/sloppiness/results/smoke
python -m experiments.sloppiness.run_experiment --config full --output experiments/sloppiness/results/full
python -m experiments.sloppiness.plotting experiments/sloppiness/results/full
```

Independent runs accept `--only paper`, `--only robustness`, `--only observables`
or `--only profiles`. These can be combined in one command. Use `--assets` with
Table 1 symbols or omit it for all assets. Set `profile_assets` and
`profile_offsets` in the config to change the profiles. If none of the
configured profile assets is selected, the first selected asset is used and
the choice is logged. Add `--retain-jacobians` to save the normalized matrices.
Full-length Jacobians substantially increase disk usage. The smoke config
retains them for validation.

```powershell
python -m experiments.sloppiness.run_experiment --config smoke --only paper --assets US LCATTLE --output experiments/sloppiness/results/debug
python -m experiments.sloppiness.plotting experiments/sloppiness/results/full --output experiments/sloppiness/results/rendered
```

## Saved results

| File | Contents |
|---|---|
| `metadata.json` | Resolved config, model and timestep, parameter and state order, initial states, file index, runtime, versions and warnings |
| `paper_*.npz`, `baseline_*.npz`, `window_*.npz` | Seed IDs, variances, momentum diagnostics, seed and mean QR factors, Hessians, singular values, spectra, eigenvectors and rank metrics |
| `class_*.npz` | Raw class-mean Hessian, its spectrum and eigendirections, and contributing assets |
| `profiles_*.npz` | Directions, offsets, curvature, per-seed losses, mean objective and quadratic approximation |
| `spectral_summary.csv` | Absolute eigenvalues, resolved spans, rank thresholds, participation ratios, condition numbers and β–γ curvature/alignment by asset, method, window and observable |
| `differentiation_diagnostics.csv` | Eigenvalue ratios and alignment against tangent derivatives, the comparison step, the seed mean or the baseline window |
| `observable_alignment.csv` | Leading and trailing subspace comparisons and flags for shared spectral gaps |
| `paper_spectrum_comparison.csv`, `paper_index_mode_comparison.csv` | Ratios to published spectra, plus sign-aligned coefficients and absolute cosines for the stock-index modes |
| `figures/` | Figures 1–6 in vector PDF and 260-dpi PNG. The seed, step and observable plots show one representative asset per class. The numerical arrays cover all selected assets. |

Seed-level arrays are indexed `[seed, method, observable, ...]`, and mean
arrays are indexed `[method, observable, ...]`. The saved Jacobian's final
axes are `[retained time, parameter]`. Eigenvectors are columns in descending
eigenvalue order, except the Figure 2 bar chart follows Figure 11's increasing
order. The file names and array fields record the order explicitly.

The comparison data in `published_spectra.csv` were read from vector line
heights in the authors' Figure 10 and Appendix B Figure 18. The plotted height
of each rank was converted to log₁₀ units using the y-axis tick spacing and
the highest marker as zero. `published_index_modes.csv` uses Figure 11's bar
heights in axis units and its printed eigenvalue labels. These are published
plot estimates, with the printed eigenvalues rounded to three significant
figures. [Authors' vector figure source archive](https://arxiv.org/src/2505.07820v2)

## Full CPU results

The Eq. (13) reproduction spans **4.56–10.01 decades** across assets.
The published Appendix B curves span **4.36–9.90 decades**. Of the 135
non-leading normalized eigenvalues, 131 are within a factor of two of the
published values. The median absolute log₁₀ ratio is 0.054 decades. The four
values outside the factor-of-two band are LCATTLE ranks 3–6. Its rank-5 value
is 13.9 times the published value. Across 20 matching-length, no-burn-in runs
with centered differences, the corresponding ratios range from 12.5 to 15.2.
This discrepancy survives those changes to the derivative stencil and noise.

The stock-index mode cosines against Figure 11 are 0.964–1.000 at matching
ranks. With positive noise loading, the stiffest mode has coefficients
approximately `(-0.525, 0.216, 0.214, 0.007, 0.795, 0.013)`. The fifth is
dominated by α (absolute loading 0.962). The fourth is nearly pure σV and the
sixth increases one trend parameter while decreasing the other. In the
reproduction, σV is fourth for stock indices and currencies and fifth for
commodities and bonds. The paper describes σV as fourth outside currencies.

Absolute stock-index eigenvalues exceed the Figure 11 labels by factors of
7,859–31,133, depending on rank. For example, the leading eigenvalue is
2.866 versus 0.000128. An illustrative division by `2T` puts the ratios in
0.39–1.56, consistent with a large overall scale difference and residual
mode-dependent differences. Section 6 does not specify such a rescaling,
so the results preserve Eq. (18). The source of the scale discrepancy is
unresolved. Agreement is close for the normalized hierarchy and mode
composition, while the absolute eigenvalues and LCATTLE remain quantitatively
unreproduced. [Published Figures 10 and 11](https://doi.org/10.1371/journal.pone.0340409#sec014)

Across the 20-seed mean mispricing Hessians, the β–γ compensation direction
has absolute cosine at least **0.9997** with the last mode. Its curvature
ranges from `3.90e-10` to `1.25e-4` of the leading eigenvalue. For the US
index its curvature is `3.87e-6` in absolute units, while the true last-mode
eigenvalue is `1.09e-6`. The approximate symmetry is observable in the
nonlinear dynamics, and the linearized chartist test recovers exact
compensation to numerical precision.

At `h = 0.01`, the largest relative error in the smallest mean mispricing
eigenvalue versus the tangent result is 0.192%. It falls to 0.00192% at
`h = 0.001` and 0.0000192% at `h = 0.0001`. Seed variability is larger.
Individual smallest eigenvalues are 0.59–1.76 times the associated mean-Hessian
eigenvalues, while the last-mode cosine against the mean stays above 0.99998.
Dropping burn-in or doubling length changes the smallest mean mispricing
eigenvalues by at most 3.6% over the tested windows. For US profiles at
`|a| = 0.001` the local quadratic agrees within 0.14% for all four directions.
At `|a| = 0.3` the true loss is 0.67–1.77 times the quadratic.

| Observable | Resolved span, decades | Median participation ratio | Effective rank at 10⁻² | Median λ₁ |
|---|---:|---:|---:|---:|
| Mispricing | 4.53–9.95 | 1.56 | 2–5 | 1.41 |
| Returns | 4.63–10.18 | 1.15 | 1–4 | 1.00 |
| Log-price | 5.56–11.55 | 1.42 | 1–4 | 3.43 |
| Log-value | 0 (rank one) | 1.00 | 1 | 6.07 |

The stiffest log-price mode nearly coincides with the value-noise direction
(cosine at least 0.9992 against log-value), and is nearly orthogonal to the
leading mispricing mode (cosines 0.003–0.039). The leading mispricing and
return modes have a median cosine of 0.810. The last mispricing, returns and
log-price modes agree with pairwise cosines above 0.99999. Doubling the horizon changes
the leading price eigenvalue by factors of 0.66–1.07 and the unique value
eigenvalue by 0.64. The exact value derivative is the cumulative value
innovation scaled by σV. Its other five Jacobian columns are identically
zero. The nonzero normalized eigenvalue can vary with the window because
the mean-square path displacement from V₀ and the variance around the
temporal mean are different quantities.

## Interpretation limits

The experiment measures local sensitivity of simulated trajectories under
common shocks. The Hessian describes how the specified simulated observable
moves near the reference path when each parameter is perturbed. Statistical
identification from observed prices is a different inverse problem with
latent states and unobserved shocks. These Hessians are trajectory-loss
curvatures. In particular, level-based spectra condition on the chosen
horizon, initialization and noise realizations.
