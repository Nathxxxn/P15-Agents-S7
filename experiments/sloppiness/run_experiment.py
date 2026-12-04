"""Run independent experiments and save results for the plotting CLI."""

import argparse
import csv
import json
import platform
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numba
import numpy as np

from .parameter_sets import CLASSES, PARAMETERS, load_assets
from .sensitivity import (COMPENSATION, PROFILE_NAMES, directional_profiles,
                          finite_difference, normalized_jacobians, reference_variances)
from .simulator import OBSERVABLES, STATE_NAMES, innovations, observables, paths
from .spectral_analysis import (RANK_THRESHOLDS, edge_comparison, mean_factor,
                                mode_comparison, reduce_rows, spectrum)

HERE = Path(__file__).parent
EXPERIMENTS = ("paper", "robustness", "observables", "profiles")


def configuration(path):
    base = json.loads((HERE / "configs" / "full.json").read_text(encoding="utf-8"))
    if path:
        candidate = HERE / "configs" / f"{path}.json"
        source = candidate if path in ("full", "smoke") else Path(path)
        overrides = json.loads(source.read_text(encoding="utf-8"))
        for key, value in overrides.items():
            if key not in base:
                raise ValueError(f"Unknown configuration key: {key}")
            if isinstance(base[key], dict):
                if value.keys() - base[key].keys():
                    raise ValueError(f"Unknown settings in {key}: {value.keys() - base[key].keys()}")
                base[key].update(value)
            else:
                base[key] = value
    paper, analysis = base["paper"], base["analysis"]
    for window in (paper, analysis, *analysis["windows"]):
        if (type(window["retained_steps"]) is not int or window["retained_steps"] < 6
                or type(window["burn_in"]) is not int or window["burn_in"] < 0):
            raise ValueError("Each window needs at least six retained steps and a nonnegative burn-in")
    names = [window["name"] for window in analysis["windows"]]
    if (len(set(names)) != len(names) or "baseline" in names
            or any(not name.isascii() or not name.replace("_", "").isalnum() for name in names)):
        raise ValueError("Window names must be distinct alphanumeric names with optional underscores")
    steps = np.array(analysis["steps"], dtype=np.float64)
    if (not np.all(np.isfinite(steps)) or np.any(steps <= 0) or len(set(steps)) != len(steps)
            or analysis["comparison_step"] not in steps):
        raise ValueError("Use distinct positive finite-difference steps including comparison_step")
    if not np.isfinite(paper["delta"]) or paper["delta"] <= 0:
        raise ValueError("The paper's relative perturbation must be positive and finite")
    if not 0 < analysis["relative_gap"] < 1:
        raise ValueError("relative_gap must lie in (0, 1)")
    for value, minimum in ((paper["seed"], 0), (analysis["seed_start"], 0),
                           (analysis["seed_count"], 1)):
        if type(value) is not int or value < minimum:
            raise ValueError("Seeds must be nonnegative integers and seed_count must be positive")
    offsets = np.array(base["profile_offsets"], dtype=np.float64)
    if (not np.all(np.isfinite(offsets)) or len(offsets) < 3 or 0 not in offsets
            or np.any(np.diff(offsets) <= 0) or not np.array_equal(offsets, -offsets[::-1])):
        raise ValueError("Profile offsets must form an increasing symmetric grid containing zero")
    return base


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def initial_state(asset, config):
    values = config["initial"]
    state = np.array([
        asset.table_v0 if name == "value" and values[name] == "table1" else values[name]
        for name in STATE_NAMES
    ], dtype=np.float64)
    if not np.all(np.isfinite(state)):
        raise ValueError("Initial state must be finite")
    return state


def estimate(asset, initial, window, seeds, methods, observable_names, loss_factor, retain):
    """Return seed-level and averaged spectra with axes (method, observable, ...)."""
    started = perf_counter()
    steps, burn_in = window["retained_steps"], window["burn_in"]
    indices = [OBSERVABLES.index(name) for name in observable_names]
    variances, seed_results, seed_diagnostics, jacobians = [], [], [], []
    for seed in seeds:
        noise = innovations(seed, steps + burn_in)
        state = paths(asset.theta, noise, initial)
        reference = observables(state, burn_in)
        if not np.all(np.isfinite(reference)):
            raise ValueError(f"Non-finite reference trajectory for {asset.symbol}, seed {seed}")
        variance = reference_variances(reference)[indices]
        variances.append(variance)
        per_method, per_method_jacobians = [], []
        for method, step in methods:
            try:
                derivative = finite_difference(asset.theta, noise, initial, burn_in, reference,
                                               step, method)[indices]
                jacobian = normalized_jacobians(derivative, variance, loss_factor)
            except ValueError as error:
                raise ValueError(f"{asset.symbol}, seed {seed}, {method} {step}: {error}") from error
            per_method.append([spectrum(reduce_rows(matrix), steps) for matrix in jacobian])
            if retain:
                per_method_jacobians.append(jacobian)
        seed_results.append(per_method)
        seed_diagnostics.append([np.max(np.abs(asset.theta[2] * state[burn_in + 1:, 2])),
                                 np.sqrt(np.mean(np.square(asset.theta[2] * state[burn_in + 1:, 2])))])
        if retain:
            jacobians.append(per_method_jacobians)
    quantities = seed_results[0][0][0].keys()
    individual = {
        key: np.array([[[record[key] for record in group] for group in seed]
                       for seed in seed_results])
        for key in quantities
    }
    mean_results = [
        [spectrum(mean_factor(individual["factor"][:, mi, oi]), len(seeds) * steps)
         for oi in range(len(indices))]
        for mi in range(len(methods))
    ]
    averaged = {key: np.array([[item[key] for item in group] for group in mean_results])
                for key in quantities}
    np.testing.assert_allclose(averaged["hessian"], individual["hessian"].mean(axis=0),
                               rtol=2e-8, atol=1e-14)
    return {
        "parameters": np.array(PARAMETERS),
        "theta": asset.theta,
        "initial_state": initial,
        "seeds": np.array(seeds),
        "methods": np.array([method for method, _ in methods]),
        "steps": np.array([step for _, step in methods]),
        "observables": np.array(observable_names),
        "reference_variance": np.array(variances),
        "gamma_momentum_max_rms": np.array(seed_diagnostics),
        "retained_steps": steps,
        "burn_in": burn_in,
        "loss_factor": loss_factor,
        "runtime_seconds": perf_counter() - started,
        **{f"seed_{key}": value for key, value in individual.items()},
        **{f"mean_{key}": value for key, value in averaged.items()},
        **({"normalized_jacobians": np.array(jacobians)} if retain else {}),
    }, mean_results, seed_results


def summary_rows(base, spec):
    curvature = COMPENSATION @ spec["hessian"] @ COMPENSATION
    eigenvalues = spec["eigenvalues"]
    rank = spec["numerical_rank"]
    span = -np.log10(spec["normalized_eigenvalues"][rank - 1]) if rank else np.nan
    return {
        **base, "lambda_max": eigenvalues[0], "lambda_min": eigenvalues[-1],
        "resolved_span_decades": span, "numerical_rank": rank,
        "participation_ratio": spec["participation"], "condition": spec["condition"],
        "resolved_condition": spec["resolved_condition"],
        "beta_gamma_curvature": curvature,
        "relative_beta_gamma_curvature": curvature / eigenvalues[0] if rank else np.nan,
        "beta_gamma_sloppiest_abs_cosine": abs(COMPENSATION @ spec["eigenvectors"][:, -1])
        if rank == len(eigenvalues) else np.nan,
        **{f"rank_{threshold:.0e}": count for threshold, count in
           zip(RANK_THRESHOLDS, spec["relative_ranks"])},
        **{f"lambda_{index + 1}": value for index, value in enumerate(eigenvalues)},
    }


def compare_modes(base, left, right, gap):
    ratios = np.divide(left["eigenvalues"], right["eigenvalues"],
                       out=np.full_like(left["eigenvalues"], np.nan), where=right["eigenvalues"] > 0)
    for match in mode_comparison(left, right, gap):
        group_ratios = ratios[match["first_rank"] - 1:match["last_rank"]]
        yield {**base, **match, "min_eigenvalue_ratio": min(group_ratios),
               "max_eigenvalue_ratio": max(group_ratios)}


def published_comparisons(output, paper_estimators, class_estimates):
    rows = []
    with (HERE / "published_spectra.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["asset"] in paper_estimators:
                rank = int(row["rank"])
                published = float(row["normalized_eigenvalue"])
                simulated = paper_estimators[row["asset"]]["normalized_eigenvalues"][rank - 1]
                rows.append({**row, "simulated_normalized_eigenvalue": simulated,
                             "log10_simulated_over_published": np.log10(simulated / published)
                             if simulated > 0 else -np.inf})
    write_csv(output / "paper_spectrum_comparison.csv", rows)
    if "Stock indices" in class_estimates:
        estimate, symbols = class_estimates["Stock indices"]
        rows = []
        with (HERE / "published_index_modes.csv").open(newline="", encoding="utf-8") as file:
            published = list(csv.DictReader(file))
        for index, row in enumerate(published):
            vector = np.array([float(row[param]) for param in PARAMETERS])
            simulated = estimate["eigenvectors"][:, index]
            dot = vector @ simulated
            eigenvalue = estimate["eigenvalues"][index]
            label = float(row["labeled_eigenvalue"])
            rows.append({"rank": index + 1, "assets": " ".join(symbols),
                         "published_eigenvalue": label, "simulated_eigenvalue": eigenvalue,
                         "absolute_eigenvalue_ratio": eigenvalue / label,
                         "normalized_eigenvalue_ratio": estimate["normalized_eigenvalues"][index]
                         / (label / float(published[0]["labeled_eigenvalue"])),
                         "absolute_cosine": abs(dot) / np.linalg.norm(vector),
                         **{f"published_{param}": coefficient
                            for param, coefficient in zip(PARAMETERS, vector)},
                         **{f"simulated_{param}": coefficient * np.copysign(1, dot)
                            for param, coefficient in zip(PARAMETERS, simulated)}})
        write_csv(output / "paper_index_mode_comparison.csv", rows)


def run(output, config, assets, experiments):
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    paper, analysis = config["paper"], config["analysis"]
    seeds = list(range(analysis["seed_start"], analysis["seed_start"] + analysis["seed_count"]))
    compare_step = analysis["comparison_step"]
    gap = analysis["relative_gap"]
    entries, warnings, summaries, diagnostics, alignments = [], [], [], [], []
    paper_estimators, class_estimates = {}, {}
    profile_assets = set(config["profile_assets"]) & {asset.symbol for asset in assets}
    if "profiles" in experiments and not profile_assets:
        profile_assets = {assets[0].symbol}
        warnings.append(f"Profile generated for {assets[0].symbol}, first selected asset.")

    def save(kind, name, payload, **labels):
        filename = f"{kind}_{name}.npz"
        np.savez_compressed(output / filename, **payload)
        entries.append({"kind": kind, "file": filename, **labels})

    for asset in assets:
        print(f"Running {asset.symbol} ({asset.asset_class})", flush=True)
        initial = initial_state(asset, config)
        labels = {"asset": asset.symbol, "asset_class": asset.asset_class}
        if asset.theta[1] < 0:
            warnings.append(f"{asset.symbol} uses signed log coordinates for negative beta.")
        if "paper" in experiments:
            payload, average, _ = estimate(asset, initial, paper, [paper["seed"]],
                                           [("forward", paper["delta"])], ("mispricing",),
                                           1.0, config["retain_jacobians"])
            paper_estimators[asset.symbol] = average[0][0]
            save("paper", asset.symbol, payload, **labels)
            summaries.append(summary_rows({**labels, "window": "paper", "method": "forward",
                                            "step": paper["delta"], "observable": "mispricing"},
                                           average[0][0]))

        robust = "robustness" in experiments
        compare = "observables" in experiments
        profiles = "profiles" in experiments and asset.symbol in profile_assets
        if not (robust or compare or profiles):
            continue
        observable_names = OBSERVABLES if compare else ("mispricing",)
        methods = [("centered", step) for step in (analysis["steps"] if robust else [compare_step])]
        central_index = methods.index(("centered", compare_step))
        if robust:
            methods.append(("tangent", 0.0))
        payload, average, individual = estimate(asset, initial, analysis, seeds, methods,
                                                observable_names, 0.5, config["retain_jacobians"])
        save("baseline", asset.symbol, payload, **labels)
        index_center = average[central_index]
        baseline = {**labels, "window": "baseline"}
        for mi, (method, step) in enumerate(methods):
            for oi, name in enumerate(observable_names):
                spec = average[mi][oi]
                base = {**baseline, "method": method, "step": step, "observable": name}
                summaries.append(summary_rows(base, spec))
                if spec["numerical_rank"] == 0:
                    warnings.append(f"{asset.symbol} {name} has no resolved sensitivity ({method}, {step}).")
                if robust:
                    if method == "centered":
                        diagnostics.extend(compare_modes(
                            {**base, "comparison": "tangent", "seed": ""},
                            spec, average[-1][oi], gap))
                    if method == "centered" and mi != central_index:
                        diagnostics.extend(compare_modes(
                            {**base, "comparison": "comparison_step", "seed": ""},
                            spec, index_center[oi], gap))
        if robust:
            for seed, record in zip(seeds, individual):
                for oi, name in enumerate(observable_names):
                    diagnostics.extend(compare_modes(
                        {**baseline, "method": "centered", "step": compare_step,
                         "observable": name, "comparison": "seed_to_mean", "seed": seed},
                        record[central_index][oi], index_center[oi], gap))
        if compare:
            for left, right in combinations(range(len(OBSERVABLES)), 2):
                alignments.extend({
                    **labels, "left": OBSERVABLES[left], "right": OBSERVABLES[right], **row,
                } for row in edge_comparison(index_center[left], index_center[right], gap))
        if robust or compare:
            for window in analysis["windows"]:
                name = window["name"]
                extra, results, _ = estimate(asset, initial, window, seeds,
                                             [("centered", compare_step)], observable_names, 0.5,
                                             config["retain_jacobians"])
                save("window", f"{name}_{asset.symbol}", extra, window=name, **labels)
                for oi, observable in enumerate(observable_names):
                    base = {**labels, "window": name, "method": "centered",
                            "step": compare_step, "observable": observable}
                    summaries.append(summary_rows(base, results[0][oi]))
                    diagnostics.extend(compare_modes({**base, "comparison": "baseline_window",
                                                       "seed": ""}, results[0][oi], index_center[oi], gap))
        if profiles:
            profile_started = perf_counter()
            noise = [innovations(seed, analysis["retained_steps"] + analysis["burn_in"])
                     for seed in seeds]
            spec = index_center[0]
            profile = directional_profiles(asset.theta, noise, initial, analysis["burn_in"],
                                           config["profile_offsets"], spec["eigenvectors"],
                                           spec["hessian"])
            save("profiles", asset.symbol, {**profile, "seeds": seeds,
                 "names": np.array(PROFILE_NAMES), "source_step": compare_step,
                 "runtime_seconds": perf_counter() - profile_started}, **labels)

    for asset_class in CLASSES:
        symbols = [asset.symbol for asset in assets
                   if asset.asset_class == asset_class and asset.symbol in paper_estimators]
        if not symbols:
            continue
        factors = [paper_estimators[symbol]["factor"] for symbol in symbols]
        group = spectrum(mean_factor(factors), len(symbols) * paper["retained_steps"])
        class_estimates[asset_class] = group, symbols
        save("class", asset_class.lower().replace(" ", "_"),
             {**group, "assets": np.array(symbols), "parameters": np.array(PARAMETERS)},
             asset_class=asset_class, assets=symbols)
        summaries.append(summary_rows({"asset": "(class mean)", "asset_class": asset_class,
                                        "window": "paper", "method": "forward",
                                        "step": paper["delta"], "observable": "mispricing"}, group))
    published_comparisons(output, paper_estimators, class_estimates)
    write_csv(output / "spectral_summary.csv", summaries)
    write_csv(output / "differentiation_diagnostics.csv", diagnostics)
    write_csv(output / "observable_alignment.csv", alignments)
    metadata = {
        "schema_version": 1, "experiments": experiments, "config": config,
        "model": "Kurth et al. Eq. (13), linear fundamentalists and one chartist timescale",
        "discretization": "One-month discrete step with lagged de-drifted price return in momentum",
        "dt_months": 1.0, "fixed_drift": 0.0, "dtype": "float64", "hardware": "CPU",
        "rng": "NumPy PCG64, two SeedSequence children per seed",
        "sign_convention": "The largest absolute coefficient of an eigenvector is positive",
        "parameter_order": PARAMETERS, "state_order": STATE_NAMES,
        "relative_rank_thresholds": RANK_THRESHOLDS.tolist(),
        "assets": [{"asset": asset.symbol, "asset_class": asset.asset_class,
                    "reference_parameters": asset.theta.tolist(), "table1_v0": asset.table_v0,
                    "initial_state": initial_state(asset, config).tolist()} for asset in assets],
        "warnings": warnings, "files": entries, "runtime_seconds": perf_counter() - started,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "numba": numba.__version__},
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(entries)} numerical artifacts to {output} ({metadata['runtime_seconds']:.1f} s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="full", help="full, smoke, or a JSON override path")
    parser.add_argument("--only", nargs="+", choices=EXPERIMENTS, default=EXPERIMENTS)
    parser.add_argument("--assets", nargs="+", help="Table 1 symbols, e.g. US SUGAR CORN")
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    parser.add_argument("--retain-jacobians", action="store_true")
    args = parser.parse_args()
    config = configuration(args.config)
    if args.retain_jacobians:
        config["retain_jacobians"] = True
    run(args.output, config, load_assets(args.assets), list(dict.fromkeys(args.only)))


if __name__ == "__main__":
    main()
