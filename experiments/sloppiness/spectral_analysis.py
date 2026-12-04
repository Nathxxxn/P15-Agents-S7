"""SVDs and sign-invariant comparisons of sensitivity modes."""

import numpy as np

RANK_THRESHOLDS = np.array([1e-2, 1e-4, 1e-6, 1e-8], dtype=np.float64)


def reduce_rows(jacobian):
    """Keep the triangular QR factor, which preserves the column Gram matrix."""
    return np.linalg.qr(jacobian, mode="r")


def mean_factor(factors):
    """QR-compress the vertical stack divided by sqrt(number of realizations)."""
    return reduce_rows(np.concatenate(factors, axis=0) / np.sqrt(len(factors)))


def spectrum(factor, row_count):
    _, singular, vh = np.linalg.svd(factor, full_matrices=False)
    vectors = vh.T.copy()
    pivots = np.abs(vectors).argmax(axis=0)
    vectors *= np.sign(vectors[pivots, np.arange(vectors.shape[1])])
    eigenvalues = np.square(singular)
    hessian = factor.T @ factor
    if singular[0] == 0:
        normalized = np.zeros_like(eigenvalues)
        numerical_rank, condition, resolved_condition, participation = 0, np.nan, np.nan, 0.0
    else:
        normalized = eigenvalues / eigenvalues[0]
        tolerance = np.finfo(np.float64).eps * max(row_count, factor.shape[1]) * singular[0]
        numerical_rank = np.count_nonzero(singular > tolerance)
        resolved_condition = float(singular[0] / singular[numerical_rank - 1]) ** 2
        condition = resolved_condition if numerical_rank == factor.shape[1] else np.inf
        participation = normalized.sum() ** 2 / (normalized @ normalized)
    return {
        "factor": factor,
        "hessian": hessian,
        "singular_values": singular,
        "eigenvalues": eigenvalues,
        "normalized_eigenvalues": normalized,
        "eigenvectors": vectors,
        "relative_ranks": (normalized[:, None] > RANK_THRESHOLDS).sum(axis=0),
        "numerical_rank": numerical_rank,
        "condition": condition,
        "resolved_condition": resolved_condition,
        "participation": participation,
    }


def principal_cosines(left, right):
    return np.clip(np.linalg.svd(left.T @ right, compute_uv=False), 0, 1)


def separated(values, numerical_rank, relative_gap):
    gaps = values[:-1] - values[1:]
    return ((gaps > relative_gap * values[:-1])
            & (np.arange(1, len(values)) <= numerical_rank))


def mode_comparison(left, right, relative_gap):
    """Merge bins whenever either spectrum has a near tie at a boundary."""
    left_values = left["eigenvalues"]
    right_values = right["eigenvalues"]
    boundaries = separated(left_values, left["numerical_rank"], relative_gap)
    boundaries &= separated(right_values, right["numerical_rank"], relative_gap)
    for group in np.split(np.arange(len(left_values)), np.flatnonzero(boundaries) + 1):
        modes = slice(group[0], group[-1] + 1)
        cosines = principal_cosines(left["eigenvectors"][:, modes],
                                    right["eigenvectors"][:, modes])
        yield {
            "first_rank": group[0] + 1,
            "last_rank": group[-1] + 1,
            "min_cosine": cosines.min(),
            "max_angle_deg": np.degrees(np.arccos(cosines.min())),
            "all_cosines": " ".join(f"{value:.12g}" for value in cosines),
            "contains_unresolved_modes": group[-1] >= min(left["numerical_rank"],
                                                         right["numerical_rank"]),
        }


def edge_comparison(left, right, relative_gap):
    """Compare stiff and sloppy subspaces at every shared spectral gap."""
    left_values, right_values = left["eigenvalues"], right["eigenvalues"]
    left_gaps = separated(left_values, left["numerical_rank"], relative_gap)
    right_gaps = separated(right_values, right["numerical_rank"], relative_gap)
    for split in range(1, len(left_values)):
        for edge, modes in (("stiff", slice(0, split)), ("sloppy", slice(split, None))):
            cosines = principal_cosines(left["eigenvectors"][:, modes],
                                        right["eigenvectors"][:, modes])
            yield {
                "edge": edge,
                "dimension": len(cosines),
                "split_after_rank": split,
                "shared_gap": bool(left_gaps[split - 1] and right_gaps[split - 1]),
                "min_cosine": cosines.min(),
                "max_angle_deg": np.degrees(np.arccos(cosines.min())),
                "all_cosines": " ".join(f"{value:.12g}" for value in cosines),
            }
