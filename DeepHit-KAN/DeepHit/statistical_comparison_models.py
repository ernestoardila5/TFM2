from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon


OUT = Path("METABRIC") / "statistical_comparison_FINAL"
OUT.mkdir(parents=True, exist_ok=True)

# ======================================================================
# Existing OUTER-TEST results.
# Rows correspond to the same ordered outer splits:
# 1234, 1235, 1236, 1237, 1238.
#
# IMPORTANT:
# These tests are meaningful only if all values were computed:
#   1) on exactly the same outer test splits, and
#   2) with the same performance metric.
# ======================================================================
SPLIT_SEEDS = [1234, 1235, 1236, 1237, 1238]

SCORES = {
    "Cox": [
        0.653504,
        0.663051,
        0.621724,
        0.602036,
        0.646973,
    ],
    "DeepSurv": [
        0.665187,
        0.672948,
        0.635462,
        0.619783,
        0.650656,
    ],
    "DeepHit-MLP": [
        0.684975,
        0.675684,
        0.691543,
        0.665998,
        0.680167,
    ],
    "DeepHit-KAN1L": [
        0.692413,
        0.662401,
        0.685251,
        0.640194,
        0.704126,
    ],
    "DeepHit-KANmulti": [
        0.655029,
        0.651762,
        0.678107,
        0.627738,
        0.644584,
    ],
}


def holm_adjust(pvalues):
    """
    Holm step-down adjusted p-values.
    Returns adjusted p-values in the original order.
    """
    pvalues = np.asarray(pvalues, dtype=float)
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(m, dtype=float)

    running_max = 0.0
    for rank, idx in enumerate(order):
        candidate = (m - rank) * pvalues[idx]
        running_max = max(running_max, candidate)
        adjusted[idx] = min(1.0, running_max)

    return adjusted


def main():
    df = pd.DataFrame({"outer_split_seed": SPLIT_SEEDS, **SCORES})

    # ----------------------------------------------------------
    # Sanity checks
    # ----------------------------------------------------------
    model_names = list(SCORES.keys())
    n = len(df)
    k = len(model_names)

    if n != 5:
        raise RuntimeError(f"Expected 5 paired outer splits, found {n}.")

    if df[model_names].isna().any().any():
        raise RuntimeError("Missing values detected.")

    # ----------------------------------------------------------
    # Descriptive statistics
    # ----------------------------------------------------------
    summary_rows = []

    # Higher Ctd = better, so rank 1 = best.
    rank_matrix = np.vstack([
        rankdata(-row, method="average")
        for row in df[model_names].to_numpy()
    ])

    for j, model in enumerate(model_names):
        x = df[model].to_numpy(dtype=float)
        summary_rows.append({
            "model": model,
            "n": len(x),
            "mean": np.mean(x),
            "sd_sample": np.std(x, ddof=1),
            "median": np.median(x),
            "min": np.min(x),
            "max": np.max(x),
            "mean_rank": np.mean(rank_matrix[:, j]),
            "wins_rank1": int(np.sum(rank_matrix[:, j] == 1.0)),
        })

    summary = pd.DataFrame(summary_rows).sort_values(
        ["mean_rank", "mean"],
        ascending=[True, False]
    )

    # ----------------------------------------------------------
    # Friedman global test
    # ----------------------------------------------------------
    friedman = friedmanchisquare(
        *[df[m].to_numpy(dtype=float) for m in model_names]
    )

    chi2 = float(friedman.statistic)
    p_friedman = float(friedman.pvalue)

    # Kendall's W as effect-size-like agreement measure
    kendall_w = chi2 / (n * (k - 1))

    friedman_df = pd.DataFrame([{
        "n_blocks": n,
        "n_models": k,
        "friedman_chi2": chi2,
        "df": k - 1,
        "p_value": p_friedman,
        "kendall_W": kendall_w,
        "warning": (
            "Exploratory only: n=5 is too small for reliable chi-square "
            "approximation; repeated holdout splits are also not fully "
            "independent blocks."
        ),
    }])

    # ----------------------------------------------------------
    # Exact paired Wilcoxon for every model pair
    # ----------------------------------------------------------
    pair_rows = []

    for a, b in combinations(model_names, 2):
        xa = df[a].to_numpy(dtype=float)
        xb = df[b].to_numpy(dtype=float)
        diff = xa - xb

        stat, p = wilcoxon(
            xa,
            xb,
            alternative="two-sided",
            zero_method="wilcox",
            method="exact",
        )

        pair_rows.append({
            "model_A": a,
            "model_B": b,
            "W": float(stat),
            "p_raw": float(p),
            "mean_A_minus_B": float(np.mean(diff)),
            "median_A_minus_B": float(np.median(diff)),
            "A_wins": int(np.sum(diff > 0)),
            "B_wins": int(np.sum(diff < 0)),
            "ties": int(np.sum(diff == 0)),
        })

    pairs = pd.DataFrame(pair_rows)
    pairs["p_holm"] = holm_adjust(pairs["p_raw"].to_numpy())
    pairs["significant_raw_0.05"] = pairs["p_raw"] < 0.05
    pairs["significant_holm_0.05"] = pairs["p_holm"] < 0.05

    # ----------------------------------------------------------
    # Special row: main comparison MLP vs KAN1L
    # ----------------------------------------------------------
    main_pair = pairs[
        (
            (pairs["model_A"] == "DeepHit-MLP")
            & (pairs["model_B"] == "DeepHit-KAN1L")
        )
        | (
            (pairs["model_A"] == "DeepHit-KAN1L")
            & (pairs["model_B"] == "DeepHit-MLP")
        )
    ].copy()

    # ----------------------------------------------------------
    # Save files
    # ----------------------------------------------------------
    scores_path = OUT / "paired_outer_scores.csv"
    summary_path = OUT / "model_summary.csv"
    friedman_path = OUT / "friedman_result.csv"
    pairs_path = OUT / "wilcoxon_holm_all_pairs.csv"
    main_pair_path = OUT / "wilcoxon_MLP_vs_KAN1L.csv"
    txt_path = OUT / "statistical_summary.txt"

    df.to_csv(scores_path, index=False)
    summary.to_csv(summary_path, index=False)
    friedman_df.to_csv(friedman_path, index=False)
    pairs.to_csv(pairs_path, index=False)
    main_pair.to_csv(main_pair_path, index=False)

    with txt_path.open("w", encoding="utf-8") as f:
        f.write("STATISTICAL COMPARISON OF SURVIVAL MODELS\n")
        f.write("=" * 78 + "\n\n")

        f.write("PAIRED DESIGN\n")
        f.write("-" * 78 + "\n")
        f.write(
            "Five model families are compared across the same five ordered "
            "outer splits (seeds 1234-1238).\n"
        )
        f.write(
            "Higher concordance is better. Rank 1 denotes the best model "
            "within each outer split.\n\n"
        )

        f.write("DESCRIPTIVE RESULTS\n")
        f.write("-" * 78 + "\n")
        f.write(
            summary.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )
        f.write("\n\n")

        f.write("FRIEDMAN GLOBAL TEST\n")
        f.write("-" * 78 + "\n")
        f.write(
            f"chi2={chi2:.6f}, df={k-1}, p={p_friedman:.6f}, "
            f"Kendall_W={kendall_w:.6f}\n"
        )
        f.write(
            "IMPORTANT: treat this p-value as exploratory. With only five "
            "blocks the asymptotic chi-square approximation is weak, and "
            "repeated holdout splits from one dataset overlap.\n\n"
        )

        f.write("PAIRWISE EXACT WILCOXON + HOLM\n")
        f.write("-" * 78 + "\n")
        f.write(
            pairs.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )
        f.write("\n\n")

        f.write("MAIN COMPARISON: DEEPHIT-MLP vs DEEPHIT-KAN1L\n")
        f.write("-" * 78 + "\n")
        f.write(
            main_pair.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )
        f.write("\n\n")

        f.write("STATISTICAL LIMITATION WITH n=5\n")
        f.write("-" * 78 + "\n")
        f.write(
            "For a two-sided exact Wilcoxon signed-rank test with n=5 "
            "non-zero paired differences, the smallest attainable p-value "
            "is 0.0625. Therefore, pairwise p<0.05 is impossible with only "
            "five paired observations, even if one model wins all five "
            "splits.\n"
        )
        f.write(
            "Consequently, a non-significant Wilcoxon result here must not "
            "be interpreted as evidence that two models are equivalent.\n"
        )

    # ----------------------------------------------------------
    # Terminal output
    # ----------------------------------------------------------
    print("=" * 90)
    print("STATISTICAL COMPARISON COMPLETED")
    print("=" * 90)
    print("\nMODEL SUMMARY")
    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nFRIEDMAN")
    print(
        f"chi2={chi2:.6f} | df={k-1} | "
        f"p={p_friedman:.6f} | Kendall W={kendall_w:.6f}"
    )

    print("\nMAIN PAIR: DeepHit-MLP vs DeepHit-KAN1L")
    print(
        main_pair.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nWARNING")
    print(
        "n=5: exact two-sided Wilcoxon cannot reach p<0.05; "
        "minimum possible p is 0.0625."
    )
    print(
        "Friedman p-value is exploratory because n=5 is small "
        "and repeated holdout splits overlap."
    )

    print("\nFiles created:")
    for p in [
        scores_path,
        summary_path,
        friedman_path,
        pairs_path,
        main_pair_path,
        txt_path,
    ]:
        print(" -", p)


if __name__ == "__main__":
    main()
