from pathlib import Path
import numpy as np
import pandas as pd

from audit_global_continuity_outer2 import audit_outer


OUTERS = [0, 1, 2, 3, 4]
OUTDIR = Path("KAN1L_continuity_k1_vs_k3_winners")


def main():
    OUTDIR.mkdir(exist_ok=True)

    all_details = []
    all_layers = []
    all_globals = []

    print("\n" + "=" * 122)
    print("CONTINUITY COMPARISON ACROSS ALL FIVE KAN1L WINNERS")
    print("=" * 122)
    print(
        "This audits all active KAN edges for Outer 0..4 and compares "
        "the continuity actually observed for the winning spline degrees."
    )
    print(
        "For SIMPLE knots, theory predicts degree k -> C^(k-1). "
        "Repeated knots are handled separately using C^(k-m), "
        "where m is knot multiplicity."
    )

    for outer in OUTERS:
        print("\n" + "#" * 122)
        print(f"AUDITING OUTER {outer}")
        print("#" * 122)

        detail, layer_summary, global_summary = audit_outer(
            outer=outer,
            outdir=OUTDIR / f"outer_{outer}",
            verbose=False,
        )

        all_details.append(detail)
        all_layers.append(layer_summary)
        all_globals.append(global_summary)

        degrees = sorted(
            layer_summary["degree_k"].unique().tolist()
        )

        print(
            f"Degrees present: {degrees} | "
            f"active edges: {int(layer_summary['active_edges'].sum())} | "
            f"edge-knot pairs: {len(detail)} | "
            f"violations: {int(np.sum(~detail['expected_continuity_pass'])) if len(detail) else 0}"
        )

        for k in degrees:
            simple = detail[
                (detail["degree_k"] == k)
                & (detail["knot_multiplicity"] == 1)
            ]

            print(
                f"  k={k}: simple pairs={len(simple)}"
            )

            if len(simple):
                for r in range(k):
                    print(
                        f"       max |jump d{r}| = "
                        f"{simple[f'abs_jump_d{r}'].max():.12e}"
                    )

                frac = np.mean(
                    simple[f"abs_jump_d{k}"].to_numpy()
                    >
                    simple[f"tol_d{k}"].to_numpy()
                )
                print(
                    f"       max |jump d{k}| = "
                    f"{simple[f'abs_jump_d{k}'].max():.12e}"
                )
                print(
                    f"       fraction with non-zero jump d{k} = "
                    f"{frac:.6f}"
                )

    detail_all = pd.concat(
        all_details, ignore_index=True
    )
    layer_all = pd.concat(
        all_layers, ignore_index=True
    )
    global_all = pd.concat(
        all_globals, ignore_index=True
    )

    detail_all.to_csv(
        OUTDIR / "all_winners_continuity_edge_knot_detail.csv",
        index=False,
    )
    layer_all.to_csv(
        OUTDIR / "all_winners_continuity_layer_summary.csv",
        index=False,
    )
    global_all.to_csv(
        OUTDIR / "all_winners_continuity_global_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Clean comparison using SIMPLE knots only.
    # --------------------------------------------------------
    comparison_rows = []

    for (outer, k), sub in detail_all[
        detail_all["knot_multiplicity"] == 1
    ].groupby(["outer", "degree_k"]):
        k = int(k)

        row = {
            "outer": int(outer),
            "degree_k": k,
            "simple_edge_knot_pairs": int(len(sub)),
            "continuity_expected": f"C^{k-1}",
            "violations_of_expected_continuity": int(
                np.sum(~sub["expected_continuity_pass"])
            ),
        }

        for r in range(k):
            row[f"max_abs_jump_required_d{r}"] = float(
                sub[f"abs_jump_d{r}"].max()
            )

        row[f"max_abs_jump_first_not_required_d{k}"] = float(
            sub[f"abs_jump_d{k}"].max()
        )

        row[
            "fraction_nonzero_first_not_required_jump"
        ] = float(np.mean(
            sub[f"abs_jump_d{k}"].to_numpy()
            >
            sub[f"tol_d{k}"].to_numpy()
        ))

        comparison_rows.append(row)

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(
        OUTDIR / "simple_knot_k1_vs_k3_comparison.csv",
        index=False,
    )

    # Aggregate by k across outers.
    by_k_rows = []

    for k, sub in detail_all[
        detail_all["knot_multiplicity"] == 1
    ].groupby("degree_k"):
        k = int(k)

        row = {
            "degree_k": k,
            "outers": ",".join(
                str(int(x))
                for x in sorted(sub["outer"].unique())
            ),
            "simple_edge_knot_pairs": int(len(sub)),
            "continuity_expected": f"C^{k-1}",
            "violations_of_expected_continuity": int(
                np.sum(~sub["expected_continuity_pass"])
            ),
        }

        for r in range(k):
            row[f"max_abs_jump_required_d{r}"] = float(
                sub[f"abs_jump_d{r}"].max()
            )

        row[f"max_abs_jump_first_not_required_d{k}"] = float(
            sub[f"abs_jump_d{k}"].max()
        )

        row[
            "fraction_nonzero_first_not_required_jump"
        ] = float(np.mean(
            sub[f"abs_jump_d{k}"].to_numpy()
            >
            sub[f"tol_d{k}"].to_numpy()
        ))

        by_k_rows.append(row)

    by_k = pd.DataFrame(by_k_rows).sort_values(
        "degree_k"
    )

    by_k.to_csv(
        OUTDIR / "continuity_summary_by_degree.csv",
        index=False,
    )

    print("\n" + "=" * 122)
    print("SIMPLE-KNOT COMPARISON BY OUTER")
    print("=" * 122)
    print(comparison.to_string(index=False))

    print("\n" + "=" * 122)
    print("AGGREGATED COMPARISON BY SPLINE DEGREE")
    print("=" * 122)
    print(by_k.to_string(index=False))

    print("\nHOW TO READ IT")
    print(
        "For k=1, the required continuity is C^0: the function should join, "
        "while d1 is allowed to jump."
    )
    print(
        "For k=3, the required continuity is C^2: d0, d1 and d2 should join, "
        "while d3 is allowed to jump."
    )
    print(
        "A strong result is: zero (or near-zero) violations of required "
        "continuity AND a substantial fraction of non-zero jumps in the "
        "first derivative that theory does not require to be continuous."
    )

    print("\nFILES")
    print(OUTDIR / "all_winners_continuity_edge_knot_detail.csv")
    print(OUTDIR / "all_winners_continuity_layer_summary.csv")
    print(OUTDIR / "all_winners_continuity_global_summary.csv")
    print(OUTDIR / "simple_knot_k1_vs_k3_comparison.csv")
    print(OUTDIR / "continuity_summary_by_degree.csv")
    print("=" * 122)


if __name__ == "__main__":
    main()
