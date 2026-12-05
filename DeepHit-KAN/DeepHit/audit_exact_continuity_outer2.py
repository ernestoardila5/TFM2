from pathlib import Path
import numpy as np
import pandas as pd

INPUT_CSV = Path("KAN1L_piecewise_key_edges_outer2") / "key_edges_piecewise_cubic_raw_scale.csv"
OUTDIR = Path("KAN1L_continuity_audit_outer2")
ABS_TOL_D0_D2 = 1e-6

def eval_poly_derivatives(row, x):
    dx = float(x - row.x_left)
    p3 = float(row.P3)
    p2 = float(row.P2)
    p1 = float(row.P1)
    p0 = float(row.P0)
    f0 = p3 * dx**3 + p2 * dx**2 + p1 * dx + p0
    f1 = 3.0 * p3 * dx**2 + 2.0 * p2 * dx + p1
    f2 = 6.0 * p3 * dx + 2.0 * p2
    f3 = 6.0 * p3
    return f0, f1, f2, f3

def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Missing input CSV: {INPUT_CSV}\n"
            "Run expand_key_edges_piecewise_cubic_outer2_FIXED.py first."
        )

    OUTDIR.mkdir(exist_ok=True)
    df = pd.read_csv(INPUT_CSV)

    required = {"edge","x_left","x_right","P3","P2","P1","P0"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Missing columns: {sorted(missing)}")

    detailed_rows = []
    summary_rows = []

    print("\n" + "="*118)
    print("EXACT KNOT-CONTINUITY AUDIT — OUTER 2")
    print("="*118)
    print("For cubic B-splines (k=3) with simple knots, theory predicts C^2:")
    print("  jump f   ~ 0")
    print("  jump f'  ~ 0")
    print("  jump f'' ~ 0")
    print("  jump f''' may be non-zero")
    print("The SiLU base term is smooth on both sides, so the jumps below are also")
    print("the jumps of the FULL KAN edge.")

    for edge_name, edf in df.groupby("edge", sort=False):
        edf = edf.sort_values(["x_left","x_right"]).reset_index(drop=True)
        edge_rows = []

        for i in range(len(edf)-1):
            left = edf.iloc[i]
            right = edf.iloc[i+1]

            gap = float(right.x_left - left.x_right)
            scale_ref = max(1.0, abs(float(left.x_right)), abs(float(right.x_left)))
            if abs(gap) > 1e-8 * scale_ref:
                continue

            xk = 0.5 * (float(left.x_right) + float(right.x_left))
            L = eval_poly_derivatives(left, xk)
            R = eval_poly_derivatives(right, xk)
            jumps = [R[r] - L[r] for r in range(4)]

            row = {
                "edge": edge_name,
                "knot_index_within_saved_intervals": len(edge_rows),
                "x_knot": xk,
                "left_interval_start": float(left.x_left),
                "right_interval_end": float(right.x_right),
                "left_f": L[0], "right_f": R[0],
                "jump_d0": jumps[0], "abs_jump_d0": abs(jumps[0]),
                "left_d1": L[1], "right_d1": R[1],
                "jump_d1": jumps[1], "abs_jump_d1": abs(jumps[1]),
                "left_d2": L[2], "right_d2": R[2],
                "jump_d2": jumps[2], "abs_jump_d2": abs(jumps[2]),
                "left_d3": L[3], "right_d3": R[3],
                "jump_d3": jumps[3], "abs_jump_d3": abs(jumps[3]),
            }
            detailed_rows.append(row)
            edge_rows.append(row)

        edge_df = pd.DataFrame(edge_rows)
        if len(edge_df) == 0:
            print(f"\n{edge_name}: no adjacent intervals found.")
            continue

        max0 = float(edge_df["abs_jump_d0"].max())
        max1 = float(edge_df["abs_jump_d1"].max())
        max2 = float(edge_df["abs_jump_d2"].max())
        max3 = float(edge_df["abs_jump_d3"].max())
        med3 = float(edge_df["abs_jump_d3"].median())
        nonzero3 = int(np.sum(edge_df["abs_jump_d3"].to_numpy() > ABS_TOL_D0_D2))

        c0_ok = max0 < ABS_TOL_D0_D2
        c1_ok = max1 < ABS_TOL_D0_D2
        c2_ok = max2 < ABS_TOL_D0_D2

        summary_rows.append({
            "edge": edge_name,
            "n_internal_knots_checked": len(edge_df),
            "max_abs_jump_d0": max0,
            "max_abs_jump_d1": max1,
            "max_abs_jump_d2": max2,
            "max_abs_jump_d3": max3,
            "median_abs_jump_d3": med3,
            "n_knots_with_abs_jump_d3_gt_1e-6": nonzero3,
            "C0_with_tol_1e-6": c0_ok,
            "C1_with_tol_1e-6": c1_ok,
            "C2_with_tol_1e-6": c2_ok,
        })

        print("\n" + "-"*118)
        print(edge_name)
        print("-"*118)
        print(f"Internal knots checked : {len(edge_df)}")
        print(f"max |jump f|           : {max0:.12e}")
        print(f"max |jump f'|          : {max1:.12e}")
        print(f"max |jump f''|         : {max2:.12e}")
        print(f"max |jump f'''|        : {max3:.12e}")
        print(f"median |jump f'''|     : {med3:.12e}")
        print(f"knots with |jump f'''| > 1e-6 : {nonzero3}/{len(edge_df)}")
        print(f"Observed continuity: C0={c0_ok}, C1={c1_ok}, C2={c2_ok}")

        top3 = edge_df.sort_values("abs_jump_d3", ascending=False).head(5)
        print("\nTOP 5 THIRD-DERIVATIVE JUMPS")
        print(top3[[
            "x_knot","abs_jump_d0","abs_jump_d1","abs_jump_d2",
            "jump_d3","abs_jump_d3"
        ]].to_string(index=False))

    detailed = pd.DataFrame(detailed_rows)
    summary = pd.DataFrame(summary_rows)

    detailed.to_csv(OUTDIR / "continuity_per_knot.csv", index=False)
    summary.to_csv(OUTDIR / "continuity_summary.csv", index=False)

    print("\n" + "="*118)
    print("GLOBAL SUMMARY")
    print("="*118)
    print(summary.to_string(index=False))

    all_c2 = bool(summary["C2_with_tol_1e-6"].all()) if len(summary) else False
    any_d3_jump = bool((summary["max_abs_jump_d3"] > ABS_TOL_D0_D2).any()) if len(summary) else False

    print("\nINTERPRETATION")
    print(f"All audited edges satisfy C2 within tolerance: {all_c2}")
    print(f"At least one edge has non-zero third-derivative jump (>1e-6): {any_d3_jump}")
    if all_c2 and any_d3_jump:
        print("=> Matches cubic simple-knot B-spline theory: C^2, generally not C^3.")

    print("\nFILES")
    print(OUTDIR / "continuity_per_knot.csv")
    print(OUTDIR / "continuity_summary.csv")
    print("="*118)

if __name__ == "__main__":
    main()
