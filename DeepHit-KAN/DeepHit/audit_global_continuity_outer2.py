from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

import import_data as impt
from class_DeepHit import Model_DeepHit
from get_main_CTD_1L import get_network_settings


BASE = Path("METABRIC/results_KAN1L_CTD")
FEATURE_FILE = Path("./sample data/METABRIC/cleaned_features_final.csv")

# Numerical settings only for deciding whether a theoretically-zero jump
# is zero to floating-point tolerance. Raw jumps are always saved.
ABS_TOL = 1e-7
REL_TOL = 1e-8
KNOT_EQUAL_ATOL = 1e-10
KNOT_EQUAL_RTOL = 1e-10


def load_normalizer(path):
    nf = np.load(path)
    return {
        "mode": str(nf["mode"]),
        "offset": nf["offset"],
        "scale": nf["scale"],
    }


def poly_mul_linear(p, c0, c1):
    """Ascending coefficients p(y) times (c0 + c1*y)."""
    out = np.zeros(len(p) + 1, dtype=np.float64)
    out[:len(p)] += c0 * p
    out[1:] += c1 * p
    return out


def spline_piece_local(knots, coef, degree, interval_idx):
    """
    Exact Cox-de Boor construction on one positive-width knot interval.

    Returns ascending polynomial coefficients a[0..degree] such that
      spline(v) = sum_r a[r]*(v-vL)^r
    on knots[m] <= v < knots[m+1].
    """
    t = np.asarray(knots, dtype=np.float64)
    c = np.asarray(coef, dtype=np.float64)
    m = int(interval_idx)
    vL = float(t[m])

    # Degree-0 bases on this interval.
    polys = []
    for i in range(len(t) - 1):
        active = (i == m and t[i + 1] > t[i])
        polys.append(
            np.array([1.0 if active else 0.0], dtype=np.float64)
        )

    # Cox-de Boor recursion.
    for d in range(1, degree + 1):
        new_polys = []
        for i in range(len(t) - d - 1):
            out = np.zeros(d + 1, dtype=np.float64)

            den1 = t[i + d] - t[i]
            if abs(den1) > 1e-15:
                term1 = poly_mul_linear(
                    polys[i],
                    (vL - t[i]) / den1,
                    1.0 / den1,
                )
                out[:len(term1)] += term1

            den2 = t[i + d + 1] - t[i + 1]
            if abs(den2) > 1e-15:
                term2 = poly_mul_linear(
                    polys[i + 1],
                    (t[i + d + 1] - vL) / den2,
                    -1.0 / den2,
                )
                out[:len(term2)] += term2

            new_polys.append(out)

        polys = new_polys

    if len(polys) != len(c):
        raise RuntimeError(
            f"Basis count {len(polys)} != coefficient count {len(c)}"
        )

    out = np.zeros(degree + 1, dtype=np.float64)
    for ci, pi in zip(c, polys):
        out[:len(pi)] += ci * pi

    return out


def build_piece_polys(knots, coef, degree, edge_scale):
    """
    Return all positive-width local polynomials for the spline part of
    one KAN edge. edge_scale = mask * scale_sp.

    Polynomial variable is the MODEL INPUT coordinate v.
    """
    pieces = []
    for m in range(len(knots) - 1):
        if knots[m + 1] <= knots[m] + 1e-15:
            continue

        a = spline_piece_local(
            knots, coef, degree, m
        ) * edge_scale

        pieces.append({
            "m": m,
            "left": float(knots[m]),
            "right": float(knots[m + 1]),
            "coef": a,
        })
    return pieces


def eval_poly_derivative(a, y, order):
    """Derivative of local polynomial sum_p a[p] y^p."""
    degree = len(a) - 1
    if order > degree:
        return 0.0

    value = 0.0
    for p in range(order, degree + 1):
        factor = math.factorial(p) / math.factorial(p - order)
        value += a[p] * factor * (y ** (p - order))
    return float(value)


def zero_tolerance(left_value, right_value):
    return ABS_TOL + REL_TOL * max(
        1.0,
        abs(float(left_value)),
        abs(float(right_value)),
    )


def knot_multiplicity(knots, xk):
    return int(np.sum(np.isclose(
        knots,
        xk,
        atol=KNOT_EQUAL_ATOL,
        rtol=KNOT_EQUAL_RTOL,
    )))


def audit_layer(layer, observed_inputs, layer_name, outer):
    """
    Audit every ACTIVE edge in one KANLayer over knots lying strictly
    inside the observed development input range for that input channel.

    Continuity is evaluated in the model-input coordinate v. An affine
    rescaling of x does not change the continuity CLASS; it only changes
    derivative magnitudes.
    """
    degree = int(layer.k)

    grid = layer.grid.detach().cpu().numpy().astype(np.float64)
    coef_all = layer.coef.detach().cpu().numpy().astype(np.float64)
    mask = layer.mask.detach().cpu().numpy().astype(np.float64)
    scale_sp = (
        layer.scale_sp.detach().cpu().numpy().astype(np.float64)
    )

    X = (
        observed_inputs.detach().cpu().numpy().astype(np.float64)
        if torch.is_tensor(observed_inputs)
        else np.asarray(observed_inputs, dtype=np.float64)
    )

    if X.shape[1] != grid.shape[0]:
        raise RuntimeError(
            f"{layer_name}: observed input dim {X.shape[1]} "
            f"!= grid input dim {grid.shape[0]}"
        )

    detail_rows = []

    in_dim, out_dim = mask.shape
    active_edges = int(np.sum(mask > 0))

    for i in range(in_dim):
        obs_min = float(np.min(X[:, i]))
        obs_max = float(np.max(X[:, i]))

        knots = grid[i]

        # Active outputs from this input.
        active_js = np.where(mask[i, :] > 0)[0]

        for j in active_js:
            edge_scale = float(mask[i, j] * scale_sp[i, j])
            coef = coef_all[i, j, :]

            pieces = build_piece_polys(
                knots, coef, degree, edge_scale
            )

            # Consecutive positive-width pieces. Repeated knots create
            # zero-width intervals that are skipped; the left/right
            # positive pieces still meet at the repeated knot.
            for a_idx in range(len(pieces) - 1):
                Lp = pieces[a_idx]
                Rp = pieces[a_idx + 1]

                x_left_boundary = Lp["right"]
                x_right_boundary = Rp["left"]

                scale_ref = max(
                    1.0,
                    abs(x_left_boundary),
                    abs(x_right_boundary),
                )

                if abs(x_right_boundary - x_left_boundary) > 1e-8 * scale_ref:
                    continue

                xk = 0.5 * (
                    x_left_boundary + x_right_boundary
                )

                # Only audit knots strictly inside the support actually
                # visited by development patients for this channel.
                range_tol = 1e-10 * max(
                    1.0, abs(obs_min), abs(obs_max)
                )
                if not (
                    xk > obs_min + range_tol
                    and xk < obs_max - range_tol
                ):
                    continue

                mult = knot_multiplicity(knots, xk)
                expected_order = degree - mult
                # C^{-1} means continuity is not guaranteed at all.
                expected_order = max(-1, expected_order)

                row = {
                    "outer": outer,
                    "layer": layer_name,
                    "degree_k": degree,
                    "input_index": i,
                    "output_index": int(j),
                    "knot_v": xk,
                    "knot_multiplicity": mult,
                    "expected_continuity_order": expected_order,
                    "observed_v_min": obs_min,
                    "observed_v_max": obs_max,
                }

                all_expected_pass = True

                for r in range(degree + 1):
                    yL = xk - Lp["left"]
                    yR = xk - Rp["left"]

                    lv = eval_poly_derivative(
                        Lp["coef"], yL, r
                    )
                    rv = eval_poly_derivative(
                        Rp["coef"], yR, r
                    )
                    jump = rv - lv
                    ajump = abs(jump)
                    tol = zero_tolerance(lv, rv)

                    row[f"left_d{r}"] = lv
                    row[f"right_d{r}"] = rv
                    row[f"jump_d{r}"] = jump
                    row[f"abs_jump_d{r}"] = ajump
                    row[f"tol_d{r}"] = tol

                    if r <= expected_order and ajump > tol:
                        all_expected_pass = False

                # The first derivative that theory does NOT require to
                # be continuous. For simple cubic knots this is d3;
                # for simple linear knots this is d1.
                first_not_required = expected_order + 1
                if 0 <= first_not_required <= degree:
                    aj = row[f"abs_jump_d{first_not_required}"]
                    tj = row[f"tol_d{first_not_required}"]
                    row["first_not_required_order"] = first_not_required
                    row["first_not_required_is_nonzero"] = bool(
                        aj > tj
                    )
                else:
                    row["first_not_required_order"] = np.nan
                    row["first_not_required_is_nonzero"] = False

                row["expected_continuity_pass"] = bool(
                    all_expected_pass
                )

                detail_rows.append(row)

    detail = pd.DataFrame(detail_rows)

    summary = {
        "outer": outer,
        "layer": layer_name,
        "degree_k": degree,
        "in_dim": in_dim,
        "out_dim": out_dim,
        "active_edges": active_edges,
        "edge_knot_pairs_checked": int(len(detail)),
    }

    if len(detail):
        summary["simple_edge_knot_pairs"] = int(
            np.sum(detail["knot_multiplicity"] == 1)
        )
        summary["repeated_edge_knot_pairs"] = int(
            np.sum(detail["knot_multiplicity"] > 1)
        )
        summary["continuity_violations"] = int(
            np.sum(~detail["expected_continuity_pass"])
        )
        summary["first_not_required_nonzero_pairs"] = int(
            np.sum(detail["first_not_required_is_nonzero"])
        )

        for r in range(degree + 1):
            summary[f"max_abs_jump_d{r}"] = float(
                detail[f"abs_jump_d{r}"].max()
            )

        simple = detail[
            detail["knot_multiplicity"] == 1
        ]
        if len(simple):
            for r in range(degree + 1):
                summary[f"simple_max_abs_jump_d{r}"] = float(
                    simple[f"abs_jump_d{r}"].max()
                )

            first_disallowed = degree
            summary[
                "simple_fraction_with_nonzero_first_disallowed_derivative_jump"
            ] = float(np.mean(
                simple[f"abs_jump_d{first_disallowed}"].to_numpy()
                >
                simple[f"tol_d{first_disallowed}"].to_numpy()
            ))
        else:
            summary[
                "simple_fraction_with_nonzero_first_disallowed_derivative_jump"
            ] = np.nan

    else:
        summary["simple_edge_knot_pairs"] = 0
        summary["repeated_edge_knot_pairs"] = 0
        summary["continuity_violations"] = 0
        summary["first_not_required_nonzero_pairs"] = 0

    return detail, pd.DataFrame([summary])


def load_model_and_development(outer):
    df = pd.read_csv(FEATURE_FILE)
    raw_data = df.to_numpy(dtype=float)

    x_dim, DATA, MASK = impt.import_dataset_METABRIC()
    mask1, _ = MASK

    itr_dir = BASE / f"itr_{outer}"
    hp_path = itr_dir / "hyperparameters_log.json"
    model_path = (
        itr_dir / "models" / f"model_itr_{outer}.pt"
    )
    norm_path = (
        itr_dir / "models" / f"normalizer_itr_{outer}.npz"
    )

    for p in [hp_path, model_path, norm_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    with hp_path.open("r", encoding="utf-8") as f:
        hp = json.load(f)

    normalizer = load_normalizer(norm_path)

    input_dims = {
        "x_dim": x_dim,
        "num_Event": mask1.shape[1],
        "num_Category": mask1.shape[2],
    }

    model = Model_DeepHit(
        input_dims,
        get_network_settings(hp, seed=1234 + outer),
    )
    model.load_state_dict(
        torch.load(model_path, map_location="cpu")
    )
    model.eval()

    all_idx = np.arange(len(raw_data))
    dev_idx, _ = train_test_split(
        all_idx,
        test_size=0.20,
        random_state=1234 + outer,
    )

    Xn = impt.apply_normalizer(raw_data, normalizer)
    Xdev = torch.tensor(
        Xn[dev_idx],
        dtype=torch.float32,
    )

    return model, Xdev


def audit_outer(outer, outdir, verbose=True):
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True)

    model, Xdev = load_model_and_development(outer)

    detail_parts = []
    summary_parts = []

    # Shared KAN: forward once so MultKAN stores acts[l].
    with torch.no_grad():
        shared_out = model.shared_kan(Xdev)

    for l, layer in enumerate(model.shared_kan.act_fun):
        observed = model.shared_kan.acts[l]
        d, s = audit_layer(
            layer,
            observed,
            f"Shared_L{l}",
            outer,
        )
        detail_parts.append(d)
        summary_parts.append(s)

    # DeepHit CS input is [original normalized x, shared output].
    q = torch.cat([Xdev, shared_out], dim=1)

    for e, cs_kan in enumerate(model.cs_kans):
        with torch.no_grad():
            _ = cs_kan(q)

        for l, layer in enumerate(cs_kan.act_fun):
            observed = cs_kan.acts[l]
            d, s = audit_layer(
                layer,
                observed,
                f"CS{e}_L{l}",
                outer,
            )
            detail_parts.append(d)
            summary_parts.append(s)

    detail = pd.concat(
        detail_parts, ignore_index=True
    ) if detail_parts else pd.DataFrame()

    layer_summary = pd.concat(
        summary_parts, ignore_index=True
    ) if summary_parts else pd.DataFrame()

    detail.to_csv(
        outdir / f"outer{outer}_continuity_edge_knot_detail.csv",
        index=False,
    )
    layer_summary.to_csv(
        outdir / f"outer{outer}_continuity_layer_summary.csv",
        index=False,
    )

    # Global outer summary.
    global_row = {
        "outer": outer,
        "layers_audited": int(len(layer_summary)),
        "active_edges_total": int(
            layer_summary["active_edges"].sum()
        ),
        "edge_knot_pairs_checked": int(len(detail)),
        "simple_edge_knot_pairs": int(
            np.sum(detail["knot_multiplicity"] == 1)
        ) if len(detail) else 0,
        "repeated_edge_knot_pairs": int(
            np.sum(detail["knot_multiplicity"] > 1)
        ) if len(detail) else 0,
        "continuity_violations": int(
            np.sum(~detail["expected_continuity_pass"])
        ) if len(detail) else 0,
    }

    degrees = sorted(
        layer_summary["degree_k"].unique().tolist()
    )
    global_row["degrees_present"] = ",".join(
        str(int(k)) for k in degrees
    )

    # Simple-knot theory check per degree.
    for k in degrees:
        sub = detail[
            (detail["degree_k"] == k)
            & (detail["knot_multiplicity"] == 1)
        ]

        global_row[f"k{k}_simple_pairs"] = int(len(sub))

        # For degree k and simple knots, expected C^(k-1):
        # d0...d(k-1) should match; dk may jump.
        for r in range(k):
            global_row[
                f"k{k}_simple_max_abs_jump_d{r}"
            ] = float(
                sub[f"abs_jump_d{r}"].max()
            ) if len(sub) else np.nan

        global_row[
            f"k{k}_simple_max_abs_jump_d{k}"
        ] = float(
            sub[f"abs_jump_d{k}"].max()
        ) if len(sub) else np.nan

        global_row[
            f"k{k}_simple_fraction_nonzero_jump_d{k}"
        ] = float(np.mean(
            sub[f"abs_jump_d{k}"].to_numpy()
            >
            sub[f"tol_d{k}"].to_numpy()
        )) if len(sub) else np.nan

    global_summary = pd.DataFrame([global_row])
    global_summary.to_csv(
        outdir / f"outer{outer}_continuity_global_summary.csv",
        index=False,
    )

    if verbose:
        print("\n" + "=" * 122)
        print(f"GLOBAL CONTINUITY AUDIT — OUTER {outer}")
        print("=" * 122)
        print(
            "Continuity is checked in MODEL-INPUT coordinates over knots "
            "strictly inside the DEVELOPMENT support."
        )
        print(
            "For a degree-k B-spline at a knot of multiplicity m, the "
            "standard continuity expectation is C^(k-m)."
        )
        print(
            "The globally-defined base function (SiLU in these models) "
            "is smooth, so knot jumps come from the spline piece."
        )

        print("\nLAYER SUMMARY")
        print(layer_summary.to_string(index=False))

        print("\nGLOBAL SUMMARY")
        print(global_summary.to_string(index=False))

        if len(detail):
            violations = detail[
                ~detail["expected_continuity_pass"]
            ]
            print(
                f"\nContinuity violations relative to knot multiplicity theory: "
                f"{len(violations)}"
            )

            # Show largest theoretically first-disallowed jumps.
            temp = detail.copy()
            temp["first_not_required_abs_jump"] = np.nan
            for idx, row in temp.iterrows():
                o = row["first_not_required_order"]
                if pd.notna(o):
                    o = int(o)
                    temp.loc[idx, "first_not_required_abs_jump"] = (
                        row[f"abs_jump_d{o}"]
                    )

            top = temp.sort_values(
                "first_not_required_abs_jump",
                ascending=False,
            ).head(10)

            print("\nTOP 10 FIRST-NOT-REQUIRED DERIVATIVE JUMPS")
            cols = [
                "layer",
                "degree_k",
                "input_index",
                "output_index",
                "knot_v",
                "knot_multiplicity",
                "expected_continuity_order",
                "first_not_required_order",
                "first_not_required_abs_jump",
            ]
            print(top[cols].to_string(index=False))

        print("\nFILES")
        print(outdir / f"outer{outer}_continuity_edge_knot_detail.csv")
        print(outdir / f"outer{outer}_continuity_layer_summary.csv")
        print(outdir / f"outer{outer}_continuity_global_summary.csv")
        print("=" * 122)

    return detail, layer_summary, global_summary


def main():
    audit_outer(
        outer=2,
        outdir=Path("KAN1L_global_continuity_outer2"),
        verbose=True,
    )


if __name__ == "__main__":
    main()
