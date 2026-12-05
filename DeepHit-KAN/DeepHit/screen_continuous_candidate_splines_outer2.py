from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

import import_data as impt
from class_DeepHit import Model_DeepHit
from get_main_CTD_1L import get_network_settings


OUTER = 2
EVAL_TIMES = [144, 288, 432]
CANDIDATES = [
    "NPI",
    "age_at_diagnosis",
    "size",
    "lymph_nodes_positive",
    "lymph_nodes_removed",
]

BASE = Path("METABRIC/results_KAN1L_CTD")
FEATURE_FILE = Path("./sample data/METABRIC/cleaned_features_final.csv")
OUTDIR = Path("KAN1L_candidate_spline_screen_outer2")


def load_normalizer(path):
    nf = np.load(path)
    return {
        "mode": str(nf["mode"]),
        "offset": nf["offset"],
        "scale": nf["scale"],
    }


def linear_shape_metrics(x, y):
    """
    Quantify how far the learned edge, evaluated on OBSERVED development
    inputs only, is from a straight line.

    Returns:
      r2_linear: 1 = perfectly linear on observed inputs.
      residual_rms_over_edge_sd:
          0 = perfectly linear;
          larger = more nonlinear relative to the edge's own variation.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    A = np.column_stack([x, np.ones_like(x)])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ beta

    resid = y - yhat
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    if ss_tot <= 1e-20:
        r2 = np.nan
    else:
        r2 = 1.0 - ss_res / ss_tot

    edge_sd = np.std(y, ddof=0)
    resid_rms = np.sqrt(np.mean(resid ** 2))

    if edge_sd <= 1e-20:
        ratio = np.nan
    else:
        ratio = resid_rms / edge_sd

    return {
        "linear_slope": float(beta[0]),
        "linear_intercept": float(beta[1]),
        "r2_linear": float(r2),
        "residual_rms_over_edge_sd": float(ratio),
        "edge_sd": float(edge_sd),
    }


def main():
    OUTDIR.mkdir(exist_ok=True)

    df = pd.read_csv(FEATURE_FILE)
    feature_names = list(df.columns)
    raw_data = df.to_numpy(dtype=float)

    for name in CANDIDATES:
        if name not in feature_names:
            raise ValueError(f"Missing candidate feature: {name}")

    x_dim, DATA, MASK = impt.import_dataset_METABRIC()
    mask1, _ = MASK

    all_idx = np.arange(len(raw_data))
    dev_idx, _ = train_test_split(
        all_idx,
        test_size=0.20,
        random_state=1234 + OUTER,
    )

    itr_dir = BASE / f"itr_{OUTER}"
    hp_path = itr_dir / "hyperparameters_log.json"
    model_path = itr_dir / "models" / f"model_itr_{OUTER}.pt"
    norm_path = itr_dir / "models" / f"normalizer_itr_{OUTER}.npz"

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
        get_network_settings(hp, seed=1234 + OUTER),
    )
    model.load_state_dict(
        torch.load(model_path, map_location="cpu")
    )
    model.eval()

    Xn = impt.apply_normalizer(raw_data, normalizer)
    Xdev = torch.tensor(
        Xn[dev_idx],
        dtype=torch.float32,
        requires_grad=True,
    )

    raw_dev = raw_data[dev_idx]

    # ----------------------------------------------------------
    # Forward pieces
    # ----------------------------------------------------------
    shared = model.shared_kan(Xdev)
    q = torch.cat([Xdev, shared], dim=1)
    c = model.cs_kans[0](q)

    W = model.output_layer.weight
    b = model.output_layer.bias

    logits = c @ W.T + b[None, :]
    p = torch.softmax(logits, dim=1)

    # Actual numerical edge outputs in the single CS KAN layer.
    cs_layer = model.cs_kans[0].act_fun[0]
    with torch.no_grad():
        _, _, postacts, _ = cs_layer(q.detach())

    n_cs = c.shape[1]
    rows = []

    # dF/dc for each horizon
    dFdc_by_h = {}
    for h in EVAL_TIMES:
        Fh = p[:, :h + 1].sum(dim=1)
        dFdc_by_h[h] = (
            p[:, :h + 1] @ W[:h + 1, :]
            - Fh[:, None] * (p @ W)
        ).detach()

    # Gradient of every c_j w.r.t. q once.
    J_cq = []
    print("\nComputing d(c_j)/d(q) for 32 CS nodes ...")
    for j in range(n_cs):
        gq = torch.autograd.grad(
            c[:, j].sum(),
            q,
            retain_graph=True,
            create_graph=False,
        )[0].detach()
        J_cq.append(gq)
    print("Done.")

    print("\n" + "=" * 118)
    print("CONTINUOUS-CANDIDATE SPLINE SCREEN — OUTER 2")
    print("=" * 118)
    print(
        "Purpose: compare plausible continuous variables BEFORE freezing "
        "the final illustrative splines."
    )
    print(
        "Path strength = standardized RMS contribution of ONE direct "
        "feature -> CS node -> CIF route."
    )
    print(
        "Nonlinearity is measured on OBSERVED development inputs only:"
        "\n  R2_linear close to 1 => nearly straight edge"
        "\n  residual_rms_over_edge_sd close to 0 => nearly straight edge"
        "\n  larger residual ratio => more nonlinear learned edge."
    )

    for feature_name in CANDIDATES:
        i = feature_names.index(feature_name)
        raw_x = raw_dev[:, i].astype(np.float64)
        raw_sd = float(np.std(raw_x, ddof=0))
        scale = float(normalizer["scale"][i])
        unique_count = int(len(np.unique(raw_x)))

        feature_rows = []

        for j in range(n_cs):
            dc_du = J_cq[j][:, i]

            horizon_strengths = {}
            for h in EVAL_TIMES:
                comp = (
                    dFdc_by_h[h][:, j] * dc_du / scale
                )
                rms = float(
                    torch.sqrt(torch.mean(comp ** 2))
                )
                horizon_strengths[h] = raw_sd * rms

            mean_path_strength = float(
                np.mean(list(horizon_strengths.values()))
            )

            # Edge function itself, on real observed profiles.
            edge_y = (
                postacts[:, j, i]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            shape = linear_shape_metrics(raw_x, edge_y)

            row = {
                "feature": feature_name,
                "feature_index": i,
                "unique_count": unique_count,
                "raw_sd": raw_sd,
                "cs_node": j,
                "mean_standardized_direct_path_strength": mean_path_strength,
                "std_path_t144": horizon_strengths[144],
                "std_path_t288": horizon_strengths[288],
                "std_path_t432": horizon_strengths[432],
                **shape,
            }
            rows.append(row)
            feature_rows.append(row)

        fdf = pd.DataFrame(feature_rows).sort_values(
            "mean_standardized_direct_path_strength",
            ascending=False,
        ).reset_index(drop=True)

        print("\n" + "-" * 118)
        print(
            f"{feature_name} | unique raw values={unique_count} | "
            f"raw SD={raw_sd:.6f}"
        )
        print("-" * 118)
        print(
            fdf[[
                "cs_node",
                "mean_standardized_direct_path_strength",
                "std_path_t144",
                "std_path_t288",
                "std_path_t432",
                "edge_sd",
                "r2_linear",
                "residual_rms_over_edge_sd",
            ]].head(8).to_string(index=False)
        )

    result = pd.DataFrame(rows)
    result.to_csv(
        OUTDIR / "candidate_direct_edges_all.csv",
        index=False,
    )

    # Best direct edge per candidate by final-output path strength
    best = (
        result.sort_values(
            [
                "feature",
                "mean_standardized_direct_path_strength",
            ],
            ascending=[True, False],
        )
        .groupby("feature", as_index=False)
        .head(1)
        .sort_values(
            "mean_standardized_direct_path_strength",
            ascending=False,
        )
    )

    best.to_csv(
        OUTDIR / "best_direct_edge_per_candidate.csv",
        index=False,
    )

    print("\n" + "=" * 118)
    print("BEST DIRECT EDGE PER CANDIDATE")
    print("=" * 118)
    print(
        best[[
            "feature",
            "unique_count",
            "cs_node",
            "mean_standardized_direct_path_strength",
            "edge_sd",
            "r2_linear",
            "residual_rms_over_edge_sd",
        ]].to_string(index=False)
    )

    print("\nFILES")
    print(OUTDIR / "candidate_direct_edges_all.csv")
    print(OUTDIR / "best_direct_edge_per_candidate.csv")
    print("=" * 118)


if __name__ == "__main__":
    main()
