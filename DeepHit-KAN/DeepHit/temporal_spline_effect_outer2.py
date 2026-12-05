from pathlib import Path
import json
import itertools
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split

import import_data as impt
from class_DeepHit import Model_DeepHit
from get_main_CTD_1L import get_network_settings

OUTER = 2
OUTER_SEED = 1234 + OUTER
EVAL_TIMES = [144, 288, 432]
N_BINS = 12
GRID_POINTS = 300

BASE = Path("METABRIC/results_KAN1L_CTD")
FEATURE_FILE = Path("./sample data/METABRIC/cleaned_features_final.csv")
OUTDIR = Path("METABRIC/temporal_spline_analysis_outer2")

SELECTED = {
    "NPI": 9,
    "age_at_diagnosis": 27,
}

def load_normalizer(path):
    nf = np.load(path)
    return {
        "mode": str(nf["mode"]),
        "offset": nf["offset"],
        "scale": nf["scale"],
    }

def make_quantile_bins(x, n_bins=12):
    x = np.asarray(x, dtype=np.float64)
    probs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(x, probs))
    if len(edges) < 3:
        raise ValueError("Too few distinct quantile boundaries.")
    labels = np.digitize(x, edges[1:-1], right=True)
    return edges, labels

def binned_curve(x, values_by_h, n_bins=12):
    x = np.asarray(x, dtype=np.float64)
    edges, labels = make_quantile_bins(x, n_bins=n_bins)
    rows = []
    for b in np.unique(labels):
        mask = labels == b
        if not np.any(mask):
            continue
        xb = x[mask]
        for h, values in values_by_h.items():
            yb = np.asarray(values, dtype=np.float64)[mask]
            rows.append({
                "bin": int(b),
                "horizon": int(h),
                "n": int(mask.sum()),
                "x_mean": float(np.mean(xb)),
                "x_median": float(np.median(xb)),
                "x_min": float(np.min(xb)),
                "x_max": float(np.max(xb)),
                "effect_mean": float(np.mean(yb)),
                "effect_median": float(np.median(yb)),
                "effect_sd": float(np.std(yb, ddof=1)) if mask.sum() > 1 else np.nan,
                "effect_rms": float(np.sqrt(np.mean(yb ** 2))),
            })
    return pd.DataFrame(rows)

def pairwise_coherence(curve_df, feature, effect_type):
    rows = []
    pivot = curve_df.pivot(index="bin", columns="horizon", values="effect_mean").sort_index()
    for h1, h2 in itertools.combinations(EVAL_TIMES, 2):
        a = pivot[h1].to_numpy(dtype=float)
        b = pivot[h2].to_numpy(dtype=float)
        valid = np.isfinite(a) & np.isfinite(b)
        a = a[valid]
        b = b[valid]
        if len(a) >= 3 and np.std(a) > 0 and np.std(b) > 0:
            pearson_r = float(pearsonr(a, b).statistic)
            spearman_rho = float(spearmanr(a, b).statistic)
        else:
            pearson_r = np.nan
            spearman_rho = np.nan
        eps = 1e-12
        nz = (np.abs(a) > eps) | (np.abs(b) > eps)
        sign_agreement = float(np.mean(np.sign(a[nz]) == np.sign(b[nz]))) if np.any(nz) else np.nan
        if len(a) >= 2 and np.std(a) > 0 and np.std(b) > 0:
            za = (a - np.mean(a)) / np.std(a, ddof=0)
            zb = (b - np.mean(b)) / np.std(b, ddof=0)
            z_rmse = float(np.sqrt(np.mean((za - zb) ** 2)))
        else:
            z_rmse = np.nan
        rows.append({
            "feature": feature,
            "effect_type": effect_type,
            "horizon_1": h1,
            "horizon_2": h2,
            "n_bins": len(a),
            "pearson_r": pearson_r,
            "spearman_rho": spearman_rho,
            "sign_agreement": sign_agreement,
            "zshape_rmse": z_rmse,
        })
    return rows

def plot_raw_spline(df, feature, node, path):
    plt.figure(figsize=(8, 5))
    plt.plot(df["x_raw"], df["phi_edge"])
    plt.xlabel(feature)
    plt.ylabel(f"Learned edge function phi({feature} -> C{node})")
    plt.title(f"Time-invariant learned spline: {feature} -> C{node}")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()

def plot_temporal_curve(df, feature, ylabel, title, path):
    plt.figure(figsize=(8, 5))
    for h in EVAL_TIMES:
        d = df[df["horizon"] == h].sort_values("x_mean")
        plt.plot(d["x_mean"], d["effect_mean"], marker="o", label=f"t={h}")
    plt.axhline(0.0, linewidth=1)
    plt.xlabel(feature)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()

def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    feature_df = pd.read_csv(FEATURE_FILE)
    feature_names = list(feature_df.columns)
    raw_data = feature_df.to_numpy(dtype=float)

    for feature in SELECTED:
        if feature not in feature_names:
            raise ValueError(f"Missing feature: {feature}")

    x_dim, DATA, MASK = impt.import_dataset_METABRIC()
    mask1, _ = MASK

    if raw_data.shape[1] != x_dim:
        raise RuntimeError(f"Feature CSV has {raw_data.shape[1]} columns but model x_dim={x_dim}")
    if raw_data.shape[0] != len(DATA[0]):
        raise RuntimeError("Feature CSV and imported METABRIC data have different row counts.")

    all_idx = np.arange(len(raw_data))
    dev_idx, test_idx = train_test_split(all_idx, test_size=0.20, random_state=OUTER_SEED)
    raw_dev = raw_data[dev_idx]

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

    model = Model_DeepHit(input_dims, get_network_settings(hp, seed=OUTER_SEED))
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    Xn = impt.apply_normalizer(raw_data, normalizer)
    Xdev = torch.tensor(Xn[dev_idx], dtype=torch.float32, requires_grad=True)

    shared = model.shared_kan(Xdev)
    q = torch.cat([Xdev, shared], dim=1)
    c = model.cs_kans[0](q)

    W = model.output_layer.weight
    b = model.output_layer.bias
    logits = c @ W.T + b[None, :]
    p = torch.softmax(logits, dim=1)

    if max(EVAL_TIMES) >= p.shape[1]:
        raise ValueError(f"Requested horizon {max(EVAL_TIMES)} but only {p.shape[1]} time categories exist.")

    F_by_h = {}
    dFdc_by_h = {}
    for h in EVAL_TIMES:
        Fh = p[:, :h + 1].sum(dim=1)
        F_by_h[h] = Fh
        dFdc_by_h[h] = (
            p[:, :h + 1] @ W[:h + 1, :]
            - Fh[:, None] * (p @ W)
        ).detach()

    total_grad_by_h = {}
    for h in EVAL_TIMES:
        grad_u = torch.autograd.grad(
            F_by_h[h].sum(),
            Xdev,
            retain_graph=True,
            create_graph=False,
        )[0].detach()
        total_grad_by_h[h] = grad_u.cpu().numpy() / normalizer["scale"][None, :]

    coherence_rows = []
    magnitude_rows = []

    report_lines = [
        "TEMPORAL SPLINE EFFECT ANALYSIS - DEEPHIT-KAN OUTER 2",
        "=" * 82,
        "",
        f"Outer model: {OUTER}",
        f"Outer split seed: {OUTER_SEED}",
        f"Development patients: {len(dev_idx)}",
        f"Test patients (not used for curve estimation): {len(test_idx)}",
        f"Horizons: {EVAL_TIMES}",
        "",
        "Key distinction: the learned KAN edge spline itself is time-invariant. "
        "Temporal variation appears downstream through its effect on the CIF.",
        "",
    ]

    cs_layer = model.cs_kans[0].act_fun[0]
    q_dim = q.shape[1]

    for feature, node in SELECTED.items():
        i = feature_names.index(feature)
        raw_x = raw_dev[:, i].astype(np.float64)
        raw_sd = float(np.std(raw_x, ddof=0))
        scale_i = float(normalizer["scale"][i])
        offset_i = float(normalizer["offset"][i])

        if scale_i == 0:
            raise RuntimeError(f"Zero normalizer scale for {feature}")

        x_grid = np.linspace(float(np.min(raw_x)), float(np.max(raw_x)), GRID_POINTS)
        u_grid = (x_grid - offset_i) / scale_i

        q_dummy = torch.zeros((GRID_POINTS, q_dim), dtype=torch.float32)
        q_dummy[:, i] = torch.tensor(u_grid, dtype=torch.float32)

        with torch.no_grad():
            _, _, postacts_grid, _ = cs_layer(q_dummy)

        phi_grid = postacts_grid[:, node, i].detach().cpu().numpy().astype(np.float64)

        raw_spline_df = pd.DataFrame({
            "feature": feature,
            "cs_node": node,
            "x_raw": x_grid,
            "x_normalized": u_grid,
            "phi_edge": phi_grid,
        })
        spline_csv = OUTDIR / f"raw_spline_{feature}_to_C{node}.csv"
        spline_png = OUTDIR / f"raw_spline_{feature}_to_C{node}.png"
        raw_spline_df.to_csv(spline_csv, index=False)
        plot_raw_spline(raw_spline_df, feature, node, spline_png)

        dc_du = torch.autograd.grad(
            c[:, node].sum(),
            q,
            retain_graph=True,
            create_graph=False,
        )[0][:, i].detach()

        route_values_by_h = {}
        for h in EVAL_TIMES:
            route = dFdc_by_h[h][:, node] * dc_du / scale_i
            route_np = route.cpu().numpy().astype(np.float64)
            route_values_by_h[h] = route_np
            magnitude_rows.append({
                "feature": feature,
                "effect_type": f"direct_route_to_C{node}",
                "horizon": h,
                "raw_feature_sd": raw_sd,
                "rms_derivative": float(np.sqrt(np.mean(route_np ** 2))),
                "standardized_rms_effect": float(raw_sd * np.sqrt(np.mean(route_np ** 2))),
                "mean_derivative": float(np.mean(route_np)),
                "median_derivative": float(np.median(route_np)),
                "positive_fraction": float(np.mean(route_np > 0)),
                "negative_fraction": float(np.mean(route_np < 0)),
            })

        route_curve = binned_curve(raw_x, route_values_by_h, n_bins=N_BINS)
        route_curve.insert(0, "feature", feature)
        route_curve.insert(1, "cs_node", node)
        route_csv = OUTDIR / f"temporal_direct_route_{feature}_to_C{node}.csv"
        route_png = OUTDIR / f"temporal_direct_route_{feature}_to_C{node}.png"
        route_curve.to_csv(route_csv, index=False)
        plot_temporal_curve(
            route_curve,
            feature,
            ylabel=f"Mean direct-route derivative through C{node}",
            title=f"Same learned spline, downstream effect by horizon: {feature} -> C{node}",
            path=route_png,
        )
        coherence_rows.extend(pairwise_coherence(route_curve, feature, f"direct_route_to_C{node}"))

        total_values_by_h = {}
        for h in EVAL_TIMES:
            vals = total_grad_by_h[h][:, i].astype(np.float64)
            total_values_by_h[h] = vals
            magnitude_rows.append({
                "feature": feature,
                "effect_type": "total_feature_to_CIF",
                "horizon": h,
                "raw_feature_sd": raw_sd,
                "rms_derivative": float(np.sqrt(np.mean(vals ** 2))),
                "standardized_rms_effect": float(raw_sd * np.sqrt(np.mean(vals ** 2))),
                "mean_derivative": float(np.mean(vals)),
                "median_derivative": float(np.median(vals)),
                "positive_fraction": float(np.mean(vals > 0)),
                "negative_fraction": float(np.mean(vals < 0)),
            })

        total_curve = binned_curve(raw_x, total_values_by_h, n_bins=N_BINS)
        total_curve.insert(0, "feature", feature)
        total_csv = OUTDIR / f"temporal_total_effect_{feature}.csv"
        total_png = OUTDIR / f"temporal_total_effect_{feature}.png"
        total_curve.to_csv(total_csv, index=False)
        plot_temporal_curve(
            total_curve,
            feature,
            ylabel=f"Mean total derivative of CIF wrt {feature}",
            title=f"Total {feature} -> CIF sensitivity by horizon",
            path=total_png,
        )
        coherence_rows.extend(pairwise_coherence(total_curve, feature, "total_feature_to_CIF"))

        report_lines.extend([
            "-" * 82,
            f"{feature} -> direct CS node C{node}",
            "-" * 82,
            f"Observed development range: {np.min(raw_x):.6f} to {np.max(raw_x):.6f}",
            f"Observed feature SD: {raw_sd:.6f}",
            "The raw edge spline is exported once because it does not change with the prediction horizon.",
            "",
        ])

    coherence_df = pd.DataFrame(coherence_rows)
    magnitude_df = pd.DataFrame(magnitude_rows)

    coherence_path = OUTDIR / "temporal_coherence_metrics.csv"
    magnitude_path = OUTDIR / "temporal_effect_magnitudes.csv"
    coherence_df.to_csv(coherence_path, index=False)
    magnitude_df.to_csv(magnitude_path, index=False)

    report_lines.extend([
        "",
        "=" * 82,
        "TEMPORAL EFFECT MAGNITUDES",
        "=" * 82,
        magnitude_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"),
        "",
        "=" * 82,
        "TEMPORAL SHAPE COHERENCE",
        "=" * 82,
        coherence_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"),
        "",
        "INTERPRETATION GUIDE",
        "- Pearson/Spearman near +1: similar curve shape across horizons.",
        "- sign_agreement near 1: same direction of local effect across bins.",
        "- zshape_rmse near 0: similar shape after removing scale/magnitude.",
        "- standardized_rms_effect: local effect magnitude scaled by one observed feature SD.",
        "- Direct-route metrics isolate the selected spline route.",
        "- Total metrics include all routes through the trained DeepHit-KAN.",
    ])

    report_path = OUTDIR / "temporal_spline_summary.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("=" * 100)
    print("TEMPORAL SPLINE ANALYSIS COMPLETED")
    print("=" * 100)
    print(f"Model: OUTER {OUTER} | split seed={OUTER_SEED}")
    print(f"Development n={len(dev_idx)} | horizons={EVAL_TIMES}")
    print("\nMAGNITUDES")
    print(magnitude_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nCOHERENCE")
    print(coherence_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nFiles written to:")
    print(OUTDIR)

if __name__ == "__main__":
    main()
