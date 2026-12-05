from pathlib import Path
import json
import itertools
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split

import import_data as impt
from class_DeepHit import Model_DeepHit
from get_main_CTD_1L import get_network_settings


# ============================================================
# Configuration
# ============================================================
OUTERS = [0, 1, 2, 3, 4]
EVAL_TIMES = [144, 288, 432]
FEATURES = ["NPI", "age_at_diagnosis"]
N_BINS = 12

BASE = Path("METABRIC/results_KAN1L_CTD")
FEATURE_FILE = Path("./sample data/METABRIC/cleaned_features_final.csv")
OUTDIR = Path("METABRIC/temporal_coherence_all_outers")


def load_normalizer(path):
    nf = np.load(path)
    return {
        "mode": str(nf["mode"]),
        "offset": nf["offset"],
        "scale": nf["scale"],
    }


def make_quantile_bins(x, n_bins=12):
    x = np.asarray(x, dtype=np.float64)
    edges = np.unique(
        np.quantile(x, np.linspace(0.0, 1.0, n_bins + 1))
    )
    if len(edges) < 3:
        raise ValueError("Too few distinct quantile boundaries.")
    labels = np.digitize(x, edges[1:-1], right=True)
    return labels


def binned_effect_curve(x, values_by_h, n_bins=12):
    labels = make_quantile_bins(x, n_bins=n_bins)
    rows = []

    for b in np.unique(labels):
        mask = labels == b
        for h, vals in values_by_h.items():
            vals = np.asarray(vals, dtype=np.float64)
            rows.append({
                "bin": int(b),
                "horizon": int(h),
                "n": int(mask.sum()),
                "x_mean": float(np.mean(x[mask])),
                "effect_mean": float(np.mean(vals[mask])),
                "effect_median": float(np.median(vals[mask])),
                "effect_rms": float(np.sqrt(np.mean(vals[mask] ** 2))),
            })

    return pd.DataFrame(rows)


def coherence_metrics(curve_df, outer, feature):
    rows = []
    pivot = curve_df.pivot(
        index="bin",
        columns="horizon",
        values="effect_mean"
    ).sort_index()

    for h1, h2 in itertools.combinations(EVAL_TIMES, 2):
        a = pivot[h1].to_numpy(dtype=float)
        b = pivot[h2].to_numpy(dtype=float)

        valid = np.isfinite(a) & np.isfinite(b)
        a = a[valid]
        b = b[valid]

        if len(a) >= 3 and np.std(a) > 0 and np.std(b) > 0:
            r = float(pearsonr(a, b).statistic)
            rho = float(spearmanr(a, b).statistic)
        else:
            r = np.nan
            rho = np.nan

        eps = 1e-12
        nz = (np.abs(a) > eps) | (np.abs(b) > eps)
        sign_agreement = (
            float(np.mean(np.sign(a[nz]) == np.sign(b[nz])))
            if np.any(nz)
            else np.nan
        )

        if len(a) >= 2 and np.std(a) > 0 and np.std(b) > 0:
            za = (a - np.mean(a)) / np.std(a, ddof=0)
            zb = (b - np.mean(b)) / np.std(b, ddof=0)
            zshape_rmse = float(
                np.sqrt(np.mean((za - zb) ** 2))
            )
        else:
            zshape_rmse = np.nan

        rows.append({
            "outer": outer,
            "feature": feature,
            "horizon_1": h1,
            "horizon_2": h2,
            "n_bins": len(a),
            "pearson_r": r,
            "spearman_rho": rho,
            "sign_agreement": sign_agreement,
            "zshape_rmse": zshape_rmse,
        })

    return rows


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    feature_df = pd.read_csv(FEATURE_FILE)
    feature_names = list(feature_df.columns)
    raw_data = feature_df.to_numpy(dtype=float)

    for feature in FEATURES:
        if feature not in feature_names:
            raise ValueError(f"Missing feature: {feature}")

    x_dim, DATA, MASK = impt.import_dataset_METABRIC()
    mask1, _ = MASK

    if raw_data.shape != DATA[0].shape:
        print(
            "WARNING: feature CSV shape differs from imported DATA[0]:",
            raw_data.shape,
            DATA[0].shape,
        )

    all_coherence = []
    all_magnitudes = []
    all_curves = []

    for outer in OUTERS:
        seed = 1234 + outer
        print("\n" + "=" * 90)
        print(f"OUTER {outer} | split seed={seed}")
        print("=" * 90)

        all_idx = np.arange(len(raw_data))
        dev_idx, test_idx = train_test_split(
            all_idx,
            test_size=0.20,
            random_state=seed,
        )

        itr_dir = BASE / f"itr_{outer}"
        hp_path = itr_dir / "hyperparameters_log.json"
        model_path = itr_dir / "models" / f"model_itr_{outer}.pt"
        norm_path = itr_dir / "models" / f"normalizer_itr_{outer}.npz"

        for pth in [hp_path, model_path, norm_path]:
            if not pth.exists():
                raise FileNotFoundError(pth)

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
            get_network_settings(hp, seed=seed),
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

        # Same explicit forward decomposition used in previous analysis.
        shared = model.shared_kan(Xdev)
        q = torch.cat([Xdev, shared], dim=1)
        c = model.cs_kans[0](q)

        W = model.output_layer.weight
        b = model.output_layer.bias

        logits = c @ W.T + b[None, :]
        probs = torch.softmax(logits, dim=1)

        if max(EVAL_TIMES) >= probs.shape[1]:
            raise ValueError(
                f"OUTER {outer}: requested horizon {max(EVAL_TIMES)}, "
                f"but output has only {probs.shape[1]} categories."
            )

        # Total feature -> CIF derivative for every horizon.
        grad_by_h = {}

        for h in EVAL_TIMES:
            Fh = probs[:, :h + 1].sum(dim=1)

            grad_u = torch.autograd.grad(
                Fh.sum(),
                Xdev,
                retain_graph=True,
                create_graph=False,
            )[0].detach().cpu().numpy()

            # u_i = (x_i-offset_i)/scale_i
            # dF/dx_i = dF/du_i / scale_i
            grad_by_h[h] = (
                grad_u / normalizer["scale"][None, :]
            )

        for feature in FEATURES:
            i = feature_names.index(feature)
            raw_x = raw_dev[:, i].astype(np.float64)
            raw_sd = float(np.std(raw_x, ddof=0))

            values_by_h = {}

            for h in EVAL_TIMES:
                vals = grad_by_h[h][:, i].astype(np.float64)
                values_by_h[h] = vals

                all_magnitudes.append({
                    "outer": outer,
                    "split_seed": seed,
                    "feature": feature,
                    "horizon": h,
                    "development_n": len(dev_idx),
                    "test_n": len(test_idx),
                    "raw_feature_sd": raw_sd,
                    "rms_derivative": float(
                        np.sqrt(np.mean(vals ** 2))
                    ),
                    "standardized_rms_effect": float(
                        raw_sd * np.sqrt(np.mean(vals ** 2))
                    ),
                    "mean_derivative": float(np.mean(vals)),
                    "median_derivative": float(np.median(vals)),
                    "positive_fraction": float(np.mean(vals > 0)),
                    "negative_fraction": float(np.mean(vals < 0)),
                })

            curve = binned_effect_curve(
                raw_x,
                values_by_h,
                n_bins=N_BINS,
            )
            curve.insert(0, "outer", outer)
            curve.insert(1, "split_seed", seed)
            curve.insert(2, "feature", feature)

            all_curves.append(curve)

            all_coherence.extend(
                coherence_metrics(curve, outer, feature)
            )

            print(
                f"{feature}: computed temporal total-effect curves "
                f"for {EVAL_TIMES}"
            )

    curves_df = pd.concat(all_curves, ignore_index=True)
    coh_df = pd.DataFrame(all_coherence)
    mag_df = pd.DataFrame(all_magnitudes)

    # ========================================================
    # Aggregate summaries across outer models
    # ========================================================
    coh_summary = (
        coh_df
        .groupby(
            ["feature", "horizon_1", "horizon_2"],
            as_index=False
        )
        .agg(
            n_outers=("outer", "nunique"),
            pearson_mean=("pearson_r", "mean"),
            pearson_min=("pearson_r", "min"),
            pearson_max=("pearson_r", "max"),
            spearman_mean=("spearman_rho", "mean"),
            spearman_min=("spearman_rho", "min"),
            sign_agreement_mean=("sign_agreement", "mean"),
            sign_agreement_min=("sign_agreement", "min"),
            zshape_rmse_mean=("zshape_rmse", "mean"),
            zshape_rmse_max=("zshape_rmse", "max"),
        )
    )

    mag_summary = (
        mag_df
        .groupby(["feature", "horizon"], as_index=False)
        .agg(
            n_outers=("outer", "nunique"),
            effect_mean=("standardized_rms_effect", "mean"),
            effect_sd=("standardized_rms_effect", "std"),
            effect_median=("standardized_rms_effect", "median"),
            effect_min=("standardized_rms_effect", "min"),
            effect_max=("standardized_rms_effect", "max"),
            positive_fraction_mean=("positive_fraction", "mean"),
        )
    )

    curves_path = OUTDIR / "all_outer_temporal_curves.csv"
    coh_path = OUTDIR / "coherence_per_outer.csv"
    coh_summary_path = OUTDIR / "coherence_summary_across_outers.csv"
    mag_path = OUTDIR / "magnitudes_per_outer.csv"
    mag_summary_path = OUTDIR / "magnitude_summary_across_outers.csv"
    txt_path = OUTDIR / "final_temporal_robustness_summary.txt"

    curves_df.to_csv(curves_path, index=False)
    coh_df.to_csv(coh_path, index=False)
    coh_summary.to_csv(coh_summary_path, index=False)
    mag_df.to_csv(mag_path, index=False)
    mag_summary.to_csv(mag_summary_path, index=False)

    with txt_path.open("w", encoding="utf-8") as f:
        f.write("TEMPORAL ROBUSTNESS ACROSS ALL FIVE KAN1L OUTER MODELS\n")
        f.write("=" * 88 + "\n\n")
        f.write(
            "This analysis compares the TOTAL feature-to-CIF effect, "
            "not internal hidden-node identities. This makes the comparison "
            "valid across separately trained KAN models whose hidden nodes "
            "can permute or change meaning.\n\n"
        )

        f.write("COHERENCE SUMMARY ACROSS OUTERS\n")
        f.write("-" * 88 + "\n")
        f.write(
            coh_summary.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        f.write("\n\nMAGNITUDE SUMMARY ACROSS OUTERS\n")
        f.write("-" * 88 + "\n")
        f.write(
            mag_summary.to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        f.write("\n\nINTERPRETATION RULES\n")
        f.write("- Pearson/Spearman near +1: temporal curve shape is preserved.\n")
        f.write("- sign_agreement near 1: direction of local effect is preserved across horizons.\n")
        f.write("- zshape_rmse near 0: little shape change after removing scale.\n")
        f.write(
            "- Similar results across all five outer models indicate that "
            "the temporal coherence is not unique to OUTER 2.\n"
        )

    print("\n" + "=" * 90)
    print("ALL-OUTER TEMPORAL ROBUSTNESS ANALYSIS COMPLETED")
    print("=" * 90)

    print("\nCOHERENCE SUMMARY")
    print(
        coh_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nMAGNITUDE SUMMARY")
    print(
        mag_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nFiles written to:")
    print(OUTDIR)


if __name__ == "__main__":
    main()
