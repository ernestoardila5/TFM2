from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("METABRIC")

INIT_IN = ROOT / "stability_KAN1L_INIT" / "stability_results.csv"
SPLIT_IN = ROOT / "stability_KAN1L_SPLITS" / "stability_results.csv"

OUT = ROOT / "stability_analysis_FINAL"
OUT.mkdir(parents=True, exist_ok=True)

KEY = [
    "architecture_id",
    "outer_split_seed",
    "inner_split_seed",
    "init_seed",
    "iterations_requested",
]

def duplicate_report(df, name):
    dup = df[df.duplicated(KEY, keep=False)].copy()
    if dup.empty:
        report = pd.DataFrame(columns=KEY + [
            "n_repetitions",
            "test_ctd_min",
            "test_ctd_max",
            "test_ctd_spread",
            "valid_ctd_min",
            "valid_ctd_max",
            "valid_ctd_spread",
        ])
    else:
        report = (
            dup.groupby(KEY, as_index=False)
            .agg(
                n_repetitions=("test_ctd", "size"),
                test_ctd_min=("test_ctd", "min"),
                test_ctd_max=("test_ctd", "max"),
                valid_ctd_min=("valid_ctd", "min"),
                valid_ctd_max=("valid_ctd", "max"),
            )
        )
        report["test_ctd_spread"] = report["test_ctd_max"] - report["test_ctd_min"]
        report["valid_ctd_spread"] = report["valid_ctd_max"] - report["valid_ctd_min"]

    path = OUT / f"duplicate_report_{name}.csv"
    report.to_csv(path, index=False)
    return report, path

def clean_keep_first(df):
    # Experimental design intended one observation per configuration.
    # Accidental reruns must not receive extra statistical weight.
    return (
        df.drop_duplicates(subset=KEY, keep="first")
          .sort_values(KEY)
          .reset_index(drop=True)
    )

def descriptive_stats(values):
    x = np.asarray(values, dtype=float)
    q1 = np.percentile(x, 25)
    q3 = np.percentile(x, 75)
    return {
        "n": len(x),
        "mean_test_ctd": np.mean(x),
        "sd_test_ctd_sample": np.std(x, ddof=1) if len(x) > 1 else np.nan,
        "median_test_ctd": np.median(x),
        "q1_test_ctd": q1,
        "q3_test_ctd": q3,
        "iqr_test_ctd": q3 - q1,
        "min_test_ctd": np.min(x),
        "max_test_ctd": np.max(x),
        "range_test_ctd": np.max(x) - np.min(x),
    }

def main():
    for p in [INIT_IN, SPLIT_IN]:
        if not p.exists():
            raise FileNotFoundError(f"No existe: {p}")

    init = pd.read_csv(INIT_IN)
    split = pd.read_csv(SPLIT_IN)

    required = set(KEY + ["valid_ctd", "test_ctd"])
    for name, df in [("INIT", init), ("SPLITS", split)]:
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{name}: faltan columnas: {sorted(missing)}")

    rep_init, rep_init_path = duplicate_report(init, "INIT")
    rep_split, rep_split_path = duplicate_report(split, "SPLITS")

    init_clean = clean_keep_first(init)
    split_clean = clean_keep_first(split)

    init_clean_path = OUT / "stability_INIT_clean.csv"
    split_clean_path = OUT / "stability_SPLITS_clean.csv"
    init_clean.to_csv(init_clean_path, index=False)
    split_clean.to_csv(split_clean_path, index=False)

    s_init = descriptive_stats(init_clean["test_ctd"])
    s_init["experiment"] = "initialization"
    s_split = descriptive_stats(split_clean["test_ctd"])
    s_split["experiment"] = "data_split"

    summary = pd.DataFrame([s_init, s_split])[
        [
            "experiment",
            "n",
            "mean_test_ctd",
            "sd_test_ctd_sample",
            "median_test_ctd",
            "q1_test_ctd",
            "q3_test_ctd",
            "iqr_test_ctd",
            "min_test_ctd",
            "max_test_ctd",
            "range_test_ctd",
        ]
    ]

    summary_path = OUT / "stability_summary.csv"
    summary.to_csv(summary_path, index=False)

    sd_init = float(summary.loc[summary["experiment"] == "initialization", "sd_test_ctd_sample"].iloc[0])
    sd_split = float(summary.loc[summary["experiment"] == "data_split", "sd_test_ctd_sample"].iloc[0])
    sd_ratio = sd_split / sd_init if sd_init > 0 else np.nan

    txt_path = OUT / "stability_summary.txt"
    with txt_path.open("w", encoding="utf-8") as f:
        f.write("STABILITY ANALYSIS - DEEPHIT-KAN 1L / ARCHITECTURE 2\n")
        f.write("=" * 72 + "\n\n")

        f.write("DUPLICATES\n")
        f.write("-" * 72 + "\n")
        f.write(f"INIT original rows: {len(init)}\n")
        f.write(f"INIT unique experimental configurations: {len(init_clean)}\n")
        f.write(f"SPLITS original rows: {len(split)}\n")
        f.write(f"SPLITS unique experimental configurations: {len(split_clean)}\n\n")

        f.write("CLEAN RESULTS - INITIALIZATION STABILITY\n")
        f.write("-" * 72 + "\n")
        for _, r in init_clean.iterrows():
            f.write(
                f"init_seed={int(r['init_seed'])} | split={int(r['outer_split_seed'])} "
                f"| valid_ctd={r['valid_ctd']:.12f} | test_ctd={r['test_ctd']:.12f}\n"
            )

        f.write("\nCLEAN RESULTS - SPLIT STABILITY\n")
        f.write("-" * 72 + "\n")
        for _, r in split_clean.iterrows():
            f.write(
                f"split={int(r['outer_split_seed'])} | init_seed={int(r['init_seed'])} "
                f"| test_events={int(r['test_events'])} | test_censored={int(r['test_censored'])} "
                f"| valid_ctd={r['valid_ctd']:.12f} | test_ctd={r['test_ctd']:.12f}\n"
            )

        f.write("\nDESCRIPTIVE SUMMARY\n")
        f.write("-" * 72 + "\n")
        for _, r in summary.iterrows():
            f.write(
                f"{r['experiment']}: n={int(r['n'])}, "
                f"mean={r['mean_test_ctd']:.6f}, "
                f"SD={r['sd_test_ctd_sample']:.6f}, "
                f"median={r['median_test_ctd']:.6f}, "
                f"IQR={r['iqr_test_ctd']:.6f}, "
                f"range={r['range_test_ctd']:.6f}\n"
            )

        f.write(f"\nSD split / SD initialization = {sd_ratio:.3f}\n\n")

        f.write("INTERPRETATION\n")
        f.write("-" * 72 + "\n")
        f.write(
            "The fixed DeepHit-KAN architecture is substantially more stable to "
            "parameter initialization than to the train/test data partition. "
            "Therefore, in this experiment, the main observed source of performance "
            "variability is the composition of the data split rather than the "
            "initial random initialization of the network.\n"
        )
        f.write(
            "\nNote: duplicate accidental reruns were not counted as additional "
            "independent observations. The first occurrence of each experimental "
            "configuration was retained, and all duplicates were documented in "
            "separate reports.\n"
        )

    print("=" * 90)
    print("STABILITY CLEANUP + SUMMARY COMPLETED")
    print("=" * 90)
    print(f"INIT:   {len(init)} rows -> {len(init_clean)} unique configurations")
    print(f"SPLITS: {len(split)} rows -> {len(split_clean)} unique configurations")
    print()
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print()
    print(f"SD(split) / SD(init) = {sd_ratio:.3f}")
    print()
    print("Files created:")
    for p in [
        init_clean_path,
        split_clean_path,
        rep_init_path,
        rep_split_path,
        summary_path,
        txt_path,
    ]:
        print(" -", p)

if __name__ == "__main__":
    main()
