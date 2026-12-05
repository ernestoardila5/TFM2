import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

import import_data as impt
from class_DeepHit import Model_DeepHit
from utils_eval_CTD import ctd_index
from get_main_CTD_1L_stability import (
    get_network_settings,
    train_fixed_architecture,
)


def parse_int_list(text):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def load_normalizer(path):
    z = np.load(path)
    return {
        "mode": str(z["mode"]),
        "offset": z["offset"],
        "scale": z["scale"],
    }


def load_architecture(arch_id, results_root):
    hp_path = Path(results_root) / f"itr_{arch_id}" / "hyperparameters_log.json"
    if not hp_path.exists():
        raise FileNotFoundError(hp_path)

    with hp_path.open("r", encoding="utf-8") as f:
        parser = json.load(f)

    return parser, hp_path


def evaluate_outer_test(
    parser,
    model_path,
    normalizer_path,
    te_data,
    te_time,
    te_label,
    x_dim,
    num_event,
    num_category,
    init_seed,
):
    input_dims = {
        "x_dim": x_dim,
        "num_Event": num_event,
        "num_Category": num_category,
    }

    model = Model_DeepHit(
        input_dims,
        get_network_settings(parser, init_seed=init_seed),
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    normalizer = load_normalizer(normalizer_path)
    te_norm = impt.apply_normalizer(te_data, normalizer)
    te_x = torch.tensor(te_norm, dtype=torch.float32)

    with torch.no_grad():
        pred = model.predict(te_x).cpu().numpy()

    event_scores = []
    for e in range(num_event):
        ci = ctd_index(
            pred,
            te_time[:, 0],
            te_label[:, 0],
            event=e + 1,
        )
        event_scores.append(float(ci))

    return float(np.mean(event_scores)), event_scores


def append_row(csv_path, fieldnames, row):
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser(
        description="Fixed-architecture KAN1L stability experiment."
    )
    ap.add_argument(
        "--archs",
        default="2",
        help="Architecture IDs from old winners, e.g. 2 or 0,1,2,3,4",
    )
    ap.add_argument(
        "--split-seeds",
        default="1234",
        help="OUTER split seeds, comma-separated.",
    )
    ap.add_argument(
        "--init-seeds",
        default="7001,7002",
        help="Initialization/training seeds, comma-separated.",
    )
    ap.add_argument(
        "--iterations",
        type=int,
        default=1000,
        help="Training steps. Use 1000 for smoke, 8000 for final.",
    )
    ap.add_argument(
        "--results-root",
        default="METABRIC/results_KAN1L_CTD",
        help="Folder containing old winner hyperparameter JSONs.",
    )
    ap.add_argument(
        "--out-root",
        default="METABRIC/stability_KAN1L",
        help="New output root. Original results are never overwritten.",
    )
    args = ap.parse_args()

    arch_ids = parse_int_list(args.archs)
    split_seeds = parse_int_list(args.split_seeds)
    init_seeds = parse_int_list(args.init_seeds)

    x_dim, DATA, MASK = impt.import_dataset_METABRIC()
    data, time, label = DATA
    mask1, mask2 = MASK

    n = len(data)
    num_event = mask1.shape[1]
    num_category = mask1.shape[2]
    all_idx = np.arange(n)

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "stability_results.csv"

    fieldnames = [
        "architecture_id",
        "outer_split_seed",
        "inner_split_seed",
        "init_seed",
        "iterations_requested",
        "development_n",
        "test_n",
        "test_events",
        "test_censored",
        "best_step",
        "valid_ctd",
        "test_ctd",
        "model_path",
        "normalizer_path",
    ]

    print("=" * 110)
    print("KAN1L FIXED-ARCHITECTURE STABILITY")
    print("=" * 110)
    print("Architectures:", arch_ids)
    print("Outer split seeds:", split_seeds)
    print("Init seeds:", init_seeds)
    print("Iterations:", args.iterations)
    print("Output:", out_root)
    print("=" * 110)

    for arch_id in arch_ids:
        parser, hp_path = load_architecture(arch_id, args.results_root)
        print(f"\nARCHITECTURE {arch_id} loaded from {hp_path}")
        print(json.dumps(parser, indent=2))

        parser = dict(parser)

        for split_seed in split_seeds:
            dev_idx, test_idx = train_test_split(
                all_idx,
                test_size=0.20,
                random_state=split_seed,
            )

            tr_data = data[dev_idx]
            te_data = data[test_idx]
            tr_time = time[dev_idx]
            te_time = time[test_idx]
            tr_label = label[dev_idx]
            te_label = label[test_idx]
            tr_mask1 = mask1[dev_idx]
            tr_mask2 = mask2[dev_idx]

            test_events = int(np.sum(te_label[:, 0] > 0))
            test_censored = int(np.sum(te_label[:, 0] == 0))

            inner_split_seed = 100000 + split_seed

            print("\n" + "-" * 110)
            print(
                f"ARCH={arch_id} | OUTER_SPLIT={split_seed} "
                f"| dev={len(dev_idx)} test={len(test_idx)} "
                f"| test events={test_events} censored={test_censored}"
            )
            print("-" * 110)

            for init_seed in init_seeds:
                run_dir = (
                    out_root
                    / f"arch_{arch_id}"
                    / f"split_{split_seed}"
                    / f"init_{init_seed}"
                )
                run_dir.mkdir(parents=True, exist_ok=True)

                parser_run = dict(parser)
                parser_run["out_path"] = str(run_dir)

                config = {
                    "architecture_id": arch_id,
                    "source_hyperparameters": str(hp_path),
                    "outer_split_seed": split_seed,
                    "inner_split_seed": inner_split_seed,
                    "init_seed": init_seed,
                    "iterations_requested": args.iterations,
                    "fixed_parser": parser_run,
                }
                with (run_dir / "run_config.json").open(
                    "w", encoding="utf-8"
                ) as f:
                    json.dump(config, f, indent=2)

                train_info = train_fixed_architecture(
                    DATA=(tr_data, tr_time, tr_label),
                    MASK=(tr_mask1, tr_mask2),
                    parser=parser_run,
                    run_dir=run_dir,
                    inner_split_seed=inner_split_seed,
                    init_seed=init_seed,
                    iteration_override=args.iterations,
                )

                test_ctd, event_scores = evaluate_outer_test(
                    parser=parser_run,
                    model_path=train_info["model_path"],
                    normalizer_path=train_info["normalizer_path"],
                    te_data=te_data,
                    te_time=te_time,
                    te_label=te_label,
                    x_dim=x_dim,
                    num_event=num_event,
                    num_category=num_category,
                    init_seed=init_seed,
                )

                row = {
                    "architecture_id": arch_id,
                    "outer_split_seed": split_seed,
                    "inner_split_seed": inner_split_seed,
                    "init_seed": init_seed,
                    "iterations_requested": args.iterations,
                    "development_n": len(dev_idx),
                    "test_n": len(test_idx),
                    "test_events": test_events,
                    "test_censored": test_censored,
                    "best_step": train_info["best_step"],
                    "valid_ctd": f'{train_info["best_valid_ctd"]:.12f}',
                    "test_ctd": f"{test_ctd:.12f}",
                    "model_path": train_info["model_path"],
                    "normalizer_path": train_info["normalizer_path"],
                }
                append_row(csv_path, fieldnames, row)

                print(
                    f"\nRESULT | arch={arch_id} split={split_seed} "
                    f"init={init_seed} | valid Ctd="
                    f'{train_info["best_valid_ctd"]:.6f} '
                    f"| test Ctd={test_ctd:.6f}"
                )

    print("\n" + "=" * 110)
    print("DONE")
    print("CSV:", csv_path)
    print("=" * 110)


if __name__ == "__main__":
    main()
