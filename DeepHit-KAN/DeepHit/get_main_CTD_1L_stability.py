import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from class_DeepHit import Model_DeepHit
from utils_eval_CTD import ctd_index
from import_data import fit_normalizer, apply_normalizer


def f_get_minibatch(mb_size, data, label, time, mask1, mask2):
    idx = np.random.choice(len(data), mb_size, replace=False)
    return data[idx], label[idx], time[idx], mask1[idx], mask2[idx]


def get_network_settings(parser, init_seed=1):
    return {
        "num_layers_shared": parser["num_layers_shared"],
        "sum_nodes_shared": parser["sum_nodes_shared"],
        "mult_nodes_shared": parser["mult_nodes_shared"],
        "num_layers_CS": parser["num_layers_CS"],
        "sum_nodes_CS": parser["sum_nodes_CS"],
        "mult_nodes_CS": parser["mult_nodes_CS"],
        "grid": parser["grid"],
        "k": parser["k"],
        "grid_eps": parser["grid_eps"],
        "noise_scale": parser["noise_scale"],
        "grid_range": parser["grid_range"],
        "sparse_init": parser["sparse_init"],
        "mult_arity": parser["mult_arity"],
        "keep_prob": parser["keep_prob"],
        "seed": init_seed,
    }


def train_fixed_architecture(
    DATA,
    MASK,
    parser,
    run_dir,
    inner_split_seed,
    init_seed,
    iteration_override=None,
    validation_every=200,
):
    """
    Train one fixed KAN1L architecture.

    inner_split_seed controls only the inner train/validation partition.
    init_seed controls model initialization and training randomness.
    No random search is performed.
    """
    run_dir = Path(run_dir)
    models_dir = run_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(init_seed)
    torch.manual_seed(init_seed)
    random.seed(init_seed)

    data, time, label = DATA
    mask1, mask2 = MASK

    x_dim = data.shape[1]
    _, num_event, num_category = mask1.shape

    mb_size = int(parser["mb_size"])
    iteration = int(parser["iteration"] if iteration_override is None else iteration_override)
    lr_train = float(parser["lr_train"])
    alpha = float(parser["alpha"])
    beta = float(parser["beta"])
    gamma = float(parser["gamma"])

    input_dims = {
        "x_dim": x_dim,
        "num_Event": num_event,
        "num_Category": num_category,
    }

    model = Model_DeepHit(
        input_dims,
        get_network_settings(parser, init_seed=init_seed),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_train)

    (
        tr_data,
        va_data,
        tr_time,
        va_time,
        tr_label,
        va_label,
        tr_mask1,
        va_mask1,
        tr_mask2,
        va_mask2,
    ) = train_test_split(
        data,
        time,
        label,
        mask1,
        mask2,
        test_size=0.20,
        random_state=inner_split_seed,
    )

    normalizer = fit_normalizer(tr_data, norm_mode="standard")
    tr_data = apply_normalizer(tr_data, normalizer)
    va_data = apply_normalizer(va_data, normalizer)

    max_valid = -np.inf
    stop_flag = 0
    avg_loss = 0.0
    best_step = None

    model_path = models_dir / "model_best.pt"
    normalizer_path = models_dir / "normalizer_best.npz"

    grid_update_num = 10
    grid_update_stop = iteration // 2
    grid_update_freq = max(1, grid_update_stop // grid_update_num)

    print(
        f"TRAIN FIXED ARCH | inner_split_seed={inner_split_seed} "
        f"| init_seed={init_seed} | iterations={iteration}"
    )
    print("VALIDATION METRIC: Antolini C^td")

    for itr in range(iteration):
        if stop_flag >= 5:
            break

        x_mb, k_mb, t_mb, m1_mb, m2_mb = f_get_minibatch(
            mb_size,
            tr_data,
            tr_label,
            tr_time,
            tr_mask1,
            tr_mask2,
        )

        x_mb = torch.tensor(x_mb, dtype=torch.float32)
        k_mb = torch.tensor(k_mb, dtype=torch.float32)
        t_mb = torch.tensor(t_mb, dtype=torch.float32)
        m1_mb = torch.tensor(m1_mb, dtype=torch.float32)
        m2_mb = torch.tensor(m2_mb, dtype=torch.float32)

        if itr < grid_update_stop and itr % grid_update_freq == 0:
            grid_batch_size = min(256, len(tr_data))
            grid_idx = np.random.choice(
                len(tr_data), grid_batch_size, replace=False
            )
            grid_x = torch.tensor(
                tr_data[grid_idx], dtype=torch.float32
            )
            model.update_grids(grid_x)

        loss_curr = model.train_step(
            x_mb,
            t_mb,
            k_mb,
            m1_mb,
            m2_mb,
            alpha,
            beta,
            gamma,
            optimizer,
        )
        avg_loss += float(loss_curr)

        if (itr + 1) % validation_every == 0:
            avg_loss /= validation_every
            print(f"|| ITR: {itr + 1:04d} | Loss: {avg_loss:.4f}")
            avg_loss = 0.0

            va_x = torch.tensor(va_data, dtype=torch.float32)
            with torch.no_grad():
                pred = model.predict(va_x).cpu().numpy()

            va_ctd = np.zeros(num_event, dtype=float)
            for e in range(num_event):
                ci = ctd_index(
                    pred,
                    va_time[:, 0],
                    va_label[:, 0],
                    event=e + 1,
                )
                if not np.isfinite(ci) or ci < 0:
                    raise RuntimeError(
                        f"Invalid validation C^td: event={e + 1}, value={ci}"
                    )
                va_ctd[e] = ci

            tmp_valid = float(np.mean(va_ctd))

            if tmp_valid > max_valid:
                max_valid = tmp_valid
                best_step = itr + 1
                stop_flag = 0
                print(f"updated.... C^td = {tmp_valid:.6f}")

                torch.save(model.state_dict(), model_path)
                np.savez(
                    normalizer_path,
                    mode=normalizer["mode"],
                    offset=normalizer["offset"],
                    scale=normalizer["scale"],
                )
            else:
                stop_flag += 1

    if best_step is None or not model_path.exists() or not normalizer_path.exists():
        raise RuntimeError("No valid checkpoint was produced.")

    return {
        "best_valid_ctd": float(max_valid),
        "best_step": int(best_step),
        "model_path": str(model_path),
        "normalizer_path": str(normalizer_path),
        "inner_train_n": int(len(tr_data)),
        "inner_valid_n": int(len(va_data)),
    }
