import inspect
import json
import os

print("=" * 100)
print("PRECHECK ESTABILIDAD TFM")
print("=" * 100)

try:
    import get_main_CTD_1L as gm
    print("\n[OK] import get_main_CTD_1L")
    print("get_valid_performance:", inspect.signature(gm.get_valid_performance))
    print("get_network_settings:", inspect.signature(gm.get_network_settings))
    src = inspect.getsource(gm.get_valid_performance).replace(" ", "")
    print("usa train_test_split:", "train_test_split" in src)
    print("usa random_state=seed:", "random_state=seed" in src)
    print("usa torch.manual_seed(seed):", "torch.manual_seed(seed)" in src)
    print("usa np.random.seed(seed):", "np.random.seed(seed)" in src)
except Exception as e:
    print("\n[ERROR] get_main_CTD_1L:", repr(e))

try:
    import utils_eval_CTD as ue
    print("\n[OK] import utils_eval_CTD")
    print("ctd_index:", inspect.signature(ue.ctd_index))
except Exception as e:
    print("\n[ERROR] utils_eval_CTD:", repr(e))

try:
    from class_DeepHit import Model_DeepHit
    print("\n[OK] class_DeepHit.Model_DeepHit")
    print("Model_DeepHit.__init__:", inspect.signature(Model_DeepHit.__init__))
except Exception as e:
    print("\n[ERROR] class_DeepHit:", repr(e))

try:
    import import_data as impt
    print("\n[OK] import_data")
    print("import_dataset_METABRIC:", inspect.signature(impt.import_dataset_METABRIC))
    if hasattr(impt, "fit_normalizer"):
        print("fit_normalizer:", inspect.signature(impt.fit_normalizer))
    if hasattr(impt, "apply_normalizer"):
        print("apply_normalizer:", inspect.signature(impt.apply_normalizer))
except Exception as e:
    print("\n[ERROR] import_data:", repr(e))

print("\n" + "=" * 100)
print("HIPERPARÁMETROS KAN1L GUARDADOS")
print("=" * 100)

candidate_dirs = [
    os.path.join("METABRIC", "results_KAN1L_CTD"),
    os.path.join("METABRIC", "results_CTD_1L"),
    os.path.join("METABRIC", "results"),
]

found = False
for base in candidate_dirs:
    if not os.path.isdir(base):
        continue
    print("\nDirectorio:", base)
    for outer in range(5):
        hp = os.path.join(base, f"itr_{outer}", "hyperparameters_log.json")
        if os.path.isfile(hp):
            found = True
            print(f"\nOUTER {outer}: {hp}")
            try:
                with open(hp, "r", encoding="utf-8") as f:
                    d = json.load(f)
                for k, v in d.items():
                    print(f"  {k}: {v}")
            except Exception as e:
                print("  ERROR:", repr(e))

if not found:
    print("\n[AVISO] No encontré hyperparameters_log.json en las rutas habituales.")

print("\n" + "=" * 100)
print("FIN PRECHECK")
print("=" * 100)
