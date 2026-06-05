from __future__ import annotations

USE_CPU_ONLY = True
PRINT_EVERY_N_ROUNDS = 20

VIME_CONFIG = {
    "K": 3,
    "alpha": 1.0,
    "batch_size": 64,
    "beta": 1.0,
    "early_stopping_patience": 30,
    "feature_mode": "concat",
    "hidden_dim": 256,
    "latent_dim": 64,
    "learning_rate": 0.001,
    "p_m": 0.4,
    "pretrain_epochs": 100,
    "semisup_epochs": 50,
}

CLASSIFIER_CONFIG = {
    "lightgbm": {
        "n_estimators": 800,
        "learning_rate": 0.05,
        "max_depth": 7,
        "num_leaves": 63,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": 1,
    }
}

OUTPUT_DIR = "results/final_results"


def load_lightgbm(verbose: bool = False):
    try:
        import lightgbm as lgb
    except ImportError:
        if verbose:
            print("[INFO] LightGBM unavailable")
        return None
    if verbose:
        print("[OK] LightGBM available")
    return lgb


LIGHTGBM_PACKAGE = load_lightgbm(verbose=False)
