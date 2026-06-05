from __future__ import annotations

import os

import joblib

from .classifiers import LightGBMTrainer
from .config import PRINT_EVERY_N_ROUNDS
from .metrics import format_metrics_string
from .reporting import print_comparison_table, save_all_results
from .utils import set_global_seed
from .vime import VIME


def save_lightgbm_classifier(model, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "lightgbm_classifier.joblib")
    joblib.dump(model, model_path)
    print(f"[OK] LightGBM classifier saved to: {model_path}")
    return model_path


def run_single_experiment(
    X_train,
    X_test,
    y_train,
    y_test,
    X_unlabeled,
    vime_config,
    output_dir,
    run_tag="",
    seed=42,
    print_every=PRINT_EVERY_N_ROUNDS,
    verbose=True,
):
    set_global_seed(seed)
    print("\n" + "=" * 60)
    print(f"  Run: {run_tag}" if run_tag else "  Single experiment")
    print(
        f"  VIME params: p_m={vime_config['p_m']} | "
        f"alpha={vime_config['alpha']} | "
        f"beta={vime_config['beta']} | "
        f"K={vime_config['K']}"
    )
    print("=" * 60)

    vime = VIME(
        input_dim=X_train.shape[1],
        hidden_dim=vime_config.get("hidden_dim", 256),
        latent_dim=vime_config.get("latent_dim", 64),
        p_m=vime_config["p_m"],
        alpha=vime_config["alpha"],
        beta=vime_config["beta"],
        K=vime_config["K"],
        learning_rate=vime_config.get("learning_rate", 1e-3),
        batch_size=vime_config.get("batch_size", 64),
        pretrain_epochs=vime_config.get("pretrain_epochs", 100),
        semisup_epochs=vime_config.get("semisup_epochs", 50),
        feature_mode=vime_config.get("feature_mode", "concat"),
        early_stopping_patience=vime_config.get("early_stopping_patience", 30),
        verbose=verbose,
    )

    vime.train_self_supervised(X_train, X_val=X_test)
    vime.train_semi_supervised(X_train, y_train, X_unlabeled=X_unlabeled)

    X_train_feat = vime.get_features(X_train)
    X_test_feat = vime.get_features(X_test)
    print(
        f"\n  Feature shape: {X_train_feat.shape[1]} dims, "
        f"mode={vime_config.get('feature_mode', 'concat')}"
    )

    print("\n" + "=" * 60)
    print("  Classifier: LIGHTGBM")
    print("=" * 60)
    trainer = LightGBMTrainer(
        X_test_feat,
        y_test,
        print_every=print_every,
        verbose=verbose,
    )
    metrics, model = trainer.train_and_evaluate(X_train_feat, y_train)
    result = {
        "run_tag": run_tag,
        "classifier": "lightgbm",
        "p_m": vime_config["p_m"],
        "alpha": vime_config["alpha"],
        "beta": vime_config["beta"],
        "K": vime_config["K"],
        **metrics,
    }
    print(f"\n  [OK] LIGHTGBM final: {format_metrics_string(metrics)}")
    save_lightgbm_classifier(model, output_dir)
    vime.cleanup()
    save_all_results([result], output_dir, suffix=run_tag)
    print_comparison_table([result])
    return [result]
