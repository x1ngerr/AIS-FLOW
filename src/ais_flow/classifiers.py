from __future__ import annotations

from .config import CLASSIFIER_CONFIG, LIGHTGBM_PACKAGE
from .metrics import compute_all_metrics, format_metrics_string


class LightGBMTrainer:
    def __init__(self, X_test, y_test, print_every=20, verbose=True):
        self.X_test = X_test
        self.y_test = y_test
        self.print_every = print_every
        self.verbose = verbose
        self.history = []

    def train_and_evaluate(self, X_train, y_train):
        if LIGHTGBM_PACKAGE is None:
            raise ImportError("LightGBM is required. Install it with pip install lightgbm.")

        print(f"\nTraining samples: {len(X_train)}, Features: {X_train.shape[1]}")
        cfg = CLASSIFIER_CONFIG["lightgbm"].copy()
        n_estimators = cfg.pop("n_estimators")
        clf = LIGHTGBM_PACKAGE.LGBMClassifier(n_estimators=n_estimators, **cfg)

        def callback(env):
            iteration = env.iteration + 1
            if iteration % self.print_every == 0 or iteration == n_estimators:
                y_proba = env.model.predict(self.X_test, num_iteration=iteration)
                metrics = compute_all_metrics(
                    self.y_test,
                    (y_proba > 0.5).astype(int),
                    y_proba,
                )
                self.history.append(metrics)
                if self.verbose:
                    print(f"  Round {iteration:4d} | {format_metrics_string(metrics)}")

        clf.fit(X_train, y_train, callbacks=[callback])
        y_proba = clf.predict_proba(self.X_test)[:, 1]
        metrics = compute_all_metrics(self.y_test, clf.predict(self.X_test), y_proba)
        return metrics, clf
