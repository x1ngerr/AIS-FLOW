from __future__ import annotations

import argparse
from pathlib import Path

from .config import OUTPUT_DIR, VIME_CONFIG, load_lightgbm
from .data import load_and_preprocess_data
from .experiments import run_single_experiment
from .utils import set_global_seed


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_LABELED_DATA = PACKAGE_ROOT / "second-select-7.csv"
DEFAULT_FEATURE_COLUMNS = "NIHSS,FR-CRP,Lym-Z,ALT,SIRI,AISI,IBI"
DEFAULT_LABEL_COLUMN = "Prognosis"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the AIS FLOW VIME representation and LightGBM pipeline."
    )
    parser.add_argument(
        "--labeled-data",
        default=str(DEFAULT_LABELED_DATA),
        help="CSV or Excel file containing labeled samples.",
    )
    parser.add_argument(
        "--unlabeled-data",
        default=None,
        help="Optional CSV or Excel file containing unlabeled samples.",
    )
    parser.add_argument(
        "--label-column",
        default=DEFAULT_LABEL_COLUMN,
        help="Name of the binary outcome label column.",
    )
    parser.add_argument(
        "--feature-columns",
        default=DEFAULT_FEATURE_COLUMNS,
        help="Comma separated feature columns.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--hidden-dim", type=int, default=VIME_CONFIG["hidden_dim"])
    parser.add_argument("--latent-dim", type=int, default=VIME_CONFIG["latent_dim"])
    parser.add_argument(
        "--learning-rate", type=float, default=VIME_CONFIG["learning_rate"]
    )
    parser.add_argument("--batch-size", type=int, default=VIME_CONFIG["batch_size"])
    parser.add_argument(
        "--pretrain-epochs", type=int, default=VIME_CONFIG["pretrain_epochs"]
    )
    parser.add_argument(
        "--semisup-epochs", type=int, default=VIME_CONFIG["semisup_epochs"]
    )
    parser.add_argument(
        "--feature-mode",
        choices=["original", "encode", "concat"],
        default=VIME_CONFIG["feature_mode"],
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=VIME_CONFIG["early_stopping_patience"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print-every", type=int, default=20)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a short LightGBM training pass on the bundled cohort file.",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def build_vime_config(args: argparse.Namespace) -> dict:
    return {
        **VIME_CONFIG,
        "hidden_dim": args.hidden_dim,
        "latent_dim": args.latent_dim,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "pretrain_epochs": args.pretrain_epochs,
        "semisup_epochs": args.semisup_epochs,
        "feature_mode": args.feature_mode,
        "early_stopping_patience": args.early_stopping_patience,
    }


def apply_smoke_defaults(args: argparse.Namespace) -> argparse.Namespace:
    args.labeled_data = str(DEFAULT_LABELED_DATA)
    args.label_column = DEFAULT_LABEL_COLUMN
    args.feature_columns = DEFAULT_FEATURE_COLUMNS
    args.unlabeled_data = None
    args.output_dir = "results/smoke_test"
    args.pretrain_epochs = 2
    args.semisup_epochs = 2
    args.batch_size = 64
    args.hidden_dim = 32
    args.latent_dim = 8
    args.print_every = 20
    return args


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.smoke_test:
        args = apply_smoke_defaults(args)

    set_global_seed(args.seed)
    lightgbm_package = load_lightgbm(verbose=True)
    if lightgbm_package is None:
        print("[ERROR] LightGBM is required. Install it with pip install lightgbm.")
        return 2
    vime_config = build_vime_config(args)

    X_train, X_test, y_train, y_test, X_unlabeled, _ = load_and_preprocess_data(
        labeled_path=args.labeled_data,
        unlabeled_path=args.unlabeled_data,
        test_size=args.test_size,
        label_column=args.label_column,
        feature_columns=args.feature_columns,
        random_state=args.seed,
    )

    run_single_experiment(
        X_train,
        X_test,
        y_train,
        y_test,
        X_unlabeled,
        vime_config=vime_config,
        output_dir=args.output_dir,
        seed=args.seed,
        print_every=args.print_every,
        verbose=not args.quiet,
    )
    print("\n[OK] All done")
    return 0
