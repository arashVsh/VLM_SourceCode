"""
Plot and summarize continual adaptive PGD detector-training results.

This script loads the files saved by adaptive_pgd_continual_cifar10.py and creates:

1. Summary CSV tables
2. Detector ROC-AUC across rounds
3. Detector accuracy across rounds
4. Detector TPR at threshold 0.5 across rounds
5. Detector FPR at threshold 0.5 across rounds
6. CLIP adversarial accuracy across rounds
7. CLIP attack success rate across rounds
8. Detector training loss across rounds
9. Detector training accuracy across rounds
10. ROC curves for all available rounds and attack types
11. Detector score histograms for selected or all rounds
12. Clean vs adversarial CLIP confidence histograms

Usage in Colab:
    from google.colab import drive
    drive.mount('/content/drive')

    !python plot_adaptive_pgd_results.py \
        --results_dir /content/drive/MyDrive/adaptive_pgd_results

Usage from terminal:
    python plot_adaptive_pgd_results.py --results_dir ./adaptive_pgd_results

The script saves figures into:
    RESULTS_DIR/plots
"""

import argparse
import json
import os
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score


# ============================================================
# Basic utilities
# ============================================================


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def save_current_figure(out_dir: Path, name: str, save_pdf: bool = True, save_png: bool = True, dpi: int = 300):
    """Save the current matplotlib figure as a separate diagram file."""
    if save_pdf:
        plt.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    if save_png:
        plt.savefig(out_dir / f"{name}.png", dpi=dpi, bbox_inches="tight")


def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def load_metrics(results_dir: Path) -> pd.DataFrame:
    metrics_path = results_dir / "metrics_by_round.csv"
    require_file(metrics_path)
    df = pd.read_csv(metrics_path)

    required_cols = {
        "round",
        "attack_type",
        "detector_acc",
        "detector_auc",
        "detector_fpr_at_0_5",
        "detector_tpr_at_0_5",
        "clip_clean_acc",
        "clip_adv_acc",
        "clip_attack_success_rate",
    }
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"metrics_by_round.csv is missing columns: {sorted(missing)}")

    df = df.sort_values(["attack_type", "round"]).reset_index(drop=True)
    return df


def load_training_history(results_dir: Path) -> Optional[pd.DataFrame]:
    path = results_dir / "detector_training_history.csv"
    if not path.exists():
        print(f"Warning: training history file not found: {path}")
        return None
    return pd.read_csv(path)


def load_config(results_dir: Path) -> Optional[dict]:
    path = results_dir / "config.json"
    if not path.exists():
        print(f"Warning: config file not found: {path}")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_raw_output_files(results_dir: Path) -> List[Path]:
    return sorted(results_dir.glob("round_*_*_raw_outputs.npz"))


def parse_round_and_attack_type(path: Path):
    # Expected format: round_5_adaptive_raw_outputs.npz
    stem = path.stem
    parts = stem.split("_")
    round_idx = int(parts[1])
    attack_type = parts[2]
    return round_idx, attack_type


# ============================================================
# Summary tables
# ============================================================


def save_summary_tables(df: pd.DataFrame, out_dir: Path):
    summary_cols = [
        "round",
        "attack_type",
        "detector_auc",
        "detector_acc",
        "detector_tpr_at_0_5",
        "detector_fpr_at_0_5",
        "clip_clean_acc",
        "clip_adv_acc",
        "clip_attack_success_rate",
    ]

    summary = df[summary_cols].copy()
    summary.to_csv(out_dir / "summary_metrics.csv", index=False)

    rounded = summary.copy()
    numeric_cols = rounded.select_dtypes(include=[np.number]).columns
    rounded[numeric_cols] = rounded[numeric_cols].round(4)
    rounded.to_csv(out_dir / "summary_metrics_rounded.csv", index=False)

    latest_round = int(df["round"].max())
    latest = df[df["round"] == latest_round][summary_cols].copy()
    latest.to_csv(out_dir / "latest_round_summary.csv", index=False)

    print("\n=== Full summary ===")
    print(rounded.to_string(index=False))

    print(f"\n=== Latest round summary: round {latest_round} ===")
    print(latest.round(4).to_string(index=False))


# ============================================================
# Main line plots
# ============================================================


def plot_metric_by_round(
    df: pd.DataFrame,
    out_dir: Path,
    metric: str,
    ylabel: str,
    title: str,
    filename: str,
):
    plt.figure(figsize=(7, 5))

    for attack_type in sorted(df["attack_type"].unique()):
        sub = df[df["attack_type"] == attack_type].sort_values("round")
        plt.plot(sub["round"], sub[metric], marker="o", label=attack_type)

    plt.xlabel("Continual training round")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    save_current_figure(out_dir, filename)
    plt.show()


def make_main_metric_plots(df: pd.DataFrame, out_dir: Path):
    plot_metric_by_round(
        df,
        out_dir,
        metric="detector_auc",
        ylabel="Detector ROC-AUC",
        title="Detector ROC-AUC across continual adaptive training rounds",
        filename="detector_auc_by_round",
    )

    plot_metric_by_round(
        df,
        out_dir,
        metric="detector_acc",
        ylabel="Detector accuracy",
        title="Detector accuracy across continual adaptive training rounds",
        filename="detector_accuracy_by_round",
    )

    plot_metric_by_round(
        df,
        out_dir,
        metric="detector_tpr_at_0_5",
        ylabel="TPR at threshold 0.5",
        title="Detector TPR across continual adaptive training rounds",
        filename="detector_tpr_by_round",
    )

    plot_metric_by_round(
        df,
        out_dir,
        metric="detector_fpr_at_0_5",
        ylabel="FPR at threshold 0.5",
        title="Detector FPR across continual adaptive training rounds",
        filename="detector_fpr_by_round",
    )

    plot_metric_by_round(
        df,
        out_dir,
        metric="clip_adv_acc",
        ylabel="CLIP adversarial accuracy",
        title="CLIP adversarial accuracy across rounds",
        filename="clip_adv_accuracy_by_round",
    )

    plot_metric_by_round(
        df,
        out_dir,
        metric="clip_attack_success_rate",
        ylabel="Attack success rate",
        title="PGD attack success across continual adaptive training rounds",
        filename="clip_attack_success_by_round",
    )


# ============================================================
# Training history plots
# ============================================================


def plot_training_history(train_df: Optional[pd.DataFrame], out_dir: Path):
    if train_df is None:
        return

    required = {"round", "epoch", "detector_train_loss", "detector_train_acc"}
    missing = required.difference(train_df.columns)
    if missing:
        print(f"Warning: detector_training_history.csv is missing columns: {sorted(missing)}")
        return

    train_df = train_df.copy().reset_index(drop=True)
    train_df["global_epoch"] = np.arange(1, len(train_df) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(train_df["global_epoch"], train_df["detector_train_loss"], marker="o")
    plt.xlabel("Training epoch index")
    plt.ylabel("Detector training loss")
    plt.title("Detector training loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_current_figure(out_dir, "detector_training_loss")
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(train_df["global_epoch"], train_df["detector_train_acc"], marker="o")
    plt.xlabel("Training epoch index")
    plt.ylabel("Detector training accuracy")
    plt.title("Detector training accuracy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_current_figure(out_dir, "detector_training_accuracy")
    plt.show()

    plt.figure(figsize=(8, 5))
    for round_idx in sorted(train_df["round"].unique()):
        sub = train_df[train_df["round"] == round_idx]
        plt.plot(sub["epoch"], sub["detector_train_loss"], marker="o", label=f"Round {round_idx}")
    plt.xlabel("Epoch within round")
    plt.ylabel("Detector training loss")
    plt.title("Detector training loss by continual round")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    save_current_figure(out_dir, "detector_training_loss_by_round")
    plt.show()


# ============================================================
# Raw-output plots
# ============================================================


def plot_roc_for_raw_file(raw_path: Path, out_dir: Path):
    round_idx, attack_type = parse_round_and_attack_type(raw_path)
    raw = np.load(raw_path)

    labels = raw["detector_labels"]
    scores = raw["detector_scores"]

    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"ROC curve, round {round_idx}, {attack_type} PGD")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    save_current_figure(out_dir, f"roc_round_{round_idx}_{attack_type}")
    plt.show()


def plot_all_rocs_together(raw_files: List[Path], out_dir: Path, attack_type_filter: str):
    selected = []
    for path in raw_files:
        round_idx, attack_type = parse_round_and_attack_type(path)
        if attack_type == attack_type_filter:
            selected.append((round_idx, attack_type, path))

    if not selected:
        print(f"No raw files found for attack type: {attack_type_filter}")
        return

    selected = sorted(selected, key=lambda x: x[0])

    plt.figure(figsize=(7, 6))
    for round_idx, attack_type, path in selected:
        raw = np.load(path)
        labels = raw["detector_labels"]
        scores = raw["detector_scores"]
        fpr, tpr, _ = roc_curve(labels, scores)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"Round {round_idx}, AUC={roc_auc:.3f}")

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"ROC curves across rounds, {attack_type_filter} PGD")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    save_current_figure(out_dir, f"roc_all_rounds_{attack_type_filter}")
    plt.show()


def plot_precision_recall_for_raw_file(raw_path: Path, out_dir: Path):
    round_idx, attack_type = parse_round_and_attack_type(raw_path)
    raw = np.load(raw_path)

    labels = raw["detector_labels"]
    scores = raw["detector_scores"]

    precision, recall, _ = precision_recall_curve(labels, scores)
    ap = average_precision_score(labels, scores)

    plt.figure(figsize=(6, 6))
    plt.plot(recall, precision, label=f"AP = {ap:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-recall curve, round {round_idx}, {attack_type} PGD")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    save_current_figure(out_dir, f"precision_recall_round_{round_idx}_{attack_type}")
    plt.show()


def plot_detector_score_histogram(raw_path: Path, out_dir: Path):
    round_idx, attack_type = parse_round_and_attack_type(raw_path)
    raw = np.load(raw_path)

    labels = raw["detector_labels"]
    scores = raw["detector_scores"]

    clean_scores = scores[labels == 0]
    adv_scores = scores[labels == 1]

    plt.figure(figsize=(7, 5))
    plt.hist(clean_scores, bins=40, alpha=0.6, label="Clean")
    plt.hist(adv_scores, bins=40, alpha=0.6, label=f"{attack_type} PGD")
    plt.xlabel("Detector adversarial probability")
    plt.ylabel("Count")
    plt.title(f"Detector score distribution, round {round_idx}, {attack_type} PGD")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    save_current_figure(out_dir, f"detector_score_hist_round_{round_idx}_{attack_type}")
    plt.show()


def plot_clip_confidence_histogram(raw_path: Path, out_dir: Path):
    round_idx, attack_type = parse_round_and_attack_type(raw_path)
    raw = np.load(raw_path)

    clean_conf = raw["clip_conf_clean"]
    adv_conf = raw["clip_conf_adv"]

    plt.figure(figsize=(7, 5))
    plt.hist(clean_conf, bins=40, alpha=0.6, label="Clean")
    plt.hist(adv_conf, bins=40, alpha=0.6, label=f"{attack_type} PGD")
    plt.xlabel("CLIP maximum softmax probability")
    plt.ylabel("Count")
    plt.title(f"CLIP confidence distribution, round {round_idx}, {attack_type} PGD")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    save_current_figure(out_dir, f"clip_confidence_hist_round_{round_idx}_{attack_type}")
    plt.show()


def make_raw_output_plots(raw_files: List[Path], out_dir: Path, plot_all_rounds: bool, selected_round: Optional[int]):
    if not raw_files:
        print("Warning: no raw .npz output files found. Skipping ROC and histogram plots.")
        return

    print("\nRaw output files found:")
    for path in raw_files:
        print(f"  {path.name}")

    attack_types = sorted(set(parse_round_and_attack_type(path)[1] for path in raw_files))
    for attack_type in attack_types:
        plot_all_rocs_together(raw_files, out_dir, attack_type_filter=attack_type)

    if plot_all_rounds:
        files_to_plot = raw_files
    else:
        if selected_round is None:
            available_rounds = [parse_round_and_attack_type(path)[0] for path in raw_files]
            selected_round = max(available_rounds)
        files_to_plot = [path for path in raw_files if parse_round_and_attack_type(path)[0] == selected_round]

    for path in files_to_plot:
        plot_roc_for_raw_file(path, out_dir)
        plot_precision_recall_for_raw_file(path, out_dir)
        plot_detector_score_histogram(path, out_dir)
        plot_clip_confidence_histogram(path, out_dir)


# ============================================================
# Optional LaTeX table export
# ============================================================


def export_latex_table(df: pd.DataFrame, out_dir: Path):
    cols = [
        "round",
        "attack_type",
        "detector_auc",
        "detector_acc",
        "detector_tpr_at_0_5",
        "detector_fpr_at_0_5",
        "clip_attack_success_rate",
    ]
    table = df[cols].copy()

    rename = {
        "round": "Round",
        "attack_type": "Attack",
        "detector_auc": "AUC",
        "detector_acc": "Acc.",
        "detector_tpr_at_0_5": "TPR",
        "detector_fpr_at_0_5": "FPR",
        "clip_attack_success_rate": "ASR",
    }
    table = table.rename(columns=rename)

    numeric_cols = table.select_dtypes(include=[np.number]).columns
    table[numeric_cols] = table[numeric_cols].round(4)

    latex = table.to_latex(index=False, escape=False)
    with open(out_dir / "summary_metrics_table.tex", "w", encoding="utf-8") as f:
        f.write(latex)


# ============================================================
# Main
# ============================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="./adaptive_pgd_results")
    parser.add_argument("--plots_dir", type=str, default=None)
    parser.add_argument("--selected_round", type=int, default=None)
    parser.add_argument("--plot_all_rounds", action="store_true")
    parser.add_argument("--no_show", action="store_true", help="Save plots without displaying them interactively.")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--pdf_only",
        action="store_true",
        help="Save each diagram separately as PDF only, without PNG copies.",
    )

    # parse_known_args makes this safe inside Jupyter/Colab too.
    args, unknown_args = parser.parse_known_args()
    if unknown_args:
        print(f"Ignoring unknown arguments injected by the environment: {unknown_args}")

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory does not exist: {results_dir}")

    plots_dir = Path(args.plots_dir) if args.plots_dir is not None else results_dir / "plots"
    ensure_dir(plots_dir)

    print(f"Loading results from: {results_dir}")
    print(f"Saving plots to: {plots_dir}")
    if args.pdf_only:
        print("PDF-only mode is enabled. Each diagram will be saved separately as a .pdf file.")

    if args.no_show:
        # Avoid opening many interactive windows when running as a batch job.
        plt.ioff()

    config = load_config(results_dir)
    if config is not None:
        print("\n=== Config summary ===")
        attack_cfg = config.get("attack_cfg", {})
        train_cfg = config.get("train_cfg", {})
        print("Attack config:", attack_cfg)
        print("Train config:", train_cfg)

    df = load_metrics(results_dir)
    train_df = load_training_history(results_dir)
    raw_files = list_raw_output_files(results_dir)

    # Configure global save behavior.
    global save_current_figure
    original_save_current_figure = save_current_figure

    def save_current_figure(out_dir: Path, name: str, save_pdf: bool = True, save_png: bool = True, dpi: int = 300):
        if args.pdf_only:
            original_save_current_figure(out_dir, name, save_pdf=True, save_png=False, dpi=args.dpi)
        else:
            original_save_current_figure(out_dir, name, save_pdf=True, save_png=True, dpi=args.dpi)

    save_summary_tables(df, plots_dir)
    export_latex_table(df, plots_dir)

    make_main_metric_plots(df, plots_dir)
    plot_training_history(train_df, plots_dir)
    make_raw_output_plots(
        raw_files=raw_files,
        out_dir=plots_dir,
        plot_all_rounds=args.plot_all_rounds,
        selected_round=args.selected_round,
    )

    print("\nDone.")
    print(f"Figures saved in: {plots_dir}")
    print("Useful outputs:")
    print(f"  {plots_dir / 'summary_metrics.csv'}")
    print(f"  {plots_dir / 'summary_metrics_rounded.csv'}")
    print(f"  {plots_dir / 'latest_round_summary.csv'}")
    print(f"  {plots_dir / 'summary_metrics_table.tex'}")
    print(f"  {plots_dir / 'detector_auc_by_round.pdf'}")
    if not args.pdf_only:
        print(f"  {plots_dir / 'detector_auc_by_round.png'}")


if __name__ == "__main__":
    main()
