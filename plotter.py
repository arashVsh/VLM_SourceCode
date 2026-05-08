import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd


# =========================================================
# Paper-friendly matplotlib settings
# =========================================================
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.size"] = 11
mpl.rcParams["axes.labelsize"] = 11
mpl.rcParams["axes.titlesize"] = 12
mpl.rcParams["legend.fontsize"] = 9
mpl.rcParams["xtick.labelsize"] = 10
mpl.rcParams["ytick.labelsize"] = 10


# =========================================================
# Input / output paths
# =========================================================
LOG_PATH = Path("hi.txt")  # change this if needed
OUT_PDF = Path("training_diagnostics_pgd_vitb16_cifar10.pdf")
OUT_PNG = Path("training_diagnostics_pgd_vitb16_cifar10.png")
OUT_CSV = Path("training_diagnostics_pgd_vitb16_cifar10.csv")


# =========================================================
# Log parser
# =========================================================
def parse_training_log(log_path: Path):
    text = log_path.read_text(encoding="utf-8", errors="ignore")

    train_pattern = re.compile(
        r"\[Epoch\s+(\d+)\]\s+TRAIN\s+"
        r"loss=([0-9.]+)\s+acc=([0-9.]+)\s+f1=([0-9.]+)\s+roc_auc=([0-9.]+)"
    )

    val_pattern = re.compile(
        r"\[Epoch\s+(\d+)\]\s+VAL\s+"
        r"loss=([0-9.]+)\s+acc=([0-9.]+)\s+f1=([0-9.]+)\s+roc_auc=([0-9.]+)\s+thr=([0-9.]+)"
    )

    test_pattern = re.compile(
        r"accuracy\s+:\s+([0-9.]+).*?"
        r"f1\s+:\s+([0-9.]+).*?"
        r"roc_auc\s+:\s+([0-9.]+).*?"
        r"tpr@5%fpr\s+:\s+([0-9.]+)",
        re.DOTALL,
    )

    train_rows = []
    for m in train_pattern.finditer(text):
        train_rows.append(
            {
                "epoch": int(m.group(1)),
                "train_loss": float(m.group(2)),
                "train_acc": float(m.group(3)),
                "train_f1": float(m.group(4)),
                "train_roc_auc": float(m.group(5)),
            }
        )

    val_rows = []
    for m in val_pattern.finditer(text):
        val_rows.append(
            {
                "epoch": int(m.group(1)),
                "val_loss": float(m.group(2)),
                "val_acc": float(m.group(3)),
                "val_f1": float(m.group(4)),
                "val_roc_auc": float(m.group(5)),
                "val_threshold": float(m.group(6)),
            }
        )

    if not train_rows or not val_rows:
        raise ValueError("Could not parse training/validation epoch lines from the log.")

    train_df = pd.DataFrame(train_rows)
    val_df = pd.DataFrame(val_rows)
    df = pd.merge(train_df, val_df, on="epoch", how="inner")

    test_metrics = None
    test_match = test_pattern.search(text)
    if test_match:
        test_metrics = {
            "test_accuracy": float(test_match.group(1)),
            "test_f1": float(test_match.group(2)),
            "test_roc_auc": float(test_match.group(3)),
            "test_tpr_at_5fpr": float(test_match.group(4)),
        }

    return df, test_metrics


# =========================================================
# Plotting
# =========================================================
def make_training_figure(df: pd.DataFrame, test_metrics: dict | None):
    best_idx = df["val_f1"].idxmax()
    best = df.loc[best_idx]
    best_epoch = int(best["epoch"])

    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.0))
    ax_loss, ax_auc, ax_f1, ax_thr = axes.flatten()

    # -----------------------------------------------------
    # 1) Loss curves
    # -----------------------------------------------------
    ax_loss.plot(df["epoch"], df["train_loss"], marker="o", markersize=3, linewidth=1.6, label="Train")
    ax_loss.plot(df["epoch"], df["val_loss"], marker="s", markersize=3, linewidth=1.6, label="Validation")
    ax_loss.axvline(best_epoch, linestyle="dashed", linewidth=1.0)
    ax_loss.set_title("(a) Optimization loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(frameon=False)
    ax_loss.grid(True, linewidth=0.3, alpha=0.5)

    # -----------------------------------------------------
    # 2) ROC-AUC curves
    # -----------------------------------------------------
    ax_auc.plot(df["epoch"], df["train_roc_auc"], marker="o", markersize=3, linewidth=1.6, label="Train")
    ax_auc.plot(df["epoch"], df["val_roc_auc"], marker="s", markersize=3, linewidth=1.6, label="Validation")
    ax_auc.axvline(best_epoch, linestyle="dashed", linewidth=1.0)
    ax_auc.set_title("(b) ROC-AUC")
    ax_auc.set_xlabel("Epoch")
    ax_auc.set_ylabel("ROC-AUC")
    ax_auc.set_ylim(0.85, 1.005)
    ax_auc.legend(frameon=False)
    ax_auc.grid(True, linewidth=0.3, alpha=0.5)

    # -----------------------------------------------------
    # 3) Accuracy and F1
    # -----------------------------------------------------
    ax_f1.plot(df["epoch"], df["val_acc"], marker="o", markersize=3, linewidth=1.6, label="Validation accuracy")
    ax_f1.plot(df["epoch"], df["val_f1"], marker="s", markersize=3, linewidth=1.6, label="Validation F1")
    ax_f1.axvline(best_epoch, linestyle="dashed", linewidth=1.0)
    ax_f1.scatter([best_epoch], [best["val_f1"]], s=45, zorder=3)
    ax_f1.set_title("(c) Validation classification metrics")
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Score")
    ax_f1.set_ylim(0.88, 0.965)
    ax_f1.legend(frameon=False)
    ax_f1.grid(True, linewidth=0.3, alpha=0.5)

    # -----------------------------------------------------
    # 4) Threshold and summary box
    # -----------------------------------------------------
    ax_thr.plot(df["epoch"], df["val_threshold"], marker="o", markersize=3, linewidth=1.6)
    ax_thr.axvline(best_epoch, linestyle="dashed", linewidth=1.0)
    ax_thr.set_title("(d) Selected validation threshold")
    ax_thr.set_xlabel("Epoch")
    ax_thr.set_ylabel("Threshold")
    ax_thr.grid(True, linewidth=0.3, alpha=0.5)

    summary_lines = [
        f"Best epoch: {best_epoch}",
        f"Val F1: {best['val_f1']:.4f}",
        f"Val ROC-AUC: {best['val_roc_auc']:.4f}",
    ]

    if test_metrics is not None:
        summary_lines.extend(
            [
                "",
                f"Test acc.: {test_metrics['test_accuracy']:.4f}",
                f"Test F1: {test_metrics['test_f1']:.4f}",
                f"Test ROC-AUC: {test_metrics['test_roc_auc']:.4f}",
                f"Test TPR@5%FPR: {test_metrics['test_tpr_at_5fpr']:.4f}",
            ]
        )

    ax_thr.text(
        0.03,
        0.97,
        "\n".join(summary_lines),
        transform=ax_thr.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.75"),
    )

    fig.suptitle("Training diagnostics for PGD detection on CIFAR-10 with ViT-B/16", y=1.02)
    fig.tight_layout()

    return fig


# =========================================================
# Main
# =========================================================
if __name__ == "__main__":
    df, test_metrics = parse_training_log(LOG_PATH)
    df.to_csv(OUT_CSV, index=False)

    fig = make_training_figure(df, test_metrics)

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")

    print(f"Saved CSV: {OUT_CSV}")
    print(f"Saved PDF: {OUT_PDF}")
    print(f"Saved PNG: {OUT_PNG}")

    best = df.loc[df["val_f1"].idxmax()]
    print("\nBest validation epoch:")
    print(best.to_string())

    if test_metrics:
        print("\nFinal test metrics:")
        for k, v in test_metrics.items():
            print(f"{k}: {v:.4f}")