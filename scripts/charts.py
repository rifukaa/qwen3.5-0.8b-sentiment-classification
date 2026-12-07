import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt

def read_csv_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def count_correct_wrong(rows, keyword: str):
    filtered = [r for r in rows if keyword in r["stage"].lower()]
    correct = sum(1 for r in filtered if int(float(r["is_correct"])) == 1)
    wrong = len(filtered) - correct
    return correct, wrong

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = read_csv_rows(in_dir / "summary_benchmark.csv")
    loss_rows = read_csv_rows(in_dir / "loss_history.csv")
    detail_rows = read_csv_rows(in_dir / "detail_benchmark.csv")

    # Bar Chart
    stages = [r["stage"] for r in summary_rows]
    acc_vals = [float(r["accuracy"]) for r in summary_rows]
    f1_vals = [float(r["f1_weighted"]) for r in summary_rows]

    x = list(range(len(stages)))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bars1 = ax.bar([i - width / 2 for i in x], acc_vals, width, label="Accuracy", color="#3b82f6")
    bars2 = ax.bar([i + width / 2 for i in x], f1_vals, width, label="Weighted F1-Score", color="#10b981")

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.4f}", ha="center", va="bottom", fontsize=9)

    ax.set_title("Benchmark Qwen3.5-0.8B: Before vs After Fine-Tuning", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(0, 1.12)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / "01_bar_metrics_before_after.png", dpi=200)
    plt.close()

    # Line Chart
    epochs = [int(float(r["epoch"])) for r in loss_rows]
    train_loss = [float(r["train_loss"]) for r in loss_rows]
    val_loss = [float(r["val_loss"]) for r in loss_rows]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(epochs, train_loss, marker="o", linewidth=2, color="#ef4444", label="Train Loss")
    ax.plot(epochs, val_loss, marker="s", linewidth=2, color="#6366f1", label="Validation Loss")

    for ep, tl, vl in zip(epochs, train_loss, val_loss):
        ax.text(ep, tl + 0.015, f"{tl:.4f}", ha="center", fontsize=8.5, color="#b91c1c")
        ax.text(ep, vl - 0.03, f"{vl:.4f}", ha="center", fontsize=8.5, color="#4338ca")

    ax.set_title("Training & Validation Loss per Epoch", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xticks(epochs)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / "02_line_training_loss.png", dpi=200)
    plt.close()

    # Pie Chart
    before_correct, before_wrong = count_correct_wrong(detail_rows, "before")
    after_correct, after_wrong = count_correct_wrong(detail_rows, "after")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))

    axes[0].pie(
        [before_correct, before_wrong],
        labels=[f"Correct ({before_correct})", f"Wrong ({before_wrong})"],
        autopct="%1.1f%%",
        startangle=90,
        colors=["#60a5fa", "#f87171"],
    )
    axes[0].set_title("Before Fine-Tuning")

    axes[1].pie(
        [after_correct, after_wrong],
        labels=[f"Correct ({after_correct})", f"Wrong ({after_wrong})"],
        autopct="%1.1f%%",
        startangle=90,
        colors=["#22c55e", "#f43f5e"],
    )
    axes[1].set_title("After Fine-Tuning")

    fig.suptitle("Prediction Ratio: Before vs After Fine-Tuning (200 Samples)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "03_pie_prediction_ratio.png", dpi=200)
    plt.close()

    # Scatter Plot
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    stage_colors = {"Before Fine-Tuning": "#f59e0b", "After Fine-Tuning": "#0ea5e9"}
    for stage_name in dict.fromkeys(r["stage"] for r in detail_rows):
        grp = [r for r in detail_rows if r["stage"] == stage_name]
        xs = [int(float(r["text_len_words"])) for r in grp]
        ys = [float(r["confidence"]) for r in grp]
        ax.scatter(xs, ys, alpha=0.65, label=stage_name, color=stage_colors.get(stage_name))

    ax.set_title("Review Length (Words) vs Prediction Confidence", fontsize=12, fontweight="bold")
    ax.set_xlabel("Text Length (Words)")
    ax.set_ylabel("Confidence")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / "04_scatter_length_confidence.png", dpi=200)
    plt.close()

    print("Sukses! 4 grafik tersimpan di:", out_dir)

if __name__ == "__main__":
    main()
