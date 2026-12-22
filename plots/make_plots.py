"""Make the README charts from benchmarks/results.csv and benchmarks/loss_curves.json.

    python -m plots.make_plots
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.config import ROOT  # noqa: E402

PLOTS = ROOT / "plots"
COLORS = {"numpy": "#4C72B0", "sklearn": "#DD8452", "sklearn_sgd": "#C9A26B",
          "rust": "#55A868", "rust (1 core)": "#8FC79A", "rust (all cores)": "#2E7D46",
          "rust_native": "#8172B3"}


def label(row):
    if row["version"] == "rust":
        return "rust (1 core)" if float(row["threads"]) == 1 else "rust (all cores)"
    return row["version"]


def task(row):
    return f"{row['model']}\n({row['dataset']})"


def grouped_bars(ax, df, value, log=False):
    tasks = list(dict.fromkeys(df["task"]))
    versions = [v for v in COLORS if v in set(df["label"])]
    width = 0.8 / len(versions)
    for i, v in enumerate(versions):
        sub = df[df["label"] == v].set_index("task")
        vals = [sub[value].get(t, np.nan) for t in tasks]
        ax.bar(np.arange(len(tasks)) + i * width - 0.4 + width / 2, vals, width, label=v, color=COLORS[v])
    ax.set_xticks(np.arange(len(tasks)), tasks, fontsize=8)
    if log:
        ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)


def main():
    df = pd.read_csv(ROOT / "benchmarks" / "results.csv")
    df["label"] = df.apply(label, axis=1)
    df["task"] = df.apply(task, axis=1)
    main_df = df[df["experiment"] == "main"]

    # 1. training time per model (log scale)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    grouped_bars(ax, main_df, "train_s", log=True)
    ax.set_ylabel("training time (s, median of runs, log)")
    ax.set_title("Training time per model and version")
    fig.tight_layout()
    fig.savefig(PLOTS / "train_time.png", dpi=130)

    # 2. accuracy / error per model (should be almost equal)
    metrics = main_df[main_df["label"] != "rust (1 core)"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (m, title) in zip(axes, [("accuracy", "Accuracy (higher is better)"),
                                     ("rmse", "RMSE (lower is better)"),
                                     ("inertia", "K-Means inertia (lower is better)")]):
        names = {"accuracy": ["logistic_regression", "decision_tree", "neural_network"],
                 "rmse": ["linear_regression"], "inertia": ["kmeans"]}[m]
        grouped_bars(ax, metrics[metrics["model"].isin(names)], "metric")
        ax.set_title(title, fontsize=10)
        if m == "accuracy":
            ax.set_ylim(0.85, 1.0)
    fig.suptitle("Model quality per version — these should be almost equal")
    fig.tight_layout()
    fig.savefig(PLOTS / "accuracy.png", dpi=130)

    # 3. scaling (log-log)
    sc = df[df["experiment"] == "scaling"]
    if not sc.empty:
        models = list(dict.fromkeys(sc["model"]))
        fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.8), squeeze=False)
        for ax, m in zip(axes[0], models):
            for v, g in sc[sc["model"] == m].groupby("label"):
                g = g.sort_values("n_rows")
                ax.plot(g["n_rows"], g["train_s"], marker="o", label=v, color=COLORS.get(v))
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(m, fontsize=10)
            ax.set_xlabel("training rows")
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel("training time (s)")
        handles = {}
        for ax in axes[0]:
            for h, lab in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(lab, h)
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles), fontsize=8)
        fig.suptitle("Training time vs data size (log–log)")
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(PLOTS / "scaling.png", dpi=130)

    # 4. Rust 1 core vs all cores (largest scaling size each model reached with both)
    rust = df[(df["version"] == "rust") & (df["experiment"] == "scaling")]
    if not rust.empty:
        rows = []
        for m, g in rust.groupby("model"):
            both = g.groupby("n_rows").filter(lambda x: len(x) == 2)
            if both.empty:
                continue
            n = both["n_rows"].max()
            pick = both[both["n_rows"] == n]
            one = float(pick[pick["label"] == "rust (1 core)"]["train_s"].iloc[0])
            many = float(pick[pick["label"] == "rust (all cores)"]["train_s"].iloc[0])
            rows.append((f"{m}\n(n={int(n):,})", one, many))
        if rows:
            fig, ax = plt.subplots(figsize=(6, 4))
            x = np.arange(len(rows))
            ax.bar(x - 0.2, [r[1] for r in rows], 0.4, label="1 core", color=COLORS["rust (1 core)"])
            ax.bar(x + 0.2, [r[2] for r in rows], 0.4, label="all cores", color=COLORS["rust (all cores)"])
            for i, r in enumerate(rows):
                ax.text(i + 0.2, r[2], f"{r[1] / r[2]:.1f}×", ha="center", va="bottom", fontsize=8)
            ax.set_xticks(x, [r[0] for r in rows], fontsize=8)
            ax.set_ylabel("training time (s)")
            ax.set_title("Rust: 1 core vs all cores (label = speed-up)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(PLOTS / "rust_cores.png", dpi=130)

    # 4b. MNIST batch-size sweep: when do 16 threads beat 1?
    bsw = df[df["experiment"] == "batch_sweep_scaled_lr"]
    fixed = df[df["experiment"] == "batch_sweep_fixed_lr"]
    if not bsw.empty:
        sizes = sorted(bsw["n_rows"].astype(int).unique())
        labels = [v for v in ["numpy", "rust (1 core)", "rust (all cores)"] if v in set(bsw["label"])]
        fig, ax = plt.subplots(figsize=(7, 4))
        width = 0.8 / len(labels)
        for i, v in enumerate(labels):
            sub = bsw[bsw["label"] == v].set_index(bsw[bsw["label"] == v]["n_rows"].astype(int))
            vals = [float(sub["train_s"].get(b, np.nan)) for b in sizes]
            ax.bar(np.arange(len(sizes)) + i * width - 0.4 + width / 2, vals, width, label=v, color=COLORS[v])
        def acc_by_batch(d):
            d = d[d["label"] == "numpy"]
            return dict(zip(d["n_rows"].astype(int), d["metric"].astype(float)))
        acc, acc_fixed = acc_by_batch(bsw), acc_by_batch(fixed)
        ticks = [f"batch {b}\nacc {acc_fixed.get(b, np.nan):.3f} -> {acc.get(b, np.nan):.3f}" for b in sizes]
        ax.set_xticks(np.arange(len(sizes)), ticks, fontsize=8)
        ax.set_xlabel("accuracy: fixed lr -> lr scaled with batch", fontsize=8)
        ax.set_ylabel("training time, 5 epochs (s)")
        ax.set_title("MNIST neural network: batch size vs cores")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS / "nn_batch_sweep.png", dpi=130)

    # 5. neural network loss curves
    lc_path = ROOT / "benchmarks" / "loss_curves.json"
    if lc_path.exists():
        curves = json.loads(lc_path.read_text())
        fig, ax = plt.subplots(figsize=(7, 4))
        styles = {"numpy": "-", "sklearn": "--", "rust": ":"}
        for v, c in curves.items():
            if c:
                ax.plot(range(1, len(c) + 1), c, styles.get(v, "-"), lw=2, label=v, color=COLORS.get(v))
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel("training loss (cross-entropy)")
        ax.set_title("Neural network loss — all versions on one plot")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS / "nn_loss.png", dpi=130)
    print(f"charts written to {PLOTS}")


if __name__ == "__main__":
    main()
