"""Generate final thesis plots from evaluation results.

This script creates the final thesis figures from thesis_evaluation_results.csv.

Important trajectory-plot note:
The incumbent trajectory plots use a strict-intersection subset. This means that
only instances with valid incumbent values for every plotted method and every
reported time point are included. This prevents non-monotonic average movements
caused by changing sample composition across time points.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS_CSV

FIGURES_DIR = "figures"
PLOT_TABLE_DIR = "results"

ALL_ARMS = ["Base", "EA", "EC", "ML", "MLTopK", "Hybrid"]
PLOT_ARMS = ["EA", "EC", "ML", "MLTopK", "Hybrid"]

TIME_POINTS = [1, 2, 5, 10]

# Values within +/- 1% node reduction are treated as practically neutral.
NODE_NEUTRAL_THRESHOLD = 1.0

ARM_LABELS = {
    "Base": "Cold-start MILP",
    "EA": "Greedy earliest-available",
    "EC": "Greedy earliest-completion",
    "ML": "Naive ML top-1",
    "MLTopK": "ML top-3 reranked",
    "Hybrid": "Hybrid EC + ML top-3",
}

ARM_COLORS = {
    "Base": "tab:blue",
    "EA": "tab:orange",
    "EC": "tab:green",
    "ML": "tab:red",
    "MLTopK": "tab:purple",
    "Hybrid": "tab:brown",
}

ARM_MARKERS = {
    "Base": "o",
    "EA": "s",
    "EC": "^",
    "ML": "*",
    "MLTopK": "D",
    "Hybrid": "X",
}

NODE_OUTCOME_COLORS = {
    "Worse search effort": "tab:red",
    "Neutral": "lightgray",
    "Improved search effort": "tab:green",
}

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "legend.fontsize": 11,
        "figure.dpi": 300,
    }
)


def load_and_clean(filepath: str = RESULTS_CSV) -> pd.DataFrame:
    if not os.path.exists(filepath):
        print(f"Missing {filepath}. Run evaluation_master.py first.")
        return pd.DataFrame()

    df = pd.read_csv(filepath)

    metric_keys = ["Obj", "Runtime", "Nodes", "MIPGap", "FirstFeas", "ms"]
    metric_cols = [c for c in df.columns if any(k in c for k in metric_keys)]

    for col in metric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace(-1, np.nan)

    final_cols = [
        f"{arm}_Final_Obj"
        for arm in ALL_ARMS
        if f"{arm}_Final_Obj" in df.columns
    ]

    if not final_cols:
        print("No final objective columns found.")
        return df

    # Best observed objective across all evaluated variants for each instance.
    # This is not a proven global optimum.
    df["Reference_Obj"] = df[final_cols].min(axis=1)

    for arm in PLOT_ARMS:
        final_col = f"{arm}_Final_Obj"
        node_col = f"{arm}_Nodes"

        if final_col in df.columns:
            df[f"{arm}_Gap_to_Ref"] = (
                (df[final_col] - df["Reference_Obj"]) / df["Reference_Obj"]
            ) * 100

        if node_col in df.columns and "Base_Nodes" in df.columns:
            df[f"{arm}_Node_Red"] = (
                (df["Base_Nodes"] - df[node_col])
                / df["Base_Nodes"].replace(0, np.nan)
            ) * 100

    if "EC_Policy_Obj" in df.columns:
        for arm in ["ML", "MLTopK", "Hybrid"]:
            col = f"{arm}_Policy_Obj"

            if col in df.columns:
                df[f"{arm}_Policy_Regret_vs_EC"] = (
                    (df[col] - df["EC_Policy_Obj"]) / df["EC_Policy_Obj"]
                ) * 100

    return df


def save_plot(name: str) -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    out_path = os.path.join(FIGURES_DIR, name)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Generated {out_path}")


def strict_intersection_subset(
    df: pd.DataFrame,
    arms: list[str],
    time_points: list[int],
) -> pd.DataFrame:
    """Return rows with valid incumbent values for all arms and all time points."""
    required_cols = [
        f"{arm}_Obj_{t}s"
        for arm in arms
        for t in time_points
        if f"{arm}_Obj_{t}s" in df.columns
    ]

    expected_count = len(arms) * len(time_points)

    if len(required_cols) != expected_count:
        missing = sorted(
            set(f"{arm}_Obj_{t}s" for arm in arms for t in time_points)
            - set(required_cols)
        )
        print("Warning: missing trajectory columns:")
        for col in missing:
            print(f"  - {col}")

    if not required_cols:
        return pd.DataFrame()

    plot_df = df.dropna(subset=required_cols).copy()

    print(
        f"Strict-intersection subset for arms {arms}: "
        f"{len(plot_df)} / {len(df)} instances"
    )

    return plot_df


def plot_incumbent_trajectory(df: pd.DataFrame) -> None:
    """Full incumbent trajectory including cold-start MILP."""
    if df.empty:
        return

    arms = ["Base", "EA", "EC", "ML", "MLTopK", "Hybrid"]
    plot_df = strict_intersection_subset(df, arms, TIME_POINTS)

    if plot_df.empty:
        print("Skipping full incumbent trajectory: no strict-intersection rows.")
        return

    plt.figure(figsize=(12, 6))

    for arm in arms:
        cols = [f"{arm}_Obj_{t}s" for t in TIME_POINTS]

        if not all(c in plot_df.columns for c in cols):
            continue

        vals = [plot_df[col].mean() for col in cols]

        plt.plot(
            TIME_POINTS,
            vals,
            marker=ARM_MARKERS.get(arm, "o"),
            color=ARM_COLORS.get(arm, None),
            linewidth=2,
            label=ARM_LABELS[arm],
        )

    plt.title("Average Incumbent Trajectory")
    plt.xlabel("Solve time (seconds)")
    plt.ylabel("SLA-aware objective")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    save_plot("Incumbent_Trajectory.png")


def plot_final_gap_bar(df: pd.DataFrame) -> None:
    cols = [
        f"{arm}_Gap_to_Ref"
        for arm in PLOT_ARMS
        if f"{arm}_Gap_to_Ref" in df.columns
    ]

    if df.empty or not cols:
        return

    means = df[cols].mean()

    labels = []
    colors = []
    for col in cols:
        arm = col.replace("_Gap_to_Ref", "")
        labels.append(ARM_LABELS[arm])
        colors.append(ARM_COLORS.get(arm, None))

    plt.figure(figsize=(10, 6))
    bars = plt.bar(labels, means.values, edgecolor="black", color=colors)

    plt.title("Mean Final Objective Gap to Best Observed Reference")
    plt.ylabel("Gap to best observed objective (%)")
    plt.xticks(rotation=25, ha="right")
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)

    for bar, val in zip(bars, means.values):
        if not np.isnan(val):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                val,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontsize=10,
            )

    save_plot("Gap_Best_Reference.png")


def plot_node_reduction(df: pd.DataFrame) -> None:
    """Plot search-effort outcome categories instead of a hard-to-read boxplot.

    Categories:
    - Improved search effort: node reduction > +threshold
    - Neutral: node reduction between -threshold and +threshold
    - Worse search effort: node reduction < -threshold
    """
    cols = [
        f"{arm}_Node_Red"
        for arm in PLOT_ARMS
        if f"{arm}_Node_Red" in df.columns
    ]

    if df.empty or not cols:
        return

    rows = []

    for col in cols:
        arm = col.replace("_Node_Red", "")
        vals = df[col].dropna()

        if vals.empty:
            continue

        improved = (vals > NODE_NEUTRAL_THRESHOLD).mean() * 100
        neutral = (
            (vals >= -NODE_NEUTRAL_THRESHOLD)
            & (vals <= NODE_NEUTRAL_THRESHOLD)
        ).mean() * 100
        worsened = (vals < -NODE_NEUTRAL_THRESHOLD).mean() * 100

        rows.append(
            {
                "Method": ARM_LABELS[arm],
                "Worse search effort": worsened,
                "Neutral": neutral,
                "Improved search effort": improved,
                "Median node reduction (%)": vals.median(),
                "Mean node reduction (%)": vals.mean(),
                "N": len(vals),
            }
        )

    if not rows:
        return

    outcome_df = pd.DataFrame(rows).set_index("Method")
    os.makedirs(PLOT_TABLE_DIR, exist_ok=True)
    outcome_df.to_csv(
        os.path.join(PLOT_TABLE_DIR, "fig_2_node_reduction_outcome_summary.csv")
    )

    plot_cols = ["Worse search effort", "Neutral", "Improved search effort"]

    ax = outcome_df[plot_cols].plot(
        kind="barh",
        stacked=True,
        figsize=(11, 6.5),
        color=[NODE_OUTCOME_COLORS[c] for c in plot_cols],
        edgecolor="black",
    )

    ax.set_title("Branch-and-Bound Search-Effort Outcome vs Cold Start")
    ax.set_xlabel("Share of instances (%)")
    ax.set_ylabel("")
    ax.set_xlim(0, 100)
    ax.grid(True, axis="x", linestyle="--", alpha=0.6)

    # Add labels only when segment is large enough to read clearly.
    for container in ax.containers:
        labels = []
        for patch in container:
            width = patch.get_width()
            labels.append(f"{width:.0f}%" if width >= 5 else "")
        ax.bar_label(container, labels=labels, label_type="center", fontsize=9)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        frameon=True,
    )

    plt.subplots_adjust(bottom=0.22)

    save_plot("Warm_Start_Comparison.png")


def plot_policy_regret(df: pd.DataFrame) -> None:
    cols = [
        "ML_Policy_Regret_vs_EC",
        "MLTopK_Policy_Regret_vs_EC",
        "Hybrid_Policy_Regret_vs_EC",
    ]
    cols = [c for c in cols if c in df.columns]

    if df.empty or not cols:
        return

    labels = {
        "ML_Policy_Regret_vs_EC": "Naive ML top-1",
        "MLTopK_Policy_Regret_vs_EC": "ML top-3 reranked",
        "Hybrid_Policy_Regret_vs_EC": "Hybrid EC + ML top-3",
    }

    arm_for_col = {
        "ML_Policy_Regret_vs_EC": "ML",
        "MLTopK_Policy_Regret_vs_EC": "MLTopK",
        "Hybrid_Policy_Regret_vs_EC": "Hybrid",
    }

    means = df[cols].mean()
    xlabels = [labels[c] for c in cols]
    colors = [ARM_COLORS.get(arm_for_col[c], None) for c in cols]

    plt.figure(figsize=(9, 6))
    bars = plt.bar(xlabels, means.values, edgecolor="black", color=colors)
    plt.axhline(0, linestyle="--", linewidth=1, color="black")

    plt.title("Mean Policy Objective Regret vs Earliest Completion")
    plt.ylabel("Policy regret vs earliest completion (%)")
    plt.xticks(rotation=25, ha="right")
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)

    for bar, val in zip(bars, means.values):
        if not np.isnan(val):
            va = "bottom" if val >= 0 else "top"
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                val,
                f"{val:.2f}%",
                ha="center",
                va=va,
                fontsize=10,
            )

    save_plot("Policy_Regret.png")


def plot_neural_tax(df: pd.DataFrame) -> None:
    cols = [
        "EA_Rollout_ms",
        "EC_Rollout_ms",
        "ML_Rollout_ms",
        "MLTopK_Rollout_ms",
        "Hybrid_Rollout_ms",
    ]
    cols = [c for c in cols if c in df.columns]

    if df.empty or not cols:
        return

    labels = {
        "EA_Rollout_ms": "Greedy\navailable",
        "EC_Rollout_ms": "Greedy\ncompletion",
        "ML_Rollout_ms": "Naive ML\ntop-1",
        "MLTopK_Rollout_ms": "ML top-3\nreranked",
        "Hybrid_Rollout_ms": "Hybrid",
    }

    arm_for_col = {
        "EA_Rollout_ms": "EA",
        "EC_Rollout_ms": "EC",
        "ML_Rollout_ms": "ML",
        "MLTopK_Rollout_ms": "MLTopK",
        "Hybrid_Rollout_ms": "Hybrid",
    }

    vals = df[cols].mean()
    colors = [ARM_COLORS.get(arm_for_col[c], None) for c in cols]

    plt.figure(figsize=(9, 6))
    bars = plt.bar(
        [labels[c] for c in cols],
        vals.values,
        edgecolor="black",
        color=colors,
    )

    plt.yscale("log")
    plt.title("Raw Policy Rollout Latency")
    plt.ylabel("Average execution time (ms, log scale)")
    plt.grid(True, axis="y", linestyle="--", alpha=0.6)

    for bar, val in zip(bars, vals.values):
        if not np.isnan(val) and val > 0:
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                val * 1.15,
                f"{val:.2f} ms",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    save_plot("Policy_Rollout_Latency.png")


def plot_environment_breakdown(df: pd.DataFrame) -> None:
    if df.empty or "Env_ID" not in df.columns:
        return

    cols = [
        "EA_Gap_to_Ref",
        "EC_Gap_to_Ref",
        "ML_Gap_to_Ref",
        "MLTopK_Gap_to_Ref",
        "Hybrid_Gap_to_Ref",
    ]
    cols = [c for c in cols if c in df.columns]

    if not cols:
        return

    summary = df.groupby("Env_ID")[cols].mean().sort_index()

    rename_map = {
        "EA_Gap_to_Ref": "Greedy earliest-available",
        "EC_Gap_to_Ref": "Greedy earliest-completion",
        "ML_Gap_to_Ref": "Naive ML top-1",
        "MLTopK_Gap_to_Ref": "ML top-3 reranked",
        "Hybrid_Gap_to_Ref": "Hybrid EC + ML top-3",
    }

    color_map = {
        "Greedy earliest-available": ARM_COLORS["EA"],
        "Greedy earliest-completion": ARM_COLORS["EC"],
        "Naive ML top-1": ARM_COLORS["ML"],
        "ML top-3 reranked": ARM_COLORS["MLTopK"],
        "Hybrid EC + ML top-3": ARM_COLORS["Hybrid"],
    }

    summary = summary.rename(columns=rename_map)
    colors = [color_map[col] for col in summary.columns]

    ax = summary.plot(kind="bar", figsize=(12, 6), edgecolor="black", color=colors)

    ax.set_title("Mean Objective Gap by Environment")
    ax.set_xlabel("Environment")
    ax.set_ylabel("Gap to best observed objective (%)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.6)

    plt.xticks(rotation=0)
    plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))

    save_plot("Environment_Breakdown.png")


def print_summary(df: pd.DataFrame) -> None:
    if df.empty:
        return

    print("\nSummary used for plots")
    print("=" * 72)

    gap_cols = [
        f"{arm}_Gap_to_Ref"
        for arm in PLOT_ARMS
        if f"{arm}_Gap_to_Ref" in df.columns
    ]

    if gap_cols:
        print("\nMean final gap to best observed objective (%)")
        print(df[gap_cols].mean().round(4).to_string())

    node_cols = [
        f"{arm}_Node_Red"
        for arm in PLOT_ARMS
        if f"{arm}_Node_Red" in df.columns
    ]

    if node_cols:
        print("\nMean node reduction vs Base (%)")
        print(df[node_cols].mean().round(2).to_string())


def main() -> None:
    df = load_and_clean()
    print_summary(df)

    plot_incumbent_trajectory(df)
    plot_final_gap_bar(df)
    plot_node_reduction(df)
    plot_policy_regret(df)
    plot_neural_tax(df)
    plot_environment_breakdown(df)


if __name__ == "__main__":
    main()
