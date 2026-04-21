import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def build_paragraph_df(df):
    return (
        df[["doc_id", "paragraph_id", "paragraph"]]
        .drop_duplicates()
        .sort_values(["doc_id", "paragraph_id"])
        .reset_index(drop=True)
    )


def add_rt_bins(df, rt_col="RT_N1", q=4):
    out = df.copy()
    out["rt_bin"] = pd.qcut(
        out[rt_col],
        q=q,
        labels=["Fast", "Mid-fast", "Mid-slow", "Slow"]
    )
    return out


def zscore(x):
    return (x - x.mean()) / x.std()


def make_alignment_filter(task_df):
    task_df = task_df.copy()
    task_df["word_match"] = (
        task_df["word"].astype(str) == task_df["word_from_text"].astype(str)
    )

    para_match = (
        task_df.groupby(["doc_id", "paragraph_id"])["word_match"]
        .all()
        .reset_index()
        .rename(columns={"word_match": "paragraph_all_match"})
    )

    task_df = task_df.merge(
        para_match,
        on=["doc_id", "paragraph_id"],
        how="left"
    )

    return task_df

def plot_scaled_rt_with_lines(
    df,
    word_col,
    rt_col,
    series_cols,
    series_labels,
    series_colors,
    title,
    xlabel="Word",
    ylabel="Value",
    rt_label="RT_N1 (scaled)",
    bar_color="#D9E2EC",
    bar_alpha=0.45,
    min_width=14,
    width_per_token=0.4,
    marker_size=4,
    line_width=2.8,
    rotation=70,
):

    needed_cols = [word_col, rt_col] + list(series_cols)
    plot_df = df.dropna(subset=needed_cols).copy()

    if plot_df.empty:
        raise ValueError("No rows left after dropping missing values for plotting.")

    if not (len(series_cols) == len(series_labels) == len(series_colors)):
        raise ValueError("series_cols, series_labels, and series_colors must have the same length.")

    max_feature_value = max(plot_df[col].max() for col in series_cols)

    plot_df["RT_scaled"] = (
        plot_df[rt_col] / plot_df[rt_col].max()
    ) * max_feature_value

    x = np.arange(len(plot_df))

    plt.figure(figsize=(max(min_width, len(plot_df) * width_per_token), 6))

    plt.bar(
        x,
        plot_df["RT_scaled"],
        color=bar_color,
        alpha=bar_alpha,
        width=0.8,
        label=rt_label
    )

    for col, label, color in zip(series_cols, series_labels, series_colors):
        plt.plot(
            x,
            plot_df[col],
            color=color,
            linewidth=line_width,
            marker="o",
            markersize=marker_size,
            label=label
        )

    plt.xticks(x, plot_df[word_col], rotation=rotation, ha="right")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.show()

    return plot_df

def load_if_exists(path):
    return pd.read_csv(path) if path.exists() else None

def ensure_word_column(df):
    if df is None:
        return None
    if "word" not in df.columns and "word_from_text" in df.columns:
        df = df.copy()
        df["word"] = df["word_from_text"]
    return df

def pretty_measure_name(x):
    mapping = {
        "babyllama_surprisal": "surprisal",
        "babyllama_entropy": "entropy",
        "babyllama_renyi_0_5": "renyi 0 5",
        "gpt2_surprisal": "surprisal",
        "gpt2_entropy": "entropy",
        "gpt2_renyi_0_5": "renyi 0 5",
        "vanilla_surprisal": "surprisal vanilla",
        "fixed_surprisal": "surprisal fixed",
        "babyllama_surprisal_vanilla": "surprisal vanilla",
        "babyllama_surprisal_fixed": "surprisal fixed",
        "gpt2_surprisal_vanilla": "surprisal vanilla",
        "gpt2_surprisal_fixed": "surprisal fixed",
        "lm_attention_entropy": "Attention Entropy",
        "lm_attention_distance": "Attention Distance",
        "lm_top1_confidence": "Top-1 Confidence",
        "lm_hidden_norm": "Hidden Norm",
        "lm_layer_change_norm": "Layer Change Norm",
        "gpt2_attention_entropy": "Attention Entropy",
        "gpt2_attention_distance": "Attention Distance",
        "gpt2_top1_confidence": "Top-1 Confidence",
        "gpt2_hidden_norm": "Hidden Norm",
        "gpt2_layer_change_norm": "Layer Change Norm",
    }
    return mapping.get(x, x)

def build_comparison_table(summary_baby, summary_gpt2, model_names=("BabyLLaMA", "GPT-2")):
    rows = []

    if summary_baby is not None:
        for _, row in summary_baby.iterrows():
            rows.append({
                "Model": model_names[0],
                "Measure": pretty_measure_name(row["feature"]),
                "Mean ΔLL": row["mean_delta_ll"]
            })

    if summary_gpt2 is not None:
        for _, row in summary_gpt2.iterrows():
            rows.append({
                "Model": model_names[1],
                "Measure": pretty_measure_name(row["feature"]),
                "Mean ΔLL": row["mean_delta_ll"]
            })

    return pd.DataFrame(rows)

def show_pivot_table(df, row_order, col_order=("BabyLLaMA", "GPT-2"), cmap="Blues"):
    pivot = df.pivot(index="Measure", columns="Model", values="Mean ΔLL")
    pivot = pivot.reindex(index=row_order, columns=list(col_order))
    display(pivot.style.background_gradient(cmap=cmap, axis=None).format("{:.2f}"))
    return pivot