"""
Generate the four Experiment 2 figures from the CSV results.

Run from the project root:
    python experiments/plot_exp2_results.py

By default, reads:
    exp2_results_full/exp2_ai_detection_results.csv
    exp2_results_full/exp2_text_similarity.csv
    exp2_results_full/exp2_exact_reuse_and_forks.csv

Writes:
    experiments/figures/figure6_ai_detection_distribution.png
    experiments/figures/figure7_text_similarity_distribution.png
    experiments/figures/figure8_exact_reuse_spread.png
    experiments/figures/figure9_reuse_mechanisms.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def read_csv(results_dir: Path, filename: str, required_columns: set[str]) -> pd.DataFrame:
    path = results_dir / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Missing results file: {path}\n"
            "Run Experiment 2 first, or pass the correct --results-dir."
        )

    df = pd.read_csv(path)
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {', '.join(sorted(missing))}"
        )
    return df


def save_ai_distribution(results_dir: Path, figures_dir: Path) -> None:
    df = read_csv(
        results_dir,
        "exp2_ai_detection_results.csv",
        {"model_ai_pct"},
    )
    scores = pd.to_numeric(df["model_ai_pct"], errors="coerce").dropna()
    if scores.empty:
        raise ValueError("No AI detector scores found in exp2_ai_detection_results.csv.")

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.hist(scores, bins=20, range=(0, 100))
    ax.set_title("Distribution of AI-Detector Scores Across Skill Documents")
    ax.set_xlabel("AI-likelihood score (%)")
    ax.set_ylabel("Number of skill documents")
    ax.set_xlim(0, 100)
    fig.tight_layout()
    fig.savefig(figures_dir / "figure6_ai_detection_distribution.png", dpi=200)
    plt.close(fig)


def save_similarity_distribution(results_dir: Path, figures_dir: Path) -> None:
    df = read_csv(
        results_dir,
        "exp2_text_similarity.csv",
        {"cosine_similarity"},
    )
    scores = pd.to_numeric(df["cosine_similarity"], errors="coerce").dropna()
    if scores.empty:
        raise ValueError("No cosine similarity scores found in exp2_text_similarity.csv.")

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.hist(scores, bins=20, range=(0.8, 1.0))
    ax.set_title("Distribution of Text Similarity Scores")
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Number of candidate pairs")
    ax.set_xlim(0.8, 1.0)
    fig.tight_layout()
    fig.savefig(figures_dir / "figure7_text_similarity_distribution.png", dpi=200)
    plt.close(fig)


def save_exact_reuse_spread(results_dir: Path, figures_dir: Path) -> None:
    df = read_csv(
        results_dir,
        "exp2_exact_reuse_and_forks.csv",
        {"file_sha", "repo"},
    )
    spread = df.groupby("file_sha")["repo"].nunique()
    spread = spread[spread >= 2]
    if spread.empty:
        raise ValueError("No cross-repository exact-reuse hashes found.")

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.hist(spread, bins=30)
    ax.set_title("Repository Spread of Exact-Reuse Skill Hashes")
    ax.set_xlabel("Number of repositories sharing an exact skill hash")
    ax.set_ylabel("Number of distinct skill hashes")
    fig.tight_layout()
    fig.savefig(figures_dir / "figure8_exact_reuse_spread.png", dpi=200)
    plt.close(fig)


def save_reuse_mechanisms(results_dir: Path, figures_dir: Path) -> None:
    df = read_csv(
        results_dir,
        "exp2_exact_reuse_and_forks.csv",
        {"is_fork", "parent_observed_with_same_skill"},
    )

    # Each row represents one repository-skill occurrence within the exact-reuse
    # results. These categories are mutually exclusive and sum to all rows.
    is_fork = df["is_fork"].astype("string").str.lower()
    parent_seen = df["parent_observed_with_same_skill"].astype("string").str.lower()

    categories = pd.Series(index=df.index, dtype="object")
    categories.loc[is_fork == "false"] = "Non-fork repository"
    categories.loc[is_fork.isna() | is_fork.isin(["", "nan", "none"])] = (
        "Fork status unavailable"
    )
    fork_rows = is_fork == "true"
    categories.loc[fork_rows & (parent_seen == "true")] = (
        "Fork; parent also has skill"
    )
    categories.loc[fork_rows & (parent_seen != "true")] = (
        "Fork; parent skill not observed"
    )

    counts = categories.value_counts().reindex(
        [
            "Non-fork repository",
            "Fork; parent also has skill",
            "Fork; parent skill not observed",
            "Fork status unavailable",
        ],
        fill_value=0,
    )
    counts = counts[counts > 0]

    fig, ax = plt.subplots(figsize=(10, 5.6))
    bars = ax.bar(counts.index, counts.values)
    ax.set_title("Evidence Categories in Exact-Reuse Repository Records")
    ax.set_xlabel("Repository-level evidence category")
    ax.set_ylabel("Number of repository-skill records")
    ax.tick_params(axis="x", labelrotation=15)
    for bar, value in zip(bars, counts.values):
        ax.annotate(
            f"{value:,}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            xytext=(0, 3),
            textcoords="offset points",
        )
    fig.tight_layout()
    fig.savefig(figures_dir / "figure9_reuse_mechanisms.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Experiment 2 figures from existing CSV results."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory containing the exp2_results_full CSV files.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="Directory where Figures 6-9 will be saved.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    results_dir = args.results_dir or project_root / "exp2_results_full"
    figures_dir = args.figures_dir or project_root / "experiments" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    save_ai_distribution(results_dir, figures_dir)
    print("Created figure6_ai_detection_distribution.png")

    save_similarity_distribution(results_dir, figures_dir)
    print("Created figure7_text_similarity_distribution.png")

    save_exact_reuse_spread(results_dir, figures_dir)
    print("Created figure8_exact_reuse_spread.png")

    save_reuse_mechanisms(results_dir, figures_dir)
    print("Created figure9_reuse_mechanisms.png")

    print(f"\nAll Experiment 2 figures saved to: {figures_dir}")


if __name__ == "__main__":
    main()
