"""
Experiment 3 Runner: Analyzing Agent Skill Reuse and Clone Genealogies
CS 520 Final Project - MSR 2027 Mining Challenge (GitSkills)

Answers RQ3: Do skill copies follow the genealogy patterns known from code clones?
Evaluates Type-1 (exact SHA-1 clones) and Type-3 (near-miss modified copies via text similarity).
"""

import os
import sys
import argparse
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.db import (
    get_connection,
    get_table_counts,
    load_all_skill_occurrences,
    load_representative_skills
)
from src.clone_detection import SkillCloneDetector
from src.genealogy import CloneGenealogyTracker

def run_experiment_3(
    sample_size: int = 1500,
    similarity_threshold: float = 0.80,
    use_dense: bool = False,
    output_dir: str = os.path.join(PROJECT_ROOT, "experiments", "figures"),
    report_path: str = os.path.join(PROJECT_ROOT, "reports", "experiment_3_preliminary_findings.md")
):
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)
    if report_path:
        os.makedirs(os.path.dirname(report_path), exist_ok=True)

    print("=" * 70)
    print("CS 520 Project: Running Experiment 3 (Clone Detection & Genealogy)")
    print("=" * 70)

    # 1. Connect to Database & Load Occurrences
    conn = get_connection()
    counts = get_table_counts(conn)
    print(f"[1/5] Connected to database. Total artifacts: {counts.get('artifacts', 0):,}")

    df_occurrences = load_all_skill_occurrences(conn)
    total_occurrences = len(df_occurrences)
    unique_hashes = df_occurrences["file_sha"].nunique()
    duplication_rate = (1.0 - unique_hashes / total_occurrences) * 100

    print(f"      Total occurrences: {total_occurrences:,}")
    print(f"      Distinct content hashes (Type-1 unique): {unique_hashes:,}")
    print(f"      Verbatim duplication rate: {duplication_rate:.1f}%")

    # 2. Type-1 Exact Clone Analysis
    detector = SkillCloneDetector(
        similarity_threshold=similarity_threshold,
        use_dense_embeddings=use_dense
    )
    df_type1 = detector.detect_type1_clones(df_occurrences)
    top_clones = df_type1.head(10)
    
    print("\n[2/5] Top 5 Most Copied Verbatim Skills (Type-1 Clones):")
    for _, row in top_clones.head(5).iterrows():
        print(f"      - SHA {row['file_sha'][:8]}... : {row['copy_count']} copies across {row['repo_count']} repos (Path: {row['sample_path']})")

    # Generate Figure 1: Type-1 Copy Distribution
    plt.figure(figsize=(8, 4.5))
    copy_counts = df_type1["copy_count"]
    plt.hist(copy_counts, bins=np.logspace(0, np.log10(copy_counts.max()), 30), color="#2b5c8f", edgecolor="black")
    plt.xscale("log")
    plt.yscale("log")
    plt.title("Type-1 Exact Clones: Copies per Distinct Content (Log-Log Scale)", fontsize=12)
    plt.xlabel("Number of Verbatim Copies (Repositories)", fontsize=10)
    plt.ylabel("Number of Distinct Skill Contents", fontsize=10)
    plt.grid(True, which="both", ls="--", alpha=0.5)
    fig1_path = os.path.join(output_dir, "figure1_type1_copy_distribution.png")
    plt.tight_layout()
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"      Saved Figure 1 to: {fig1_path}")

    # 3. Load Representative Skills for Type-3 Near-Miss Detection
    print(f"\n[3/5] Loading representative skills for Type-3 text similarity (Sample limit: {sample_size})...")
    df_skills = load_representative_skills(conn, limit=sample_size, only_valid_frontmatter=True, min_body_chars=80)
    print(f"      Loaded {len(df_skills)} deduplicated skills with valid instructions.")

    # 4. Compute Pairwise Similarity & Extract Clusters
    embed_method = "SentenceTransformers (dense)" if use_dense else "TF-IDF n-grams (sparse)"
    print(f"[4/5] Computing pairwise text similarity using {embed_method} (Threshold >= {similarity_threshold})...")
    detector.fit_transform_embeddings(df_skills["content"].tolist())
    pairs, clone_graph = detector.find_near_miss_clones(df_skills, similarity_threshold=similarity_threshold)
    clusters = detector.extract_clone_clusters(clone_graph, min_cluster_size=2)

    cross_repo_pairs = [p for p in pairs if p["is_cross_repo"]]
    distinct_hash_pairs = [p for p in pairs if p["sha_1"] != p["sha_2"]]

    print(f"      Total near-miss pairs found (similarity >= {similarity_threshold}): {len(pairs):,}")
    print(f"      Cross-repository clone pairs: {len(cross_repo_pairs):,}")
    print(f"      Modified near-miss clone pairs (distinct content SHA): {len(distinct_hash_pairs):,}")
    print(f"      Clone clusters / families formed: {len(clusters)}")

    if clusters:
        print(f"      Largest clone family size: {clusters[0]['cluster_size']} skills across {clusters[0]['repo_count']} repos")

    # Generate Figure 2: Near-Miss Similarity Distribution
    if pairs:
        plt.figure(figsize=(8, 4.5))
        sim_scores = [p["similarity"] for p in pairs]
        sns.histplot(sim_scores, bins=20, color="#d95f02", kde=True)
        plt.title(f"Pairwise Similarity Distribution of Near-Miss Clones (Threshold >= {similarity_threshold})", fontsize=12)
        plt.xlabel("Cosine Similarity Score", fontsize=10)
        plt.ylabel("Pair Count", fontsize=10)
        plt.grid(True, ls="--", alpha=0.5)
        fig2_path = os.path.join(output_dir, "figure2_near_miss_similarity_hist.png")
        plt.tight_layout()
        plt.savefig(fig2_path, dpi=300)
        plt.close()
        print(f"      Saved Figure 2 to: {fig2_path}")

    # Generate Figure 3: Clone Cluster Sizes
    if clusters:
        plt.figure(figsize=(8, 4.5))
        cluster_sizes = [c["cluster_size"] for c in clusters]
        sns.countplot(x=cluster_sizes, hue=cluster_sizes, palette="Blues_r", legend=False)
        plt.title("Size Distribution of Skill Clone Families (Connected Components)", fontsize=12)
        plt.xlabel("Number of Skills in Clone Family", fontsize=10)
        plt.ylabel("Count of Families", fontsize=10)
        plt.grid(True, axis="y", ls="--", alpha=0.5)
        fig3_path = os.path.join(output_dir, "figure3_clone_cluster_sizes.png")
        plt.tight_layout()
        plt.savefig(fig3_path, dpi=300)
        plt.close()
        print(f"      Saved Figure 3 to: {fig3_path}")

    # 5. Clone Genealogy & Lineage Tracking
    print("\n[5/5] Tracing clone genealogy and cross-repository diffusion...")
    tracker = CloneGenealogyTracker()
    df_lineages = tracker.trace_lineage(pairs, df_skills)
    
    dated_lineages = df_lineages[df_lineages["time_lag_days"].notnull()]
    median_lag = dated_lineages["time_lag_days"].median() if len(dated_lineages) > 0 else 0.0
    author_counts = df_lineages["pattern"].value_counts().to_dict()

    print(f"      Lineages with commit timestamps: {len(dated_lineages):,}")
    print(f"      Median time lag between original & clone: {median_lag:.1f} days")
    print(f"      Genealogy breakdown: {author_counts}")

    elapsed = time.time() - start_time
    print(f"\nExperiment 3 completed in {elapsed:.2f} seconds.")

    # 6. Save Findings Report if path provided
    if report_path:
        report_content = f"""# Experiment 3 Preliminary Findings: Agent Skill Clones & Genealogies
**Course:** CS 520 Final Project  
**Team Members:** Henry Branham, Tuan Nguyen, Henry Yang, Sean Young  
**Dataset:** MSR 2027 Mining Challenge GitSkills Sample (`agent_skills_sample.db`)  
**Timestamp:** {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}

## Summary
For **Research Question 3** (*"Do skill copies follow the genealogy patterns known from code clones?"*), we implemented an automated clone detection and genealogy tracking pipeline. Our preliminary empirical findings on the GitSkills dataset show clear evidence of both verbatim (Type-1) and modified near-miss (Type-3) skill clones moving across software repositories.

| Metric | Measured Value | Notes / Significance |
|---|---:|---|
| **Total Analyzed File Occurrences** | `{total_occurrences:,}` | All discovered `SKILL.md` occurrences in sample |
| **Unique Content Hashes (SHA-1)** | `{unique_hashes:,}` | Distinct byte-for-byte skill contents |
| **Type-1 Exact Duplication Rate** | **`{duplication_rate:.1f}%`** | Demonstrates massive verbatim reuse without package managers |
| **Near-Miss Evaluation Sample** | `{len(df_skills):,}` | Distinct representative skills analyzed for pairwise text similarity |
| **Near-Miss Clone Pairs (Cosine $\\ge$ {similarity_threshold})** | **`{len(pairs):,}`** | Skills sharing high structural and semantic instruction overlap |
| **Cross-Repository Clone Pairs** | `{len(cross_repo_pairs):,}` | Clones propagating between different GitHub repositories |
| **Distinct-Content Near-Miss Clones** | `{len(distinct_hash_pairs):,}` | True Type-3 modified clones (customized prompts/tools) |
| **Identified Clone Families (Clusters)** | `{len(clusters)}` | Connected components of related skill lineages |
| **Largest Clone Family Size** | `{clusters[0]['cluster_size'] if clusters else 0}` | Largest network of adapted skill variations |
| **Median Diffusion Time Lag** | `{median_lag:.1f} days` | Time between original skill commit and clone commit |
"""
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_content)

    conn.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Experiment 3: Clone Detection and Genealogy")
    parser.add_argument("--sample-size", type=int, default=1500, help="Number of representative skills to analyze for near-miss clones")
    parser.add_argument("--threshold", type=float, default=0.80, help="Cosine similarity threshold for near-miss clones (default: 0.80)")
    parser.add_argument("--dense", action="store_true", help="Use dense SentenceTransformer embeddings instead of TF-IDF n-grams")
    parser.add_argument("--output-dir", type=str, default=os.path.join(PROJECT_ROOT, "experiments", "figures"), help="Directory to save output plots")
    parser.add_argument("--no-report", action="store_true", help="Skip writing markdown report file")

    args = parser.parse_args()
    report_file = None if args.no_report else os.path.join(PROJECT_ROOT, "reports", "experiment_3_preliminary_findings.md")

    run_experiment_3(
        sample_size=args.sample_size,
        similarity_threshold=args.threshold,
        use_dense=args.dense,
        output_dir=args.output_dir,
        report_path=report_file
    )
