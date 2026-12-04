"""
Experiment 3 Runner: Analyzing Agent Skill Clones and Genealogies
CS 520 Final Project - MSR 2027 Mining Challenge (GitSkills)

Answers RQ3: Do skill copies follow the genealogy patterns known from code clones?
Evaluates:
  - Type-1 Clones: Exact byte-for-byte SHA-1 matches (separating cross-repo vs intra-repo copies)
  - Type-2 Clones: Identical normalized instruction bodies with modified YAML frontmatter/formatting
  - Type-3 Clones: Modified near-miss copies via chunked TF-IDF similarity + dense MiniLM cross-validation
  - Clone Genealogies: Two-tier temporal directionality, verified ownership/authorship, statistical tests
"""

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.clone_detection import SkillCloneDetector
from src.db import (
    get_connection,
    get_table_counts,
    load_all_skill_occurrences,
    load_representative_skills,
)
from src.genealogy import CloneGenealogyTracker


def compute_threshold_sensitivity(
    detector: SkillCloneDetector,
    df_prepared: pd.DataFrame,
    thresholds: Tuple[float, ...] = (0.75, 0.80, 0.85, 0.90),
    main_threshold: float = 0.80,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[Dict[str, Any]], nx.Graph]:
    """
    Runs one chunked similarity pass at min(thresholds) and evaluates Type-3 pair and
    connected-component cluster counts across all candidate thresholds.
    """
    min_thresh = min(thresholds)
    all_pairs, _ = detector.find_near_miss_clones(
        df_prepared,
        similarity_threshold=min_thresh,
        exclude_same_body_sha=True,
    )

    sensitivity_rows = []
    main_pairs: List[Dict[str, Any]] = []
    main_graph = nx.Graph()

    for tau in sorted(thresholds):
        sub_pairs = [p for p in all_pairs if p["similarity"] >= tau]
        edge_graph = nx.Graph()
        edge_graph.add_edges_from((p["skill_1_idx"], p["skill_2_idx"]) for p in sub_pairs)
        components = [c for c in nx.connected_components(edge_graph) if len(c) >= 2]
        cross_cnt = sum(1 for p in sub_pairs if p["is_cross_repo"])

        sensitivity_rows.append({
            "threshold": tau,
            "pair_count": len(sub_pairs),
            "cross_repo_pairs": cross_cnt,
            "cluster_count": len(components),
            "largest_cluster": max((len(c) for c in components), default=0),
        })
        if abs(tau - main_threshold) < 1e-9:
            main_pairs = sub_pairs
            main_graph = detector.build_clone_graph(df_prepared, sub_pairs)

    return pd.DataFrame(sensitivity_rows), all_pairs, main_pairs, main_graph


def run_dense_cross_validation(
    df_prepared: pd.DataFrame,
    tfidf_pairs: List[Dict[str, Any]],
    threshold: float = 0.80,
    benchmark_size: int = 1000,
    max_candidate_pairs: int = 600,
    model_name: str = "all-MiniLM-L6-v2",
) -> Dict[str, Any]:
    """
    Cross-validates lexical TF-IDF Type-3 clones against dense SentenceTransformer embeddings:
    1) Direct cosine evaluation on a stratified sample of up to 600 TF-IDF Type-3 pairs.
    2) Discovery overlap benchmark on 1,000 deterministic skills comparing TF-IDF vs MiniLM.
    """
    dense_detector = SkillCloneDetector(
        similarity_threshold=threshold,
        use_dense_embeddings=True,
        embedding_model_name=model_name,
    )
    if not dense_detector.use_dense_embeddings or dense_detector.dense_model is None:
        return {"available": False}

    # Check 1: Sample up to max_candidate_pairs evenly across sorted TF-IDF similarity scores
    eval_pairs = tfidf_pairs
    if len(tfidf_pairs) > max_candidate_pairs:
        sorted_p = sorted(tfidf_pairs, key=lambda x: x["similarity"])
        step_idx = np.linspace(0, len(sorted_p) - 1, max_candidate_pairs, dtype=int)
        eval_pairs = [sorted_p[k] for k in step_idx]

    cand_indices = sorted({p["skill_1_idx"] for p in eval_pairs} | {p["skill_2_idx"] for p in eval_pairs})
    pair_dense_scores = []
    pair_tfidf_scores = []

    if cand_indices:
        idx_map = {orig_idx: pos for pos, orig_idx in enumerate(cand_indices)}
        cand_texts = [df_prepared.iloc[i]["cleaned_body"] for i in cand_indices]
        cand_emb = dense_detector.fit_transform_embeddings(cand_texts, already_cleaned=True)

        for p in eval_pairs:
            pos1 = idx_map[p["skill_1_idx"]]
            pos2 = idx_map[p["skill_2_idx"]]
            d_score = float(np.dot(cand_emb[pos1], cand_emb[pos2]))
            pair_dense_scores.append(d_score)
            pair_tfidf_scores.append(p["similarity"])

    # Check 2: Side-by-side discovery comparison on deterministic subset
    bench_n = min(benchmark_size, len(df_prepared))
    df_bench = df_prepared.iloc[:bench_n].reset_index(drop=True)

    tfidf_bench = SkillCloneDetector(similarity_threshold=threshold, use_dense_embeddings=False)
    tfidf_bench.fit_transform_embeddings(df_bench["cleaned_body"].tolist(), already_cleaned=True)
    bench_tfidf_pairs, _ = tfidf_bench.find_near_miss_clones(df_bench, similarity_threshold=threshold)

    dense_detector.fit_transform_embeddings(df_bench["cleaned_body"].tolist(), already_cleaned=True)
    bench_dense_pairs, _ = dense_detector.find_near_miss_clones(df_bench, similarity_threshold=threshold)

    t_set = {(p["skill_1_idx"], p["skill_2_idx"]) for p in bench_tfidf_pairs}
    d_set = {(p["skill_1_idx"], p["skill_2_idx"]) for p in bench_dense_pairs}
    overlap = t_set & d_set
    union = t_set | d_set

    spearman_r, spearman_p = (
        stats.spearmanr(pair_tfidf_scores, pair_dense_scores)
        if len(pair_dense_scores) >= 3
        else (np.nan, np.nan)
    )

    return {
        "available": True,
        "model_name": model_name,
        "candidate_skills_encoded": len(cand_indices),
        "candidate_pairs_evaluated": len(pair_dense_scores),
        "median_dense_score_on_tfidf_pairs": float(np.median(pair_dense_scores)) if pair_dense_scores else 0.0,
        "mean_dense_score_on_tfidf_pairs": float(np.mean(pair_dense_scores)) if pair_dense_scores else 0.0,
        "pct_validated_at_070": (
            float(np.mean(np.array(pair_dense_scores) >= 0.70) * 100.0) if pair_dense_scores else 0.0
        ),
        "pct_validated_at_080": (
            float(np.mean(np.array(pair_dense_scores) >= 0.80) * 100.0) if pair_dense_scores else 0.0
        ),
        "spearman_r": float(spearman_r) if not np.isnan(spearman_r) else None,
        "spearman_p": float(spearman_p) if not np.isnan(spearman_p) else None,
        "benchmark_size": bench_n,
        "bench_tfidf_pairs": len(t_set),
        "bench_dense_pairs": len(d_set),
        "bench_overlap_pairs": len(overlap),
        "bench_jaccard": len(overlap) / len(union) if union else 0.0,
        "bench_semantic_only_pairs": len(d_set - t_set),
        "bench_lexical_only_pairs": len(t_set - d_set),
    }


def run_statistical_tests(
    df_occurrences: pd.DataFrame,
    df_type1: pd.DataFrame,
    df_prepared: pd.DataFrame,
    type2_pairs: List[Dict[str, Any]],
    type3_pairs: List[Dict[str, Any]],
    type1_lineage: Dict[str, Any],
    df_type3_lineages: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Applies non-parametric and contingency statistical tests to validate RQ3 clone hypotheses.
    """
    results: Dict[str, Any] = {}

    # 1. Power-law log-log slope for Type-1 copy frequencies (rank-size / distribution slope)
    freq_counts = df_type1["copy_count"].value_counts().sort_index()
    valid_bins = freq_counts[freq_counts.index >= 2]
    if len(valid_bins) >= 5:
        slope, intercept, r_val, p_val, _ = stats.linregress(
            np.log10(valid_bins.index.astype(float)),
            np.log10(valid_bins.values.astype(float)),
        )
        results["powerlaw_loglog_slope"] = {"slope": float(slope), "r2": float(r_val ** 2), "p": float(p_val)}

    # 2. Chi-square test: Location Class vs Type-1 Cloned Status across all occurrences
    copied_shas = set(df_type1.loc[df_type1["is_cloned"], "file_sha"])
    occ_eval = df_occurrences.copy()
    occ_eval["clone_status"] = np.where(occ_eval["file_sha"].isin(copied_shas), "Type1_Copied", "Unique")
    contingency = pd.crosstab(occ_eval["location_class"], occ_eval["clone_status"])
    if contingency.shape[0] >= 2 and contingency.shape[1] == 2:
        chi2, p_chi, dof, _ = stats.chi2_contingency(contingency)
        n_total = contingency.values.sum()
        cramers_v = float(np.sqrt(chi2 / (n_total * (min(contingency.shape) - 1))))
        results["chi2_location_vs_copied"] = {
            "chi2": float(chi2),
            "p": float(p_chi),
            "dof": int(dof),
            "cramers_v": cramers_v,
            "rates_pct": (contingency["Type1_Copied"] / contingency.sum(axis=1) * 100.0).to_dict(),
        }

    # 3. Mann-Whitney U: Earliest ancestor stars vs downstream adopter stars (Type-1)
    # Using Tier 1 (commit_dt) and Tier 2 (repo_dt) separately for transparency
    for label, orig_key, adopt_key in [
        ("type1_stars_commit_order", "commit_origin_stars", "commit_adopter_median_stars"),
        ("type1_stars_repo_age_order", "origin_stars", "adopter_median_stars"),
    ]:
        orig_s = np.asarray(type1_lineage.get(orig_key, []), dtype=float)
        ad_s = np.asarray(type1_lineage.get(adopt_key, []), dtype=float)
        if len(orig_s) >= 5 and len(ad_s) >= 5:
            u_stat, p_u = stats.mannwhitneyu(orig_s, ad_s, alternative="two-sided")
            results[label] = {
                "n_groups": len(orig_s),
                "origin_median_stars": float(np.median(orig_s)),
                "adopter_median_stars": float(np.median(ad_s)),
                "origin_mean_stars": float(np.mean(orig_s)),
                "adopter_mean_stars": float(np.mean(ad_s)),
                "u_stat": float(u_stat),
                "p": float(p_u),
            }

    # 4. Ownership dominance test (Binomial test vs 50% baseline on cross-repo Type-1 & Type-3)
    inter_t1 = type1_lineage["cross_repo_inter_owner_shas"]
    intra_t1 = type1_lineage["cross_repo_intra_owner_shas"]
    if inter_t1 + intra_t1 > 0:
        binom_t1 = stats.binomtest(inter_t1, n=inter_t1 + intra_t1, p=0.5, alternative="greater")
        results["binom_type1_inter_owner"] = {
            "inter_owner": inter_t1,
            "intra_owner": intra_t1,
            "pct_inter": float(inter_t1 / (inter_t1 + intra_t1) * 100.0),
            "p": float(binom_t1.pvalue),
        }

    if not df_type3_lineages.empty:
        t3_cross = df_type3_lineages[df_type3_lineages["is_cross_repo"]]
        inter_t3 = int((t3_cross["ownership_pattern"] == "inter_owner").sum())
        intra_t3 = int((t3_cross["ownership_pattern"] == "intra_owner").sum())
        if inter_t3 + intra_t3 > 0:
            binom_t3 = stats.binomtest(inter_t3, n=inter_t3 + intra_t3, p=0.5, alternative="two-sided")
            results["binom_type3_ownership"] = {
                "inter_owner": inter_t3,
                "intra_owner": intra_t3,
                "pct_inter": float(inter_t3 / (inter_t3 + intra_t3) * 100.0),
                "pct_intra": float(intra_t3 / (inter_t3 + intra_t3) * 100.0),
                "p": float(binom_t3.pvalue),
            }

    # 5. Popularity -> Modification Hypothesis (Do Type-1 copied skills spawn more Type-2/Type-3 variants?)
    t2_shas = {p["sha_1"] for p in type2_pairs} | {p["sha_2"] for p in type2_pairs}
    t3_shas = {p["sha_1"] for p in type3_pairs} | {p["sha_2"] for p in type3_pairs}
    sha_stats = df_type1[["file_sha", "copy_count", "repo_count"]].copy()
    sha_stats["has_type3_variant"] = sha_stats["file_sha"].isin(t3_shas)
    sha_stats["has_type2_or_3_variant"] = sha_stats["file_sha"].isin(t2_shas | t3_shas)

    # Compare Type-1 copy count of skills that appear in Type-3 families vs those that don't
    prep_shas = set(df_prepared["file_sha"])
    sha_prep = sha_stats[sha_stats["file_sha"].isin(prep_shas)]
    grp_mod = sha_prep[sha_prep["has_type3_variant"]]["copy_count"]
    grp_nomod = sha_prep[~sha_prep["has_type3_variant"]]["copy_count"]
    if len(grp_mod) >= 5 and len(grp_nomod) >= 5:
        u_mod, p_mod = stats.mannwhitneyu(grp_mod, grp_nomod, alternative="two-sided")
        results["mannwhitney_popularity_vs_mutation"] = {
            "n_in_type3": int(len(grp_mod)),
            "n_not_in_type3": int(len(grp_nomod)),
            "type3_copied_pct": float((grp_mod > 1).mean() * 100.0),
            "other_copied_pct": float((grp_nomod > 1).mean() * 100.0),
            "type3_mean_copies": float(grp_mod.mean()),
            "other_mean_copies": float(grp_nomod.mean()),
            "u_stat": float(u_mod),
            "p": float(p_mod),
        }

    # 6. Skill body length: Type-3 clones vs non-Type-3 representative skills
    df_len = df_prepared.copy()
    df_len["in_type3"] = df_len["file_sha"].isin(t3_shas)
    len_t3 = df_len[df_len["in_type3"]]["cleaned_body_chars"]
    len_other = df_len[~df_len["in_type3"]]["cleaned_body_chars"]
    if len(len_t3) >= 5 and len(len_other) >= 5:
        u_len, p_len = stats.mannwhitneyu(len_t3, len_other, alternative="two-sided")
        results["mannwhitney_length_vs_type3"] = {
            "type3_median_chars": float(len_t3.median()),
            "other_median_chars": float(len_other.median()),
            "u_stat": float(u_len),
            "p": float(p_len),
        }

    return results


def extract_case_studies(
    df_prepared: pd.DataFrame,
    df_type1: pd.DataFrame,
    df_type2_groups: pd.DataFrame,
    type2_pairs: List[Dict[str, Any]],
    type3_clusters: List[Dict[str, Any]],
    df_type3_lineages: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Extracts concrete real-world Type-2 and Type-3 clone family case studies for inspection
    and visualization.
    """
    copy_map = dict(zip(df_type1["file_sha"], df_type1["copy_count"]))
    cases: Dict[str, Any] = {}

    # Case Study 1: Best cross-repo Type-2 clone pair (distinct frontmatter/formatting, identical body)
    def _safe_str(val: Any, fallback: str = "(unnamed)") -> str:
        if val is None or pd.isna(val) or str(val).strip() == "":
            return fallback
        return str(val).strip()

    cross_t2 = [p for p in type2_pairs if p["is_cross_repo"]]
    if cross_t2:
        sample_p = cross_t2[0]
        r1 = df_prepared.iloc[sample_p["skill_1_idx"]]
        r2 = df_prepared.iloc[sample_p["skill_2_idx"]]
        cases["type2_example"] = {
            "subtype": sample_p["subtype"],
            "repo_1": r1["repo_full_name"],
            "path_1": r1["path"],
            "name_1": _safe_str(r1.get("name")),
            "sha_1": r1["file_sha"][:10],
            "repo_2": r2["repo_full_name"],
            "path_2": r2["path"],
            "name_2": _safe_str(r2.get("name")),
            "sha_2": r2["file_sha"][:10],
            "cleaned_body_chars": int(r1["cleaned_body_chars"]),
            "body_preview": r1["raw_body"][:260].replace("\n", " "),
        }

    # Case Study 2: Compact, tightly connected multi-repo Type-3 clone family (3..7 variants across >=3 repos)
    compact_multi = [
        c for c in type3_clusters
        if c["repo_count"] >= 3 and 3 <= c["cluster_size"] <= 7
    ]
    if compact_multi:
        compact_multi.sort(key=lambda c: (c["repo_count"], c["mean_similarity"]), reverse=True)
        target_cluster = compact_multi[0]
    else:
        multi_repo_clusters = [c for c in type3_clusters if c["repo_count"] >= 3]
        target_cluster = multi_repo_clusters[0] if multi_repo_clusters else (type3_clusters[0] if type3_clusters else None)

    if target_cluster:
        nodes = target_cluster["nodes"]
        members = []
        for n in nodes:
            row = df_prepared.iloc[n]
            commit_ts = row.get("first_commit_at")
            repo_ts = row.get("repo_created_at")
            has_commit = commit_ts is not None and pd.notna(commit_ts) and str(commit_ts).strip() != ""
            has_repo_ts = repo_ts is not None and pd.notna(repo_ts) and str(repo_ts).strip() != ""
            effective_ts = str(commit_ts if has_commit else (repo_ts if has_repo_ts else "9999-12-31"))

            members.append({
                "node_idx": n,
                "repo": row["repo_full_name"],
                "owner": _safe_str(row.get("repo_owner"), ""),
                "name": _safe_str(row.get("name"), row["path"].split("/")[-2]),
                "path": row["path"],
                "sha": row["file_sha"],
                "stars": int(row["repo_stars"]) if pd.notnull(row.get("repo_stars")) else 0,
                "first_commit_at": commit_ts if has_commit else None,
                "repo_created_at": repo_ts if has_repo_ts else None,
                "effective_date": effective_ts[:10],
                "date_source": "commit" if has_commit else "repo_created",
                "type1_copies": int(copy_map.get(row["file_sha"], 1)),
                "cleaned_body_chars": int(row["cleaned_body_chars"]),
                "snippet": row["raw_body"][:220].replace("\n", " "),
            })

        members.sort(key=lambda x: (x["effective_date"], -x["stars"]))
        node_set = set(nodes)
        family_edges = (
            df_type3_lineages[
                df_type3_lineages["source_idx"].isin(node_set)
                & df_type3_lineages["target_idx"].isin(node_set)
            ].to_dict(orient="records")
            if not df_type3_lineages.empty
            else []
        )
        cases["type3_family"] = {
            "cluster": target_cluster,
            "members": members,
            "edges": family_edges,
        }

    return cases


def save_all_figures(
    output_dir: str,
    df_type1: pd.DataFrame,
    type1_lineage: Dict[str, Any],
    all_pairs_075: List[Dict[str, Any]],
    main_pairs: List[Dict[str, Any]],
    sensitivity_df: pd.DataFrame,
    type2_groups_df: pd.DataFrame,
    type3_clusters: List[Dict[str, Any]],
    df_lineages: pd.DataFrame,
    stat_results: Dict[str, Any],
    case_studies: Dict[str, Any],
    threshold: float,
) -> List[str]:
    """Generates and saves Figures 1-3 (updated full sample) and Figures 10-11 (genealogy & case study)."""
    saved_paths = []
    plt.rcParams.update({"axes.edgecolor": "#444444", "axes.linewidth": 0.8})

    # --- Figure 1: Type-1 Copy Distribution + Occurrence Taxonomy ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    copy_counts = df_type1["copy_count"]
    bins = np.logspace(0, np.log10(max(copy_counts.max(), 2)), 30)
    axes[0].hist(copy_counts, bins=bins, color="#2b5c8f", edgecolor="black", alpha=0.88)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("Type-1 Exact Clones: Copy Frequency (Log-Log)")
    axes[0].set_xlabel("Occurrences per Distinct File Hash (log)")
    axes[0].set_ylabel("Distinct Skill Contents (log)")
    axes[0].grid(True, which="both", ls="--", alpha=0.4)
    if "powerlaw_loglog_slope" in stat_results:
        pl = stat_results["powerlaw_loglog_slope"]
        axes[0].text(
            0.96, 0.92,
            f"Log-log slope = {pl['slope']:.2f}\n($R^2$ = {pl['r2']:.2f})",
            transform=axes[0].transAxes, ha="right", va="top",
            fontsize=9, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9),
        )

    # Panel B: Breakdown of all 29,786 occurrences by Type-1 propagation scope
    t1_single_occ = type1_lineage["singleton_shas"]
    t1_intra_occ = type1_lineage["intra_repo_only_occurrences"]
    cross_shas = df_type1[df_type1["is_cross_repo"]]
    t1_cross_occ = int(cross_shas["copy_count"].sum())
    t1_cross_intra_owner_shas = type1_lineage["cross_repo_intra_owner_shas"]
    t1_cross_inter_owner_shas = type1_lineage["cross_repo_inter_owner_shas"]

    labels = [
        "Unique\n(1 copy)",
        "Intra-Repo Only\n(Multi-harness)",
        "Cross-Repo\n(Intra-owner)",
        "Cross-Repo\n(Inter-owner)",
    ]
    sha_vals = [
        t1_single_occ,
        type1_lineage["intra_repo_only_shas"],
        t1_cross_intra_owner_shas,
        t1_cross_inter_owner_shas,
    ]
    colors = ["#7f8c8d", "#e67e22", "#3498db", "#2b5c8f"]
    bars = axes[1].bar(labels, sha_vals, color=colors, edgecolor="black", alpha=0.9)
    axes[1].set_title(f"Skill Reuse Taxonomy ({type1_lineage['unique_sha_count']:,} Distinct Hashes)")
    axes[1].set_ylabel("Distinct Skill Hashes (log scale)")
    axes[1].set_yscale("log")
    axes[1].grid(True, axis="y", ls="--", alpha=0.4)
    for bar, v in zip(bars, sha_vals):
        axes[1].annotate(
            f"{v:,}\n({v / type1_lineage['unique_sha_count'] * 100:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, v),
            xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.5,
        )
    axes[1].set_ylim(top=max(sha_vals) * 2.8)
    fig.tight_layout()
    p1 = os.path.join(output_dir, "figure1_type1_copy_distribution.png")
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved_paths.append(p1)

    # --- Figure 2: Near-Miss Similarity Histogram & Threshold Sensitivity ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    if all_pairs_075:
        scores_075 = [p["similarity"] for p in all_pairs_075]
        sns.histplot(scores_075, bins=25, color="#d95f02", kde=True, ax=axes[0])
        axes[0].axvline(threshold, color="#17212b", linestyle="--", linewidth=1.8, label=f"Cutoff = {threshold:.2f}")
        axes[0].set_title(f"Type-3 Near-Miss Similarity Distribution (Sim >= 0.75, n={len(scores_075):,})")
        axes[0].set_xlabel("Body Cosine Similarity (TF-IDF, YAML Stripped)")
        axes[0].set_ylabel("Modified Skill Pair Count")
        axes[0].legend()
        axes[0].grid(True, ls="--", alpha=0.4)

    if not sensitivity_df.empty:
        ax_l = axes[1]
        ax_r = ax_l.twinx()
        l1 = ax_l.plot(
            sensitivity_df["threshold"], sensitivity_df["pair_count"],
            marker="o", linewidth=2, color="#d95f02", label="Near-Miss Pairs",
        )
        l2 = ax_r.plot(
            sensitivity_df["threshold"], sensitivity_df["cluster_count"],
            marker="s", linewidth=2, linestyle="--", color="#2b5c8f", label="Clone Families",
        )
        ax_l.set_title("Threshold Sensitivity Across Full Sample")
        ax_l.set_xlabel("Cosine Similarity Cutoff")
        ax_l.set_ylabel("Type-3 Clone Pairs", color="#d95f02")
        ax_r.set_ylabel("Connected Clone Families", color="#2b5c8f")
        ax_l.set_xticks(sensitivity_df["threshold"])
        ax_l.grid(True, ls="--", alpha=0.4)
        lines = l1 + l2
        ax_l.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8.5)
    fig.tight_layout()
    p2 = os.path.join(output_dir, "figure2_near_miss_similarity_hist.png")
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    saved_paths.append(p2)

    # --- Figure 3: Clone Cluster Sizes (Type-2 + Type-3) ---
    fig, ax = plt.subplots(figsize=(9, 4.8))
    t3_sizes = pd.Series([c["cluster_size"] for c in type3_clusters], dtype=int).value_counts().sort_index()
    t2_sizes = (
        type2_groups_df["variant_sha_count"].value_counts().sort_index()
        if not type2_groups_df.empty
        else pd.Series(dtype=int)
    )
    all_sizes = sorted(set(t3_sizes.index).union(set(t2_sizes.index)))
    x = np.arange(len(all_sizes))
    width = 0.38
    y_t3 = [int(t3_sizes.get(s, 0)) for s in all_sizes]
    y_t2 = [int(t2_sizes.get(s, 0)) for s in all_sizes]

    b1 = ax.bar(x - width / 2, y_t3, width, label=f"Type-3 Near-Miss Families ({len(type3_clusters)})", color="#2b5c8f", edgecolor="black")
    b2 = ax.bar(x + width / 2, y_t2, width, label=f"Type-2 Frontmatter/Fmt Groups ({len(type2_groups_df)})", color="#1b9e77", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in all_sizes])
    ax.set_title("Skill Clone Family Sizes Across Full Sample (Type-2 vs Type-3)")
    ax.set_xlabel("Number of Distinct Skill Variants in Family")
    ax.set_ylabel("Count of Clone Families (log scale)" if max(y_t3 + y_t2 + [1]) > 50 else "Count of Clone Families")
    if max(y_t3 + y_t2 + [1]) > 50:
        ax.set_yscale("log")
        ax.set_ylim(top=max(y_t3 + y_t2) * 2.5)
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend()
    for bar_grp in (b1, b2):
        for bar in bar_grp:
            h = bar.get_height()
            if h > 0:
                ax.annotate(f"{int(h)}", (bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    p3 = os.path.join(output_dir, "figure3_clone_cluster_sizes.png")
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved_paths.append(p3)

    # --- Figure 10: Genealogy, Ownership Diffusion & Repository Popularity Asymmetry ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    # Panel A: Inter-owner vs Intra-owner across cross-repo Type-1 groups and Type-3 pairs
    categories = ["Type-1\nCross-Repo SHAs", "Type-3\nCross-Repo Pairs"]
    t1_tot = max(type1_lineage["cross_repo_inter_owner_shas"] + type1_lineage["cross_repo_intra_owner_shas"], 1)
    t1_inter_pct = type1_lineage["cross_repo_inter_owner_shas"] / t1_tot * 100.0
    t1_intra_pct = 100.0 - t1_inter_pct

    if not df_lineages.empty:
        t3_cross = df_lineages[df_lineages["is_cross_repo"]]
        t3_inter = int((t3_cross["ownership_pattern"] == "inter_owner").sum())
        t3_intra = int((t3_cross["ownership_pattern"] == "intra_owner").sum())
        t3_tot = max(t3_inter + t3_intra, 1)
        t3_inter_pct = t3_inter / t3_tot * 100.0
        t3_intra_pct = 100.0 - t3_inter_pct
    else:
        t3_inter_pct, t3_intra_pct = 0.0, 0.0

    inter_vals = [t1_inter_pct, t3_inter_pct]
    intra_vals = [t1_intra_pct, t3_intra_pct]
    axes[0].bar(categories, inter_vals, label="Inter-Owner Adoption", color="#2b5c8f", edgecolor="black")
    axes[0].bar(categories, intra_vals, bottom=inter_vals, label="Intra-Owner Reuse", color="#a6bddb", edgecolor="black")
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Share of Cross-Repo Lineages (%)")
    axes[0].set_title("A. Owner Boundary Crossing")
    axes[0].legend(loc="lower right", fontsize=8)
    for i, (iv, inv) in enumerate(zip(inter_vals, intra_vals)):
        axes[0].text(i, iv / 2, f"{iv:.1f}%\nInter", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        if inv >= 6:
            axes[0].text(i, iv + inv / 2, f"{inv:.1f}%", ha="center", va="center", color="#17212b", fontsize=8.5)

    # Panel B: Ancestor vs Adopter Repository Stars (Tier 1 Commit Order & Tier 2 Repo-Age Order)
    box_data = []
    box_labels = []
    if type1_lineage.get("commit_origin_stars") and type1_lineage.get("commit_adopter_median_stars"):
        box_data.append(np.log10(np.asarray(type1_lineage["commit_origin_stars"]) + 1.0))
        box_labels.append("Commit Origin\n(Tier 1)")
        box_data.append(np.log10(np.asarray(type1_lineage["commit_adopter_median_stars"]) + 1.0))
        box_labels.append("Commit Adopter\n(Tier 1)")
    if type1_lineage.get("origin_stars") and type1_lineage.get("adopter_median_stars"):
        box_data.append(np.log10(np.asarray(type1_lineage["origin_stars"]) + 1.0))
        box_labels.append("Oldest Repo\n(Tier 2)")
        box_data.append(np.log10(np.asarray(type1_lineage["adopter_median_stars"]) + 1.0))
        box_labels.append("Later Adopters\n(Tier 2)")

    if box_data:
        bp = axes[1].boxplot(box_data, tick_labels=box_labels, patch_artist=True, showfliers=False)
        box_colors = ["#1b9e77", "#b2e2e2", "#2b5c8f", "#bdd7e7"][:len(box_data)]
        for patch, col in zip(bp["boxes"], box_colors):
            patch.set_facecolor(col)
        axes[1].set_ylabel(r"$\log_{10}(\mathrm{Stars} + 1)$")
        axes[1].set_title("B. Origin vs Adopter Popularity")
        axes[1].grid(True, axis="y", ls="--", alpha=0.4)
        axes[1].tick_params(axis="x", labelsize=8)
        stat_anno = stat_results.get("type1_stars_commit_order") or stat_results.get("type1_stars_repo_age_order")
        if stat_anno:
            axes[1].text(
                0.5, 0.94,
                f"Median: {stat_anno['origin_median_stars']:.1f} vs {stat_anno['adopter_median_stars']:.1f} stars (p={stat_anno['p']:.2e})",
                transform=axes[1].transAxes, ha="center", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85),
            )

    # Panel C: Temporal Diffusion ECDF (Type-1 Repo Age Span & Type-3 Commit Lag summary)
    r_lags = np.sort(np.asarray([x for x in type1_lineage.get("repo_age_lags_days", []) if x >= 0], dtype=float))
    t3_clags = sorted(df_lineages["commit_lag_days"].dropna().tolist()) if not df_lineages.empty else []
    if len(r_lags) > 0:
        x_ecdf = np.log10(r_lags + 1.0)
        y_ecdf = np.linspace(0, 100, len(r_lags))
        axes[2].plot(x_ecdf, y_ecdf, color="#2b5c8f", linewidth=2.2,
                     label=f"Type-1 Repo Age Span (med={np.median(r_lags):.0f}d, n={len(r_lags):,})")
        axes[2].axvline(np.log10(np.median(r_lags) + 1.0), color="#2b5c8f", linestyle=":", linewidth=1.4)
    if t3_clags:
        t3_arr = np.sort(np.asarray(t3_clags, dtype=float))
        axes[2].plot(np.log10(t3_arr + 1.0), np.linspace(0, 100, len(t3_arr)),
                     color="#d95f02", linewidth=2.2, linestyle="--",
                     label=f"Type-3 Commit Lag (med={np.median(t3_arr):.1f}d, mean={np.mean(t3_arr):.1f}d, n={len(t3_arr)})")
    tick_days = [0, 7, 30, 180, 365, 1095]
    axes[2].set_xticks([np.log10(d + 1.0) for d in tick_days])
    axes[2].set_xticklabels(["0d", "7d", "30d", "180d", "1y", "3y"])
    axes[2].set_title("C. Temporal Diffusion ECDF")
    axes[2].set_xlabel("Time Offset Between Origin & Adopter (log scale)")
    axes[2].set_ylabel("Cumulative Copy Share (%)")
    axes[2].set_ylim(0, 104)
    axes[2].legend(loc="lower right", fontsize=7.5)
    axes[2].grid(True, ls="--", alpha=0.4)

    fig.tight_layout()
    p10 = os.path.join(output_dir, "figure10_genealogy_diffusion.png")
    fig.savefig(p10, dpi=300)
    plt.close(fig)
    saved_paths.append(p10)

    # --- Figure 11: Concrete Type-3 Clone Family Genealogy Visualization ---
    if "type3_family" in case_studies:
        fam = case_studies["type3_family"]
        members = fam["members"][:8]
        member_idxs = {m["node_idx"] for m in members}
        rank_map = {m["node_idx"]: idx for idx, m in enumerate(members)}
        edge_lookup = {}
        for e in fam["edges"]:
            u, v = e["source_idx"], e["target_idx"]
            if u in member_idxs and v in member_idxs:
                edge_lookup[(u, v)] = e
                edge_lookup[(v, u)] = e

        fig, ax = plt.subplots(figsize=(13, 5.8))
        DG = nx.DiGraph()
        for idx, m in enumerate(members):
            owner, repo_short = (m["repo"].split("/", 1) + [""])[:2]
            label = (
                f"{owner[:16]}/{repo_short[:22]}\n"
                f"{m['effective_date']} ({m['date_source']}) | {m['stars']}* | {m['type1_copies']}x"
            )
            DG.add_node(m["node_idx"], label=label, order=idx)

        # Gentle alternating layout so top and bottom callout labels never collide with arrows
        pos = {
            m["node_idx"]: (rank, 0.22 if rank % 2 == 0 else -0.22)
            for rank, m in enumerate(members)
        }

        # Faint background clique links for secondary pairwise relationships
        secondary_edges = []
        backbone_edges = []
        for idx in range(1, len(members)):
            child_nid = members[idx]["node_idx"]
            # Pick chronologically earlier node with highest similarity as primary parent
            best_parent = None
            best_sim = -1.0
            for prev_idx in range(idx):
                cand_parent = members[prev_idx]["node_idx"]
                e = edge_lookup.get((cand_parent, child_nid))
                if e and e["similarity"] > best_sim:
                    best_sim = e["similarity"]
                    best_parent = (cand_parent, child_nid, e["similarity"], e["direction_resolved"])
            if best_parent:
                backbone_edges.append(best_parent)

        backbone_set = {(u, v) for u, v, _, _ in backbone_edges}
        for e in fam["edges"]:
            u, v = e["source_idx"], e["target_idx"]
            if u in member_idxs and v in member_idxs:
                if (u, v) not in backbone_set and (v, u) not in backbone_set:
                    if rank_map[u] < rank_map[v]:
                        secondary_edges.append((u, v))

        if secondary_edges:
            nx.draw_networkx_edges(
                DG, pos, edgelist=secondary_edges, arrows=False,
                width=0.9, style="dotted", alpha=0.28, edge_color="#7f8c8d", ax=ax,
            )

        for u, v, sim, resolved in backbone_edges:
            nx.draw_networkx_edges(
                DG, pos, edgelist=[(u, v)],
                arrowstyle="-|>" if resolved else "-",
                arrowsize=18, width=2.3, edge_color="#17212b", ax=ax,
                min_source_margin=16, min_target_margin=16,
            )
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            ax.text(
                (x1 + x2) / 2, (y1 + y2) / 2,
                f"sim={sim:.2f}",
                ha="center", va="center", fontsize=8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#9aa8b6"),
                zorder=5,
            )

        node_colors = ["#d95f02" if rank == 0 else "#2b5c8f" for rank in range(len(members))]
        nx.draw_networkx_nodes(
            DG, pos, nodelist=[m["node_idx"] for m in members],
            node_color=node_colors, node_size=950, edgecolors="black", ax=ax,
        )

        for rank, m in enumerate(members):
            nid = m["node_idx"]
            xv, yv = pos[nid]
            is_upper = rank % 2 == 0
            ax.text(
                xv, yv + (0.20 if is_upper else -0.20),
                DG.nodes[nid]["label"],
                ha="center", va="bottom" if is_upper else "top", fontsize=8.2,
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    facecolor="#fff3e6" if rank == 0 else "#f4f7fa",
                    edgecolor="#d95f02" if rank == 0 else "#2b5c8f",
                ),
                zorder=6,
            )

        skill_title = members[0]["name"]
        ax.set_title(
            f"Chronological Genealogy Case Study: '{skill_title}' Clone Family "
            f"(Cluster #{fam['cluster']['cluster_id']}, Mean Sim={fam['cluster']['mean_similarity']:.3f})",
            fontsize=12, fontweight="bold", pad=12,
        )
        ax.set_xlim(-0.7, max(len(members) - 0.3, 1.5))
        ax.set_ylim(-0.95, 0.95)
        ax.axis("off")
        fig.tight_layout()
        p11 = os.path.join(output_dir, "figure11_clone_family_case_study.png")
        fig.savefig(p11, dpi=300)
        plt.close(fig)
        saved_paths.append(p11)

    return saved_paths


def write_findings_report(
    report_path: str,
    context: Dict[str, Any],
) -> None:
    """Writes comprehensive markdown findings report for Experiment 3."""
    t1 = context["type1_lineage"]
    stats_res = context["stat_results"]
    dense_res = context["dense_val"]
    sens_df = context["sensitivity_df"]
    cases = context["case_studies"]

    t1_dup_rate = (1.0 - context["unique_hashes"] / context["total_occurrences"]) * 100.0
    t3_cross = context["df_lineages"][context["df_lineages"]["is_cross_repo"]] if not context["df_lineages"].empty else pd.DataFrame()
    t3_inter_owner = int((t3_cross["ownership_pattern"] == "inter_owner").sum()) if not t3_cross.empty else 0
    t3_intra_owner = int((t3_cross["ownership_pattern"] == "intra_owner").sum()) if not t3_cross.empty else 0
    t3_known_auth = context["df_lineages"][context["df_lineages"]["author_pattern"] != "unknown_author"] if not context["df_lineages"].empty else pd.DataFrame()
    t3_inter_auth = int((t3_known_auth["author_pattern"] == "inter_author").sum()) if not t3_known_auth.empty else 0

    lines = [
        "# Experiment 3 Final Findings: Agent Skill Clones & Genealogies",
        "**Course:** CS 520 Final Project  ",
        "**Research Question (RQ3):** *Do skill copies follow the genealogy patterns known from code clones?*  ",
        f"**Dataset:** MSR 2027 GitSkills Sample (`agent_skills_sample.db`)  ",
        f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        "",
        "## 1. Core Summary Metrics (Full Sample Coverage)",
        "",
        "| Category | Metric | Measured Value | Scope / Notes |",
        "|---|---|---:|---|",
        f"| **Dataset** | Total `SKILL.md` occurrences | `{context['total_occurrences']:,}` | 100% of artifacts table (`{context['total_repos']:,}` repos) |",
        f"| **Type-1 (Exact)** | Unique SHA-1 hashes | `{context['unique_hashes']:,}` | Verbatim duplication rate: **`{t1_dup_rate:.1f}%`** |",
        f"| **Type-1 Scope** | Cross-repo copied hashes | `{t1['cross_repo_shas']:,}` | Span `{t1['cross_repo_occurrences']:,}` files (`{t1['cross_repo_inter_owner_shas']:,}` inter-owner vs `{t1['cross_repo_intra_owner_shas']:,}` intra-owner) |",
        f"| **Type-1 Scope** | Intra-repo multi-harness hashes | `{t1['intra_repo_only_shas']:,}` | Identical skill duplicated across agent folders in 1 repo (`{t1['intra_repo_only_occurrences']:,}` files) |",
        f"| **Corpus (T2/T3)** | Qualifying distinct skills analyzed | `{context['prepared_count']:,}` | YAML frontmatter stripped; cleaned body `>= 50` chars |",
        f"| **Type-2 (Norm.)** | Identical-body clone groups | `{len(context['type2_groups']):,}` | `{context['type2_variant_shas']:,}` SHAs across `{len(context['type2_pairs']):,}` pairs (`{context['t2_fm_only']}` frontmatter-only edits) |",
        f"| **Type-3 (Near-Miss)** | Modified pairs (TF-IDF >= {context['threshold']:.2f}) | `{len(context['main_pairs']):,}` | `{context['main_cross_pairs']:,}` cross-repo; `{len(context['type3_clusters']):,}` connected families (max size `{context['largest_cluster_size']}`) |",
        f"| **Genealogy** | Type-3 inter-owner vs intra-owner | `{t3_inter_owner:,}` / `{t3_intra_owner:,}` | `{t3_inter_owner / max(t3_inter_owner + t3_intra_owner, 1) * 100:.1f}%` cross-owner (verified via `repos.owner`) |",
        f"| **Genealogy** | Type-3 verified commit authors | `{t3_inter_auth:,}` inter / `{len(t3_known_auth) - t3_inter_auth:,}` intra | Computed strictly where both `first_commit_author` fields exist (`{len(t3_known_auth)}` pairs) |",
        "",
        "## 2. Threshold Sensitivity (TF-IDF, YAML Stripped)",
        "",
        "| Cosine Threshold | Near-Miss Pairs | Cross-Repo Pairs | Clone Families | Largest Family |",
        "|---:|---:|---:|---:|---:|",
    ]
    for _, r in sens_df.iterrows():
        lines.append(
            f"| `{r['threshold']:.2f}` | `{int(r['pair_count']):,}` | `{int(r['cross_repo_pairs']):,}` | `{int(r['cluster_count']):,}` | `{int(r['largest_cluster']):,}` |"
        )

    if dense_res.get("available"):
        lines += [
            "",
            "## 3. Dense Neural Cross-Validation (`all-MiniLM-L6-v2`)",
            f"- Encoded `{dense_res['candidate_skills_encoded']:,}` candidate skills involved in TF-IDF Type-3 pairs: median dense similarity = **`{dense_res['median_dense_score_on_tfidf_pairs']:.3f}`**, `{dense_res['pct_validated_at_070']:.1f}%` achieve dense cosine `>= 0.70`, `{dense_res['pct_validated_at_080']:.1f}%` achieve `>= 0.80` (Spearman $\\rho = {dense_res['spearman_r']:.3f}$)." if dense_res["spearman_r"] is not None else "- Insufficient pairs for correlation.",
            f"- Side-by-side `{dense_res['benchmark_size']:,}`-skill subset benchmark (`>= {context['threshold']:.2f}`): TF-IDF found `{dense_res['bench_tfidf_pairs']:,}` pairs, MiniLM found `{dense_res['bench_dense_pairs']:,}` pairs (overlap: `{dense_res['bench_overlap_pairs']:,}`, Jaccard: `{dense_res['bench_jaccard']:.2f}`, MiniLM-only semantic clones: `{dense_res['bench_semantic_only_pairs']:,}`).",
        ]

    lines += ["", "## 4. Statistical Tests", ""]
    if "powerlaw_loglog_slope" in stats_res:
        pl = stats_res["powerlaw_loglog_slope"]
        lines.append(f"- **Power-Law Scaling (Type-1 Copies):** Log-log frequency slope = `{pl['slope']:.3f}` ($R^2 = {pl['r2']:.3f}$, $p = {pl['p']:.2e}$).")
    if "chi2_location_vs_copied" in stats_res:
        ch = stats_res["chi2_location_vs_copied"]
        rates = ", ".join(f"{k}: {v:.1f}%" for k, v in ch["rates_pct"].items())
        lines.append(f"- **Location Class vs Duplication ($\\chi^2$):** $\\chi^2 = {ch['chi2']:.2f}$ ($dof={ch['dof']}$, Cramér's $V = {ch['cramers_v']:.3f}$, $p = {ch['p']:.2e}$). Copy rates: {rates}.")
    if "type1_stars_commit_order" in stats_res:
        st = stats_res["type1_stars_commit_order"]
        lines.append(f"- **Type-1 Ancestor vs Adopter Popularity (Tier 1 Commit Order, $n={st['n_groups']}$ groups):** Origin median `{st['origin_median_stars']:.1f}` stars (mean `{st['origin_mean_stars']:.1f}`) vs adopter median `{st['adopter_median_stars']:.1f}` stars (mean `{st['adopter_mean_stars']:.1f}`), Mann-Whitney $p = {st['p']:.2e}$.")
    if "type1_stars_repo_age_order" in stats_res:
        st = stats_res["type1_stars_repo_age_order"]
        lines.append(f"- **Type-1 Oldest Repo vs Later Repo Popularity (Tier 2 Repo Age, $n={st['n_groups']:,}$ groups):** Oldest median `{st['origin_median_stars']:.1f}` stars (mean `{st['origin_mean_stars']:.1f}`) vs adopter median `{st['adopter_median_stars']:.1f}` stars (mean `{st['adopter_mean_stars']:.1f}`), Mann-Whitney $p = {st['p']:.2e}$.")
    if "mannwhitney_popularity_vs_mutation" in stats_res:
        mp = stats_res["mannwhitney_popularity_vs_mutation"]
        lines.append(f"- **Does Popularity Breed Mutation? (Type-1 Copy Count of Type-3 Clones vs Non-Clones):** Type-3 modified skills have Type-1 copying rate `{mp['type3_copied_pct']:.1f}%` (mean `{mp['type3_mean_copies']:.2f}` copies) vs `{mp['other_copied_pct']:.1f}%` (mean `{mp['other_mean_copies']:.2f}` copies), Mann-Whitney $p = {mp['p']:.2e}$.")
    if "mannwhitney_length_vs_type3" in stats_res:
        ml = stats_res["mannwhitney_length_vs_type3"]
        lines.append(f"- **Prompt Length Effect:** Type-3 clone median `{ml['type3_median_chars']:.0f}` cleaned chars vs non-Type-3 `{ml['other_median_chars']:.0f}` chars (Mann-Whitney $p = {ml['p']:.2e}$).")
    if "binom_type1_inter_owner" in stats_res:
        bt1 = stats_res["binom_type1_inter_owner"]
        lines.append(f"- **Inter-Owner Dominance (Type-1):** `{bt1['inter_owner']:,}` inter-owner vs `{bt1['intra_owner']:,}` intra-owner (`{bt1['pct_inter']:.1f}%`, one-sided binomial $p = {bt1['p']:.2e}$).")
    if "binom_type3_ownership" in stats_res:
        bt3 = stats_res["binom_type3_ownership"]
        lines.append(
            f"- **Intra-Owner Dominance (Type-3 Cross-Repo):** `{bt3['intra_owner']:,}` intra-owner (`{bt3['pct_intra']:.1f}%`) vs "
            f"`{bt3['inter_owner']:,}` inter-owner (`{bt3['pct_inter']:.1f}%`), two-sided binomial $p = {bt3['p']:.2e}$."
        )

    if "type2_example" in cases or "type3_family" in cases:
        lines += ["", "## 5. Qualitative Case Studies", ""]
    if "type2_example" in cases:
        ex2 = cases["type2_example"]
        lines += [
            f"### Type-2 Clone Example (`{ex2['subtype']}`)",
            f"- **Repo 1:** `{ex2['repo_1']}` (`{ex2['path_1']}`, name=`{ex2['name_1']}`, SHA `{ex2['sha_1']}`)",
            f"- **Repo 2:** `{ex2['repo_2']}` (`{ex2['path_2']}`, name=`{ex2['name_2']}`, SHA `{ex2['sha_2']}`)",
            f"- **Normalized Body Length:** `{ex2['cleaned_body_chars']}` chars (100% identical instruction body)",
            f"- **Excerpt:** `{ex2['body_preview']}...`",
            "",
        ]
    if "type3_family" in cases:
        fam = cases["type3_family"]
        lines.append(f"### Top Multi-Repo Type-3 Clone Family (Cluster #{fam['cluster']['cluster_id']}, Mean Cosine = `{fam['cluster']['mean_similarity']:.3f}`)")
        for m in fam["members"][:8]:
            lines.append(
                f"- `{m['repo']}` (`{m['effective_date']}` [{m['date_source']}], `{m['stars']}` stars, `{m['type1_copies']}x` exact copies, name=`{m['name']}`): `{m['cleaned_body_chars']}` chars"
            )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_experiment_3(
    sample_size: Optional[int] = None,
    similarity_threshold: float = 0.80,
    only_valid_frontmatter: bool = False,
    skip_dense_val: bool = False,
    output_dir: str = os.path.join(PROJECT_ROOT, "experiments", "figures"),
    report_path: Optional[str] = os.path.join(PROJECT_ROOT, "reports", "experiment_3_final_findings.md"),
) -> Dict[str, Any]:
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)
    if report_path:
        os.makedirs(os.path.dirname(report_path), exist_ok=True)

    print("=" * 74)
    print("CS 520 Final Project: Experiment 3 (Clone Detection & Genealogies - Full DB)")
    print("=" * 74)

    conn = get_connection()
    try:
        counts = get_table_counts(conn)
        print(f"[1/7] Database connected: {counts.get('artifacts', 0):,} artifacts | {counts.get('repos', 0):,} repos")

        df_occurrences = load_all_skill_occurrences(conn, include_repo_metadata=True)
        total_occurrences = len(df_occurrences)
        unique_hashes = df_occurrences["file_sha"].nunique()
        duplication_rate = (1.0 - unique_hashes / total_occurrences) * 100.0
        print(f"      Total occurrences: {total_occurrences:,} | Unique SHAs: {unique_hashes:,} | Duplication: {duplication_rate:.1f}%")

        # Step 2: Type-1 Clones + Type-1 Genealogy
        detector = SkillCloneDetector(similarity_threshold=similarity_threshold, use_dense_embeddings=False)
        tracker = CloneGenealogyTracker()

        df_type1 = detector.detect_type1_clones(df_occurrences)
        type1_lineage = tracker.trace_type1_lineages(df_occurrences)

        print(f"\n[2/7] Type-1 Exact Clone Breakdown:")
        print(f"      - Singletons (1 copy): {type1_lineage['singleton_shas']:,} SHAs")
        print(f"      - Intra-repo multi-harness clones: {type1_lineage['intra_repo_only_shas']:,} SHAs ({type1_lineage['intra_repo_only_occurrences']:,} files)")
        print(f"      - Cross-repo exact clones: {type1_lineage['cross_repo_shas']:,} SHAs ({type1_lineage['cross_repo_occurrences']:,} files)")
        print(f"        -> Inter-owner SHAs: {type1_lineage['cross_repo_inter_owner_shas']:,} | Intra-owner SHAs: {type1_lineage['cross_repo_intra_owner_shas']:,}")
        if type1_lineage["commit_lags_days"]:
            print(f"        -> Verified commit lag (n={len(type1_lineage['commit_lags_days']):,} copies): median {np.median(type1_lineage['commit_lags_days']):.1f} days")
        ta = type1_lineage["tier_agreement"]
        if ta["agree"] + ta["disagree"] > 0:
            print(f"        -> Tier-1/Tier-2 directional agreement: {ta['agree']}/{ta['agree'] + ta['disagree']} ({ta['agree'] / (ta['agree'] + ta['disagree']) * 100:.1f}%)")

        # Step 3: Load & Prepare All Deduplicated Primary Skills (YAML Stripped)
        print(f"\n[3/7] Loading deduplicated primary skills (limit={sample_size or 'ALL'}, valid_fm_only={only_valid_frontmatter})...")
        df_raw = load_representative_skills(
            conn,
            limit=sample_size,
            only_valid_frontmatter=only_valid_frontmatter,
            min_body_chars=80,
            include_repo_metadata=True,
        )
        df_prepared = detector.prepare_skill_corpus(df_raw, min_cleaned_chars=50)
        print(f"      Prepared {len(df_prepared):,} skills after YAML frontmatter removal & body normalization.")

        # Step 4: Type-2 Clones (Identical Normalized Body)
        type2_groups_df, type2_pairs = detector.detect_type2_clones(df_prepared)
        t2_fm_only = int((type2_groups_df["subtype"] == "frontmatter_only").sum()) if not type2_groups_df.empty else 0
        type2_variant_shas = int(type2_groups_df["variant_sha_count"].sum()) if not type2_groups_df.empty else 0
        print(f"\n[4/7] Type-2 Clones (Identical Normalized Instruction Body, Distinct SHA-1):")
        print(f"      - Groups: {len(type2_groups_df):,} ({type2_variant_shas:,} distinct SHAs across {len(type2_pairs):,} pairs)")
        print(f"      - Subtypes: {t2_fm_only} frontmatter-only edits, {len(type2_groups_df) - t2_fm_only} formatting/URL edits")

        # Step 5: Type-3 Near-Miss Detection & Threshold Sensitivity + Dense Validation
        print(f"\n[5/7] Computing full-corpus TF-IDF similarity & threshold sensitivity...")
        detector.fit_transform_embeddings(df_prepared["cleaned_body"].tolist(), already_cleaned=True)
        sensitivity_df, all_pairs_075, main_pairs, main_graph = compute_threshold_sensitivity(
            detector,
            df_prepared,
            thresholds=(0.75, 0.80, 0.85, 0.90),
            main_threshold=similarity_threshold,
        )
        type3_clusters = detector.extract_clone_clusters(main_graph, min_cluster_size=2)
        main_cross_pairs = sum(1 for p in main_pairs if p["is_cross_repo"])
        largest_cluster_size = type3_clusters[0]["cluster_size"] if type3_clusters else 0

        print(f"      Threshold sensitivity:")
        for _, r in sensitivity_df.iterrows():
            print(f"        tau >= {r['threshold']:.2f} : {int(r['pair_count']):,} pairs ({int(r['cross_repo_pairs']):,} cross-repo) | {int(r['cluster_count']):,} families (max size {int(r['largest_cluster'])})")

        dense_val = (
            {"available": False}
            if skip_dense_val
            else run_dense_cross_validation(df_prepared, main_pairs, threshold=similarity_threshold)
        )
        if dense_val.get("available"):
            print(f"      Dense MiniLM validation on {dense_val['candidate_pairs_evaluated']:,} TF-IDF pairs:")
            print(
                f"        Median MiniLM sim={dense_val['median_dense_score_on_tfidf_pairs']:.3f} | "
                f">=0.70: {dense_val['pct_validated_at_070']:.1f}% | >=0.80: {dense_val['pct_validated_at_080']:.1f}%"
            )
            print(
                f"        {dense_val['benchmark_size']:,}-skill benchmark: TF-IDF={dense_val['bench_tfidf_pairs']:,}, "
                f"MiniLM={dense_val['bench_dense_pairs']:,}, overlap={dense_val['bench_overlap_pairs']:,} (Jaccard={dense_val['bench_jaccard']:.2f})"
            )

        # Step 6: Genealogy & Statistical Evaluation
        print("\n[6/7] Tracing Type-2/Type-3 lineages and running statistical tests...")
        df_lineages = tracker.trace_lineage(main_pairs, df_prepared)
        DG = tracker.build_diffusion_network(df_lineages)
        print(f"      Directed cross-repo Type-3 diffusion graph: {DG.number_of_nodes()} nodes, {DG.number_of_edges()} verified edges")
        if not df_lineages.empty:
            print(f"      Ownership patterns: {df_lineages['ownership_pattern'].value_counts().to_dict()}")
            print(f"      Author patterns:    {df_lineages['author_pattern'].value_counts().to_dict()}")
            print(f"      Timestamp source:   {df_lineages['timestamp_source'].value_counts().to_dict()}")
            clags = df_lineages["commit_lag_days"].dropna()
            if len(clags) > 0:
                print(f"      Verified Type-3 commit lag (n={len(clags)}): median {clags.median():.1f} days (mean {clags.mean():.1f}d)")
            tagree = df_lineages["tier1_tier2_agree"].dropna()
            if len(tagree) > 0:
                print(f"      Type-3 Tier-1/Tier-2 directional agreement: {int(tagree.sum())}/{len(tagree)} ({tagree.mean() * 100:.1f}%)")

        stat_results = run_statistical_tests(
            df_occurrences=df_occurrences,
            df_type1=df_type1,
            df_prepared=df_prepared,
            type2_pairs=type2_pairs,
            type3_pairs=main_pairs,
            type1_lineage=type1_lineage,
            df_type3_lineages=df_lineages,
        )
        for k, v in stat_results.items():
            print(f"      Stat [{k}]: {v}")

        # Step 7: Case Studies, Figures & Final Report
        print("\n[7/7] Extracting case studies and generating final visualizations...")
        case_studies = extract_case_studies(
            df_prepared=df_prepared,
            df_type1=df_type1,
            df_type2_groups=type2_groups_df,
            type2_pairs=type2_pairs,
            type3_clusters=type3_clusters,
            df_type3_lineages=df_lineages,
        )
        saved_figs = save_all_figures(
            output_dir=output_dir,
            df_type1=df_type1,
            type1_lineage=type1_lineage,
            all_pairs_075=all_pairs_075,
            main_pairs=main_pairs,
            sensitivity_df=sensitivity_df,
            type2_groups_df=type2_groups_df,
            type3_clusters=type3_clusters,
            df_lineages=df_lineages,
            stat_results=stat_results,
            case_studies=case_studies,
            threshold=similarity_threshold,
        )
        for fig_p in saved_figs:
            print(f"      Saved: {fig_p}")

        if report_path:
            write_findings_report(
                report_path,
                {
                    "total_occurrences": total_occurrences,
                    "total_repos": counts.get("repos", 0),
                    "unique_hashes": unique_hashes,
                    "type1_lineage": type1_lineage,
                    "prepared_count": len(df_prepared),
                    "type2_groups": type2_groups_df,
                    "type2_pairs": type2_pairs,
                    "type2_variant_shas": type2_variant_shas,
                    "t2_fm_only": t2_fm_only,
                    "threshold": similarity_threshold,
                    "main_pairs": main_pairs,
                    "main_cross_pairs": main_cross_pairs,
                    "type3_clusters": type3_clusters,
                    "largest_cluster_size": largest_cluster_size,
                    "df_lineages": df_lineages,
                    "sensitivity_df": sensitivity_df,
                    "dense_val": dense_val,
                    "stat_results": stat_results,
                    "case_studies": case_studies,
                },
            )
            print(f"      Saved report: {report_path}")

        elapsed = time.time() - start_time
        print(f"\nExperiment 3 completed in {elapsed:.2f} seconds.")

        return {
            "type1_lineage": type1_lineage,
            "type2_groups": type2_groups_df,
            "type3_pairs": main_pairs,
            "type3_clusters": type3_clusters,
            "stat_results": stat_results,
            "dense_val": dense_val,
            "case_studies": case_studies,
        }
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Experiment 3: Clone Detection and Genealogy")
    parser.add_argument("--sample-size", type=int, default=None, help="Optional cap on deduplicated skills (default: all qualifying skills)")
    parser.add_argument("--threshold", type=float, default=0.80, help="Cosine similarity threshold for Type-3 clones (default: 0.80)")
    parser.add_argument("--valid-frontmatter-only", action="store_true", help="Restrict Type-2/Type-3 corpus to rows flagged frontmatter_valid=1")
    parser.add_argument("--skip-dense-val", action="store_true", help="Skip SentenceTransformer neural cross-validation")
    parser.add_argument("--output-dir", type=str, default=os.path.join(PROJECT_ROOT, "experiments", "figures"), help="Directory to save plots")
    parser.add_argument("--no-report", action="store_true", help="Skip writing markdown report file")

    args = parser.parse_args()
    report_file = None if args.no_report else os.path.join(PROJECT_ROOT, "reports", "experiment_3_final_findings.md")

    run_experiment_3(
        sample_size=args.sample_size,
        similarity_threshold=args.threshold,
        only_valid_frontmatter=args.valid_frontmatter_only,
        skip_dense_val=args.skip_dense_val,
        output_dir=args.output_dir,
        report_path=report_file,
    )
