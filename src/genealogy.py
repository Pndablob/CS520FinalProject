"""
Clone genealogy and diffusion analysis for agent skills.
Models how Type-1, Type-2, and Type-3 clones spread across repositories, separates verified
file-commit ordering from repository-age precedence, and verifies intra/inter-owner patterns.
"""

from typing import Any, Dict, List, Optional, Tuple
import networkx as nx
import numpy as np
import pandas as pd


def _parse_utc(ts: Any) -> Optional[pd.Timestamp]:
    if ts is None or pd.isna(ts) or str(ts).strip() == "":
        return None
    parsed = pd.to_datetime(ts, utc=True, errors="coerce")
    return None if pd.isna(parsed) else parsed


def _clean_str(val: Any) -> str:
    if val is None or pd.isna(val):
        return ""
    return str(val).strip()


def _classify_ownership(
    repo1: str,
    repo2: str,
    owner1: Optional[str],
    owner2: Optional[str],
) -> str:
    if repo1 and repo2 and repo1 == repo2:
        return "same_repo"
    o1 = _clean_str(owner1)
    o2 = _clean_str(owner2)
    if not o1 or not o2:
        return "unknown_owner"
    return "intra_owner" if o1 == o2 else "inter_owner"


def _classify_author(author1: Optional[str], author2: Optional[str]) -> str:
    a1 = _clean_str(author1)
    a2 = _clean_str(author2)
    if not a1 or not a2:
        return "unknown_author"
    return "intra_author" if a1 == a2 else "inter_author"


def _resolve_direction(
    idx1: int,
    idx2: int,
    row1: pd.Series,
    row2: pd.Series,
) -> Tuple[int, int, str, Optional[float], Optional[float], bool]:
    """
    Determines chronological source -> target direction without fabricating order when dates tie/miss.
    Tier 1: Uses first_commit_at on both files (exact commit lag).
    Tier 2: Falls back to repo_created_at across distinct repositories (repository age precedence).
    """
    c1 = _parse_utc(row1.get("first_commit_at"))
    c2 = _parse_utc(row2.get("first_commit_at"))
    r1 = _parse_utc(row1.get("repo_created_at"))
    r2 = _parse_utc(row2.get("repo_created_at"))

    commit_lag = None
    if c1 is not None and c2 is not None:
        commit_lag = abs((c2 - c1).total_seconds()) / 86400.0
        if c1 < c2:
            repo_lag = abs((r2 - r1).total_seconds()) / 86400.0 if (r1 is not None and r2 is not None) else None
            return idx1, idx2, "commit_history", commit_lag, repo_lag, True
        if c2 < c1:
            repo_lag = abs((r2 - r1).total_seconds()) / 86400.0 if (r1 is not None and r2 is not None) else None
            return idx2, idx1, "commit_history", commit_lag, repo_lag, True

    if row1.get("repo_full_name") != row2.get("repo_full_name") and r1 is not None and r2 is not None:
        repo_lag = abs((r2 - r1).total_seconds()) / 86400.0
        if r1 < r2:
            return idx1, idx2, "repo_created_at", commit_lag, repo_lag, True
        if r2 < r1:
            return idx2, idx1, "repo_created_at", commit_lag, repo_lag, True

    return idx1, idx2, "unresolved", commit_lag, None, False


class CloneGenealogyTracker:
    """
    Analyzes the genealogy and diffusion path of exact (Type-1) and modified (Type-2/Type-3)
    agent skills without conflating missing author metadata with inter-author adoption.
    """

    def trace_lineage(
        self,
        clone_pairs: List[Dict[str, Any]],
        df_skills: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Enriches Type-2/Type-3 clone pairs with verified ownership/author classification,
        chronological directionality, temporal lag, and repository popularity asymmetry.
        """
        if not clone_pairs:
            return pd.DataFrame()

        records = df_skills.reset_index(drop=True).to_dict("records")
        lineages = []

        for pair in clone_pairs:
            idx1 = pair["skill_1_idx"]
            idx2 = pair["skill_2_idx"]
            row1 = records[idx1]
            row2 = records[idx2]

            src_idx, tgt_idx, ts_source, commit_lag, repo_lag, resolved = _resolve_direction(
                idx1, idx2, row1, row2
            )
            src_row = row1 if src_idx == idx1 else row2
            tgt_row = row2 if tgt_idx == idx2 else row1

            ownership = _classify_ownership(
                src_row.get("repo_full_name", ""),
                tgt_row.get("repo_full_name", ""),
                src_row.get("repo_owner"),
                tgt_row.get("repo_owner"),
            )
            author_pat = _classify_author(
                src_row.get("first_commit_author"),
                tgt_row.get("first_commit_author"),
            )

            src_stars = src_row.get("repo_stars")
            tgt_stars = tgt_row.get("repo_stars")
            src_stars_val = float(src_stars) if pd.notnull(src_stars) else None
            tgt_stars_val = float(tgt_stars) if pd.notnull(tgt_stars) else None

            # Check agreement between commit_history order and repo_created_at order when both exist
            c1 = _parse_utc(row1.get("first_commit_at"))
            c2 = _parse_utc(row2.get("first_commit_at"))
            r1 = _parse_utc(row1.get("repo_created_at"))
            r2 = _parse_utc(row2.get("repo_created_at"))
            tier_agree = None
            if c1 is not None and c2 is not None and c1 != c2 and r1 is not None and r2 is not None and r1 != r2:
                tier_agree = (c1 < c2) == (r1 < r2)

            lineages.append({
                "clone_type": pair.get("clone_type", "Type-3"),
                "subtype": pair.get("subtype", pair.get("clone_type", "Type-3")),
                "source_idx": src_idx,
                "target_idx": tgt_idx,
                "source_repo": src_row.get("repo_full_name", ""),
                "target_repo": tgt_row.get("repo_full_name", ""),
                "source_name": src_row.get("name", ""),
                "target_name": tgt_row.get("name", ""),
                "source_sha": src_row.get("file_sha", ""),
                "target_sha": tgt_row.get("file_sha", ""),
                "source_owner": src_row.get("repo_owner", ""),
                "target_owner": tgt_row.get("repo_owner", ""),
                "source_stars": src_stars_val,
                "target_stars": tgt_stars_val,
                "source_location": src_row.get("location_class", ""),
                "target_location": tgt_row.get("location_class", ""),
                "similarity": pair["similarity"],
                "direction_resolved": resolved,
                "timestamp_source": ts_source,
                "tier1_tier2_agree": tier_agree,
                "commit_lag_days": round(commit_lag, 2) if commit_lag is not None else None,
                "repo_age_lag_days": round(repo_lag, 2) if repo_lag is not None else None,
                "is_cross_repo": pair["is_cross_repo"],
                "ownership_pattern": ownership,
                "author_pattern": author_pat,
            })

        return pd.DataFrame(lineages)

    def trace_type1_lineages(self, df_occurrences: pd.DataFrame) -> Dict[str, Any]:
        """
        Traces propagation genealogies across all Type-1 exact SHA-1 clone families:
        - Distinguishes intra-repo multi-harness duplication from cross-repo spreading.
        - Separates intra-owner vs inter-owner diffusion across cross-repo copies.
        - Computes commit-level lag and ancestor-vs-adopter repository popularity asymmetry.
        """
        df = df_occurrences.copy()
        df["commit_dt"] = pd.to_datetime(df.get("first_commit_at"), utc=True, errors="coerce")
        df["repo_dt"] = pd.to_datetime(df.get("repo_created_at"), utc=True, errors="coerce")

        sha_counts = df.groupby("file_sha")["repo_full_name"].agg(
            copy_count="count",
            repo_count="nunique",
        )
        cross_repo_shas = sha_counts[sha_counts["repo_count"] >= 2].index
        intra_repo_shas = sha_counts[(sha_counts["copy_count"] >= 2) & (sha_counts["repo_count"] == 1)].index

        df_cross = df[df["file_sha"].isin(cross_repo_shas)].copy()
        df_intra = df[df["file_sha"].isin(intra_repo_shas)].copy()

        owner_counts = df_cross.groupby("file_sha")["repo_owner"].nunique()
        intra_owner_shas = int((owner_counts == 1).sum())
        inter_owner_shas = int((owner_counts >= 2).sum())

        # Trace ancestor -> adopter pairs for cross-repo exact clones
        commit_lags = []
        repo_age_lags = []
        commit_origin_stars = []
        commit_adopter_stars = []
        origin_stars_list = []
        adopter_stars_list = []
        tier_agreement = {"agree": 0, "disagree": 0}
        cross_author_counts = {"intra_author": 0, "inter_author": 0, "unknown_author": 0}
        group_summaries = []

        for sha, grp in df_cross.groupby("file_sha", sort=False):
            unique_repos = (
                grp.sort_values(by=["commit_dt", "repo_dt"], na_position="last")
                .drop_duplicates(subset=["repo_full_name"])
            )

            # Tier 1: Commit-history origin within this exact clone group
            dated = unique_repos[unique_repos["commit_dt"].notna()].sort_values("commit_dt")
            if len(dated) >= 2:
                orig = dated.iloc[0]
                orig_author = _clean_str(orig.get("first_commit_author"))
                later_dated = dated.iloc[1:]
                for _, adopter in later_dated.iterrows():
                    lag = (adopter["commit_dt"] - orig["commit_dt"]).total_seconds() / 86400.0
                    commit_lags.append(lag)
                    ad_author = _clean_str(adopter.get("first_commit_author"))
                    pat = _classify_author(orig_author, ad_author)
                    cross_author_counts[pat] += 1
                    if pd.notna(orig["repo_dt"]) and pd.notna(adopter["repo_dt"]) and orig["commit_dt"] < adopter["commit_dt"]:
                        if orig["repo_dt"] < adopter["repo_dt"]:
                            tier_agreement["agree"] += 1
                        elif orig["repo_dt"] > adopter["repo_dt"]:
                            tier_agreement["disagree"] += 1
                if pd.notnull(orig.get("repo_stars")) and later_dated["repo_stars"].notna().any():
                    commit_origin_stars.append(float(orig["repo_stars"]))
                    commit_adopter_stars.append(float(later_dated["repo_stars"].dropna().median()))

            # Tier 2: Repository creation timeline (99.7% coverage)
            repo_dated = unique_repos[unique_repos["repo_dt"].notna()].sort_values("repo_dt")
            if len(repo_dated) >= 2:
                oldest = repo_dated.iloc[0]
                later = repo_dated.iloc[1:]
                for _, adopter in later.iterrows():
                    age_lag = (adopter["repo_dt"] - oldest["repo_dt"]).total_seconds() / 86400.0
                    repo_age_lags.append(age_lag)
                if pd.notnull(oldest.get("repo_stars")):
                    later_stars = later["repo_stars"].dropna().astype(float).tolist()
                    if later_stars:
                        origin_stars_list.append(float(oldest["repo_stars"]))
                        adopter_stars_list.append(float(np.median(later_stars)))

                group_summaries.append({
                    "file_sha": sha,
                    "skill_name": oldest.get("name") or oldest.get("path"),
                    "repo_count": len(unique_repos),
                    "owner_count": int(unique_repos["repo_owner"].nunique()),
                    "oldest_repo": oldest["repo_full_name"],
                    "oldest_repo_stars": oldest.get("repo_stars"),
                    "median_adopter_stars": float(later["repo_stars"].median()) if later["repo_stars"].notna().any() else None,
                    "median_repo_lag_days": float(((later["repo_dt"] - oldest["repo_dt"]).dt.total_seconds() / 86400.0).median()),
                })

        return {
            "total_occurrences": int(len(df)),
            "unique_sha_count": int(len(sha_counts)),
            "singleton_shas": int((sha_counts["copy_count"] == 1).sum()),
            "intra_repo_only_shas": int(len(intra_repo_shas)),
            "intra_repo_only_occurrences": int(len(df_intra)),
            "cross_repo_shas": int(len(cross_repo_shas)),
            "cross_repo_occurrences": int(len(df_cross)),
            "cross_repo_intra_owner_shas": intra_owner_shas,
            "cross_repo_inter_owner_shas": inter_owner_shas,
            "commit_lags_days": commit_lags,
            "repo_age_lags_days": repo_age_lags,
            "commit_origin_stars": commit_origin_stars,
            "commit_adopter_median_stars": commit_adopter_stars,
            "origin_stars": origin_stars_list,
            "adopter_median_stars": adopter_stars_list,
            "tier_agreement": tier_agreement,
            "verified_commit_author_breakdown": cross_author_counts,
            "group_summaries": pd.DataFrame(group_summaries),
        }

    def build_diffusion_network(
        self,
        df_lineages: pd.DataFrame,
        require_commit_timestamps: bool = False,
    ) -> nx.DiGraph:
        """
        Constructs a directed diffusion network from verified chronological cross-repo edges.
        Never includes unresolved/arbitrary edges.
        """
        DG = nx.DiGraph()
        if df_lineages.empty:
            return DG

        for _, row in df_lineages.iterrows():
            if not row["is_cross_repo"] or not row["direction_resolved"]:
                continue
            if require_commit_timestamps and row["timestamp_source"] != "commit_history":
                continue

            u = row["source_repo"]
            v = row["target_repo"]
            if DG.has_edge(u, v):
                DG[u][v]["weight"] += 1
            else:
                DG.add_edge(
                    u,
                    v,
                    weight=1,
                    similarity=row["similarity"],
                    timestamp_source=row["timestamp_source"],
                    clone_type=row.get("clone_type", "Type-3"),
                )
        return DG
