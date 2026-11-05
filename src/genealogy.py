"""
Clone genealogy and diffusion analysis for agent skills.
Models how skills spread across repositories, identifies original source repos,
and characterizes clone evolution patterns (divergence, intra vs inter-author).
"""

from typing import List, Dict, Any, Optional
import pandas as pd
import networkx as nx

class CloneGenealogyTracker:
    """
    Analyzes the genealogy and diffusion path of cloned agent skills.
    """
    def __init__(self):
        pass

    def trace_lineage(self, clone_pairs: List[Dict[str, Any]], df_skills: pd.DataFrame) -> pd.DataFrame:
        """
        Assigns directional lineage (parent -> child) to clone pairs based on first_commit_at.
        """
        lineages = []
        for pair in clone_pairs:
            idx1 = pair["skill_1_idx"]
            idx2 = pair["skill_2_idx"]
            row1 = df_skills.iloc[idx1]
            row2 = df_skills.iloc[idx2]

            t1 = row1.get("first_commit_at")
            t2 = row2.get("first_commit_at")

            author1 = row1.get("first_commit_author")
            author2 = row2.get("first_commit_author")
            same_author = (author1 == author2 and bool(author1))

            # Determine direction if commit timestamps exist
            if pd.notnull(t1) and pd.notnull(t2):
                if t1 <= t2:
                    source_idx, target_idx = idx1, idx2
                    source_repo, target_repo = row1["repo_full_name"], row2["repo_full_name"]
                    time_lag = (pd.to_datetime(t2) - pd.to_datetime(t1)).total_seconds() / 86400.0  # days
                else:
                    source_idx, target_idx = idx2, idx1
                    source_repo, target_repo = row2["repo_full_name"], row1["repo_full_name"]
                    time_lag = (pd.to_datetime(t1) - pd.to_datetime(t2)).total_seconds() / 86400.0
            else:
                source_idx, target_idx = idx1, idx2
                source_repo, target_repo = row1["repo_full_name"], row2["repo_full_name"]
                time_lag = None

            lineages.append({
                "source_idx": source_idx,
                "target_idx": target_idx,
                "source_repo": source_repo,
                "target_repo": target_repo,
                "similarity": pair["similarity"],
                "time_lag_days": round(time_lag, 2) if time_lag is not None else None,
                "same_author": same_author,
                "is_cross_repo": pair["is_cross_repo"],
                "pattern": "intra_author_reuse" if same_author else "inter_author_adoption"
            })

        return pd.DataFrame(lineages)

    def build_diffusion_network(self, df_lineages: pd.DataFrame) -> nx.DiGraph:
        """
        Constructs a directed diffusion network showing skill movement from repository to repository.
        """
        DG = nx.DiGraph()
        for _, row in df_lineages.iterrows():
            if row["is_cross_repo"]:
                u = row["source_repo"]
                v = row["target_repo"]
                weight = row["similarity"]
                if DG.has_edge(u, v):
                    DG[u][v]["weight"] += 1
                else:
                    DG.add_edge(u, v, weight=1, similarity=weight)
        return DG

