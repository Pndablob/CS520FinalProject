"""
Clone detection module for Agent Skills (SKILL.md).
Identifies Type-1 (exact SHA-1 copies), Type-2 (normalized/frontmatter-parameterized copies),
and Type-3 (near-miss modified copies) using chunked vectorized similarity and graph clustering.
"""

import hashlib
from typing import Any, Dict, Iterable, List, Optional, Tuple
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import extract_normalized_body_and_hash


def _sha1_text(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()


class SkillCloneDetector:
    """
    Detects Type-1 (exact), Type-2 (normalized body / frontmatter-only edits),
    and Type-3 (near-miss modified) clones of agent skills across repositories.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.80,
        use_dense_embeddings: bool = False,
        embedding_model_name: str = "all-MiniLM-L6-v2",
    ):
        self.similarity_threshold = similarity_threshold
        self.use_dense_embeddings = use_dense_embeddings
        self.embedding_model_name = embedding_model_name
        self.vectorizer = None
        self.dense_model = None
        self.embeddings = None
        self.similarity_matrix = None
        self.clone_graph = None

        if self.use_dense_embeddings:
            try:
                from sentence_transformers import SentenceTransformer
                self.dense_model = SentenceTransformer(self.embedding_model_name)
            except ImportError:
                print("sentence-transformers not available, falling back to TF-IDF.")
                self.use_dense_embeddings = False

    def prepare_skill_corpus(
        self,
        df_skills: pd.DataFrame,
        min_cleaned_chars: int = 50,
    ) -> pd.DataFrame:
        """
        Strips YAML frontmatter from raw SKILL.md content before normalizing body text.
        Drops empty/degenerate bodies and returns a clean 0..N-1 indexed DataFrame.
        """
        records = []
        for _, row in df_skills.iterrows():
            content = row.get("content") or ""
            _, raw_body, cleaned_body, body_sha = extract_normalized_body_and_hash(
                content, parse_yaml=False
            )
            if len(cleaned_body) < min_cleaned_chars:
                continue

            item = row.to_dict()
            item["parsed_yaml_valid"] = bool(row.get("frontmatter_valid", 0))
            item["raw_body"] = raw_body
            item["raw_body_sha"] = _sha1_text(raw_body)
            item["cleaned_body"] = cleaned_body
            item["body_sha"] = body_sha
            item["cleaned_body_chars"] = len(cleaned_body)
            records.append(item)

        return pd.DataFrame(records).reset_index(drop=True)

    def detect_type1_clones(self, df_occurrences: pd.DataFrame) -> pd.DataFrame:
        """
        Analyzes Type-1 (exact byte-for-byte SHA-1) clones across repositories.
        Returns a summary DataFrame grouped by file_sha.
        """
        agg_spec: Dict[str, Any] = {
            "copy_count": ("repo_full_name", "count"),
            "repo_count": ("repo_full_name", "nunique"),
            "sample_repo": ("repo_full_name", "first"),
            "sample_path": ("path", "first"),
            "location_classes": ("location_class", lambda x: list(x.dropna().unique())),
        }
        if "repo_owner" in df_occurrences.columns:
            agg_spec["owner_count"] = ("repo_owner", "nunique")
        if "repo_stars" in df_occurrences.columns:
            agg_spec["median_stars"] = ("repo_stars", "median")
        if "first_commit_at" in df_occurrences.columns:
            agg_spec["dated_commit_count"] = ("first_commit_at", lambda x: int(x.notna().sum()))

        exact_clones = (
            df_occurrences.groupby("file_sha")
            .agg(**agg_spec)
            .reset_index()
            .sort_values(by="copy_count", ascending=False)
            .reset_index(drop=True)
        )
        exact_clones["is_cloned"] = exact_clones["copy_count"] > 1
        exact_clones["is_cross_repo"] = exact_clones["repo_count"] > 1
        exact_clones["is_intra_repo_only"] = (
            (exact_clones["copy_count"] > 1) & (exact_clones["repo_count"] == 1)
        )
        return exact_clones

    def detect_type2_clones(
        self,
        df_prepared: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
        """
        Detects Type-2 clones: distinct file_sha variants whose instruction bodies
        are identical after stripping YAML frontmatter and normalizing formatting/URLs.
        Returns (summary_groups_df, pairwise_records).
        """
        if df_prepared.empty or "body_sha" not in df_prepared.columns:
            return pd.DataFrame(), []

        groups = []
        pairs: List[Dict[str, Any]] = []

        for body_sha, grp in df_prepared.groupby("body_sha", sort=False):
            if grp["file_sha"].nunique() < 2:
                continue

            raw_unique = grp["raw_body_sha"].nunique()
            subtype = "frontmatter_only" if raw_unique == 1 else "formatting_or_url_edit"
            repos = grp["repo_full_name"].dropna().unique().tolist()
            owners = (
                grp["repo_owner"].dropna().unique().tolist()
                if "repo_owner" in grp.columns
                else []
            )
            names = grp["name"].dropna().unique().tolist() if "name" in grp.columns else []

            groups.append({
                "body_sha": body_sha,
                "variant_sha_count": int(grp["file_sha"].nunique()),
                "repo_count": len(repos),
                "owner_count": len(owners),
                "subtype": subtype,
                "sample_names": names[:5],
                "sample_repos": repos[:5],
            })

            indices = grp.index.tolist()
            for a_pos in range(len(indices)):
                for b_pos in range(a_pos + 1, len(indices)):
                    i = indices[a_pos]
                    j = indices[b_pos]
                    row_i = df_prepared.iloc[i]
                    row_j = df_prepared.iloc[j]
                    if row_i["file_sha"] == row_j["file_sha"]:
                        continue
                    pairs.append(
                        self._build_pair_record(
                            i,
                            j,
                            row_i,
                            row_j,
                            similarity=1.0,
                            clone_type="Type-2",
                            subtype=subtype,
                        )
                    )

        groups_df = pd.DataFrame(groups)
        if not groups_df.empty:
            groups_df = groups_df.sort_values(
                by="variant_sha_count", ascending=False
            ).reset_index(drop=True)
        return groups_df, pairs

    def fit_transform_embeddings(
        self,
        texts: List[str],
        already_cleaned: bool = False,
        batch_size: int = 128,
        show_progress_bar: bool = False,
    ) -> Any:
        """
        Encodes skill instruction bodies into L2-normalized vector space.
        Always strips YAML frontmatter unless already_cleaned=True.
        """
        if already_cleaned:
            cleaned_texts = list(texts)
        else:
            cleaned_texts = [extract_normalized_body_and_hash(t)[2] for t in texts]

        if self.use_dense_embeddings and self.dense_model is not None:
            # Truncate ultra-long markdown specs reasonably? MiniLM handles up to 256 wordpieces internally.
            self.embeddings = self.dense_model.encode(
                cleaned_texts,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                normalize_embeddings=True,
            )
        else:
            self.vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.85,
                max_features=100000,
                sublinear_tf=True,
                norm="l2",
                dtype=np.float32,
            )
            self.embeddings = self.vectorizer.fit_transform(cleaned_texts)

        return self.embeddings

    def compute_similarity_matrix(self) -> np.ndarray:
        """
        Computes full dense similarity matrix (intended for small validation subsets).
        For large corpora, use find_near_miss_clones() which operates in memory-bounded chunks.
        """
        if self.embeddings is None:
            raise ValueError("Embeddings have not been generated. Call fit_transform_embeddings first.")
        sim = self.embeddings @ self.embeddings.T
        if sparse.issparse(sim):
            sim = sim.toarray()
        self.similarity_matrix = np.asarray(sim)
        return self.similarity_matrix

    @staticmethod
    def _build_pair_record(
        i: int,
        j: int,
        row_i: pd.Series,
        row_j: pd.Series,
        similarity: float,
        clone_type: str = "Type-3",
        subtype: Optional[str] = None,
    ) -> Dict[str, Any]:
        repo_1 = row_i.get("repo_full_name", "")
        repo_2 = row_j.get("repo_full_name", "")
        return {
            "skill_1_idx": int(i),
            "skill_2_idx": int(j),
            "skill_1_name": row_i.get("name", ""),
            "skill_2_name": row_j.get("name", ""),
            "repo_1": repo_1,
            "repo_2": repo_2,
            "path_1": row_i.get("path", ""),
            "path_2": row_j.get("path", ""),
            "sha_1": row_i.get("file_sha", ""),
            "sha_2": row_j.get("file_sha", ""),
            "body_sha_1": row_i.get("body_sha", ""),
            "body_sha_2": row_j.get("body_sha", ""),
            "similarity": round(float(similarity), 4),
            "clone_type": clone_type,
            "subtype": subtype or clone_type,
            "is_cross_repo": repo_1 != repo_2,
        }

    def iter_chunked_pairs(
        self,
        min_threshold: float = 0.75,
        chunk_size: int = 512,
    ) -> Iterable[Tuple[int, int, float]]:
        """
        Memory-bounded upper-triangle cosine similarity search over L2-normalized embeddings.
        Works identically for sparse TF-IDF CSR matrices and dense NumPy arrays.
        """
        if self.embeddings is None:
            raise ValueError("Embeddings have not been generated. Call fit_transform_embeddings first.")

        emb = self.embeddings
        n = emb.shape[0]
        is_sp = sparse.issparse(emb)

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            block = emb[start:end] @ emb[start:].T
            if is_sp:
                coo = block.tocoo()
                mask = (coo.data >= min_threshold) & (coo.row < coo.col)
                for r, c, val in zip(coo.row[mask], coo.col[mask], coo.data[mask]):
                    yield start + int(r), start + int(c), float(val)
            else:
                local_rows, local_cols = np.where(block >= min_threshold)
                mask = local_rows < local_cols
                for r, c in zip(local_rows[mask], local_cols[mask]):
                    yield start + int(r), start + int(c), float(block[r, c])

    def build_clone_graph(
        self,
        df_skills: pd.DataFrame,
        pairs: List[Dict[str, Any]],
    ) -> nx.Graph:
        """Constructs an undirected clone graph from prepared skills and filtered clone pairs."""
        G = nx.Graph()
        records = df_skills.reset_index(drop=True).to_dict("records")
        for idx, row in enumerate(records):
            G.add_node(
                idx,
                file_sha=row.get("file_sha", ""),
                body_sha=row.get("body_sha", ""),
                name=row.get("name") or "unnamed",
                repo=row.get("repo_full_name", ""),
                owner=row.get("repo_owner", ""),
                path=row.get("path", ""),
                stars=row.get("repo_stars", 0),
                first_commit_at=row.get("first_commit_at"),
                repo_created_at=row.get("repo_created_at"),
            )

        for p in pairs:
            G.add_edge(
                p["skill_1_idx"],
                p["skill_2_idx"],
                weight=p["similarity"],
                clone_type=p.get("clone_type", "Type-3"),
            )
        return G

    def find_near_miss_clones(
        self,
        df_skills: pd.DataFrame,
        similarity_threshold: Optional[float] = None,
        exclude_same_body_sha: bool = True,
        chunk_size: int = 512,
    ) -> Tuple[List[Dict[str, Any]], nx.Graph]:
        """
        Finds Type-3 near-miss modified skill pairs (similarity >= threshold).
        Excludes exact SHA-1 matches (Type-1) and identical cleaned bodies (Type-2) when enabled.
        """
        threshold = similarity_threshold if similarity_threshold is not None else self.similarity_threshold
        df_idx = df_skills.reset_index(drop=True)
        records = df_idx.to_dict("records")

        pairs: List[Dict[str, Any]] = []
        for i, j, score in self.iter_chunked_pairs(min_threshold=threshold, chunk_size=chunk_size):
            row_i = records[i]
            row_j = records[j]

            if row_i.get("file_sha") == row_j.get("file_sha"):
                continue
            if exclude_same_body_sha and row_i.get("body_sha") and row_i.get("body_sha") == row_j.get("body_sha"):
                continue

            pairs.append(
                self._build_pair_record(
                    i,
                    j,
                    row_i,
                    row_j,
                    similarity=score,
                    clone_type="Type-3",
                )
            )

        G = self.build_clone_graph(df_idx, pairs)
        self.clone_graph = G
        return pairs, G

    def extract_clone_clusters(
        self,
        G: nx.Graph,
        min_cluster_size: int = 2,
    ) -> List[Dict[str, Any]]:
        """
        Extracts connected components from the clone graph as distinct 'Skill Clone Families'.
        """
        clusters = []
        for cluster_id, component in enumerate(nx.connected_components(G), start=1):
            if len(component) < min_cluster_size:
                continue

            subgraph = G.subgraph(component)
            nodes = sorted(list(component))
            names = [G.nodes[node].get("name") for node in nodes]
            repos = list(dict.fromkeys(G.nodes[node].get("repo") for node in nodes if G.nodes[node].get("repo")))
            owners = list(dict.fromkeys(G.nodes[node].get("owner") for node in nodes if G.nodes[node].get("owner")))
            shas = [G.nodes[node].get("file_sha") for node in nodes]

            weights = [d["weight"] for _, _, d in subgraph.edges(data=True)]
            avg_sim = float(np.mean(weights)) if weights else 1.0

            clusters.append({
                "cluster_id": cluster_id,
                "cluster_size": len(nodes),
                "edge_count": subgraph.number_of_edges(),
                "repo_count": len(repos),
                "owner_count": len(owners),
                "nodes": nodes,
                "shas": shas,
                "names": list(dict.fromkeys(filter(None, names)))[:8],
                "repos": repos[:8],
                "mean_similarity": round(avg_sim, 4),
            })

        clusters.sort(key=lambda x: (x["cluster_size"], x["repo_count"]), reverse=True)
        for idx, c in enumerate(clusters, start=1):
            c["cluster_id"] = idx
        return clusters
