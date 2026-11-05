"""
Clone detection module for Agent Skills (SKILL.md).
Identifies Type-1 (exact SHA-1 copies) and Type-3 (near-miss modified copies)
using pairwise vector similarity and graph clustering.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import clean_instruction_text

class SkillCloneDetector:
    """
    Detects exact and near-miss clones of agent skills across repositories.
    """
    def __init__(
        self,
        similarity_threshold: float = 0.80,
        use_dense_embeddings: bool = False,
        embedding_model_name: str = "all-MiniLM-L6-v2"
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

    def detect_type1_clones(self, df_occurrences: pd.DataFrame) -> pd.DataFrame:
        """
        Analyzes Type-1 (exact byte-for-byte SHA-1) clones across repositories.
        Returns a summary DataFrame grouped by file_sha.
        """
        exact_clones = (
            df_occurrences.groupby("file_sha")
            .agg(
                copy_count=("repo_full_name", "count"),
                repo_count=("repo_full_name", lambda x: x.nunique()),
                sample_repo=("repo_full_name", "first"),
                sample_path=("path", "first"),
                location_classes=("location_class", lambda x: list(x.unique()))
            )
            .reset_index()
            .sort_values(by="copy_count", ascending=False)
        )
        return exact_clones

    def fit_transform_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Encodes cleaned instruction texts into vector space.
        """
        cleaned_texts = [clean_instruction_text(t) for t in texts]
        
        if self.use_dense_embeddings and self.dense_model is not None:
            self.embeddings = self.dense_model.encode(
                cleaned_texts,
                batch_size=64,
                show_progress_bar=True,
                normalize_embeddings=True
            )
        else:
            self.vectorizer = TfidfVectorizer(
                ngram_range=(1, 3),
                min_df=2,
                max_df=0.85,
                sublinear_tf=True
            )
            self.embeddings = self.vectorizer.fit_transform(cleaned_texts)
            
        return self.embeddings

    def compute_similarity_matrix(self) -> np.ndarray:
        """
        Computes pairwise cosine similarity matrix between all encoded skills.
        """
        if self.embeddings is None:
            raise ValueError("Embeddings have not been generated. Call fit_transform_embeddings first.")
            
        self.similarity_matrix = cosine_similarity(self.embeddings)
        return self.similarity_matrix

    def find_near_miss_clones(
        self,
        df_skills: pd.DataFrame,
        similarity_threshold: Optional[float] = None
    ) -> Tuple[List[Dict[str, Any]], nx.Graph]:
        """
        Finds pairs of skills with similarity >= threshold (and < 1.0 if distinct hashes).
        Constructs a clone graph where edges represent near-miss reuse.
        """
        threshold = similarity_threshold or self.similarity_threshold
        if self.similarity_matrix is None:
            self.compute_similarity_matrix()

        n = len(df_skills)
        pairs = []
        G = nx.Graph()

        # Add all skills as graph nodes
        for idx, row in df_skills.iterrows():
            G.add_node(
                idx,
                file_sha=row.get("file_sha", ""),
                name=row.get("name", "unnamed"),
                repo=row.get("repo_full_name", ""),
                path=row.get("path", "")
            )

        sim_mat = self.similarity_matrix
        for i in range(n):
            for j in range(i + 1, n):
                score = float(sim_mat[i, j])
                if score >= threshold:
                    row_i = df_skills.iloc[i]
                    row_j = df_skills.iloc[j]
                    
                    pair_record = {
                        "skill_1_idx": i,
                        "skill_2_idx": j,
                        "skill_1_name": row_i.get("name", ""),
                        "skill_2_name": row_j.get("name", ""),
                        "repo_1": row_i.get("repo_full_name", ""),
                        "repo_2": row_j.get("repo_full_name", ""),
                        "sha_1": row_i.get("file_sha", ""),
                        "sha_2": row_j.get("file_sha", ""),
                        "similarity": round(score, 4),
                        "is_cross_repo": (row_i.get("repo_full_name") != row_j.get("repo_full_name"))
                    }
                    pairs.append(pair_record)
                    G.add_edge(i, j, weight=score)

        self.clone_graph = G
        return pairs, G

    def extract_clone_clusters(self, G: nx.Graph, min_cluster_size: int = 2) -> List[Dict[str, Any]]:
        """
        Extracts connected components from the clone graph as distinct 'Skill Clone Families'.
        """
        clusters = []
        for component in nx.connected_components(G):
            if len(component) >= min_cluster_size:
                subgraph = G.subgraph(component)
                nodes = list(component)
                names = [G.nodes[node].get("name") for node in nodes]
                repos = list(set([G.nodes[node].get("repo") for node in nodes]))
                
                weights = [d["weight"] for _, _, d in subgraph.edges(data=True)]
                avg_sim = float(np.mean(weights)) if weights else 1.0
                
                clusters.append({
                    "cluster_size": len(nodes),
                    "repo_count": len(repos),
                    "nodes": nodes,
                    "names": list(filter(None, names))[:5],
                    "repos": repos[:5],
                    "mean_similarity": round(avg_sim, 4)
                })

        clusters.sort(key=lambda x: x["cluster_size"], reverse=True)
        return clusters

