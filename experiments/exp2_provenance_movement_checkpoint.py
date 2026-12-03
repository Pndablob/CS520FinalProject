import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import requests

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

GITHUB_API = "https://api.github.com"
AI_DETECT_MODEL = "desklib"
AI_DETECT_CHECKPOINT = "desklib/ai-text-detector-v1.01"

USER_AGENT = "CS520-GitSkills-Experiment2"

# Very short skill bodies are not useful detector inputs.
MIN_AI_DETECT_CHARS = 200

# Similarity threshold. 0.80 means cosine similarity >= 0.80.
DEFAULT_SIMILARITY_THRESHOLD = 0.80

# Limit unique skill bodies analyzed by default. Set to 0 for unlimited.
DEFAULT_AI_DETECT_LIMIT = 100
DEFAULT_HISTORY_LIMIT = 100

# ------------------------------------------------------------
# Database helpers
# ------------------------------------------------------------

def get_columns(conn, table):
    return {
        row[1]
        for row in conn.execute(f'PRAGMA table_info("{table}")')
    }


def choose_column(columns, candidates, required=True):
    for candidate in candidates:
        if candidate in columns:
            return candidate

    if required:
        raise RuntimeError(
            f"Could not find any of these columns: {candidates}\n"
            f"Available columns: {sorted(columns)}"
        )

    return None


def load_artifacts(conn):
    """
    Read the artifact table while adapting to common column names.

    Expected information:
      - repository name
      - skill file path
      - file hash
      - skill contents
      - skill name
    """

    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }

    if "artifacts" not in tables:
        raise RuntimeError(
            "The database does not contain an 'artifacts' table."
        )

    columns = get_columns(conn, "artifacts")

    repo_col = choose_column(
        columns,
        ["repo_full_name", "full_name", "repository", "repo"]
    )

    path_col = choose_column(
        columns,
        ["path", "file_path", "artifact_path", "filename"]
    )

    sha_col = choose_column(
        columns,
        ["file_sha", "sha1", "sha", "content_sha"],
        required=False
    )

    content_col = choose_column(
        columns,
        ["content", "file_content", "text", "body", "raw_content"]
    )

    name_col = choose_column(
        columns,
        ["name", "skill_name"],
        required=False
    )

    description_col = choose_column(
        columns,
        ["description"],
        required=False
    )

    rows = []

    for raw in conn.execute('SELECT * FROM artifacts'):
        record = dict(raw)

        content = record.get(content_col) or ""

        sha = (
            record.get(sha_col)
            if sha_col
            else None
        )

        if not sha:
            sha = hashlib.sha1(
                content.encode("utf-8")
            ).hexdigest()

        name = (
            record.get(name_col)
            if name_col
            else None
        )

        if not name:
            name = Path(record[path_col]).parent.name

        rows.append({
            "repo": record[repo_col],
            "path": record[path_col],
            "sha": sha,
            "content": content,
            "name": name,
            "description": (
                record.get(description_col)
                if description_col
                else ""
            ),
        })

    return rows


def save_csv(filename, headers, rows):
    filename = Path(filename)

    with filename.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=headers,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {filename}")


# ------------------------------------------------------------
# Text preparation
# ------------------------------------------------------------

def remove_frontmatter(text):
    """
    Remove YAML frontmatter from SKILL.md files.

    This prevents metadata such as name and description
    from artificially increasing similarity.
    """

    if not text:
        return ""

    text = text.lstrip("\ufeff")

    pattern = r"\A---\s*\r?\n.*?\r?\n---\s*(?:\r?\n)?"

    return re.sub(
        pattern,
        "",
        text,
        count=1,
        flags=re.DOTALL
    )


def normalize_name(name):
    name = (name or "").lower()

    name = re.sub(
        r"[^a-z0-9]+",
        " ",
        name
    )

    return " ".join(name.split())


def content_hash(text):
    return hashlib.sha1(
        (text or "").encode("utf-8")
    ).hexdigest()


# ------------------------------------------------------------
# GitHub API
# ------------------------------------------------------------

def github_headers():
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": USER_AGENT,
        "X-GitHub-Api-Version": "2022-11-28",
    }

    token = (
        os.getenv("GITHUB_TOKEN")
        or os.getenv("GH_TOKEN")
    )

    if token:
        headers["Authorization"] = f"Bearer {token}"

    return headers


def github_get(session, url, params=None):
    """
    Make a GitHub request with basic retry and rate-limit handling.
    """

    for attempt in range(5):

        response = session.get(
            url,
            headers=github_headers(),
            params=params,
            timeout=45
        )

        if response.status_code == 403:
            remaining = response.headers.get(
                "X-RateLimit-Remaining"
            )

            reset = response.headers.get(
                "X-RateLimit-Reset"
            )

            if remaining == "0" and reset:
                wait = max(
                    int(reset) - int(time.time()) + 2,
                    1
                )

                print(
                    f"GitHub rate limit reached. "
                    f"Waiting {wait} seconds."
                )

                time.sleep(wait)
                continue

        if response.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt)
            continue

        if response.status_code == 404:
            return None

        response.raise_for_status()

        return response.json()

    raise RuntimeError(
        f"GitHub request failed after retries: {url}"
    )


def get_repository_metadata(session, repo):
    """
    Retrieve repository information, including:
      - fork status
      - parent repository
      - source repository
      - creation date
      - last push date
    """

    url = f"{GITHUB_API}/repos/{repo}"

    try:
        data = github_get(session, url)

        if not data:
            return {
                "repo": repo,
                "is_fork": None,
                "parent_repo": None,
                "source_repo": None,
                "created_at": None,
                "pushed_at": None,
                "metadata_status": "not_found",
            }

        parent = data.get("parent") or {}
        source = data.get("source") or {}

        return {
            "repo": repo,
            "is_fork": data.get("fork"),
            "parent_repo": parent.get("full_name"),
            "source_repo": source.get("full_name"),
            "created_at": data.get("created_at"),
            "pushed_at": data.get("pushed_at"),
            "metadata_status": "success",
        }

    except Exception as exc:
        print(f"Repository metadata error for {repo}: {exc}")

        return {
            "repo": repo,
            "is_fork": None,
            "parent_repo": None,
            "source_repo": None,
            "created_at": None,
            "pushed_at": None,
            "metadata_status": "error",
        }


def get_file_commits(session, repo, path, max_pages=5):
    """
    Retrieve commits affecting one specific file.

    GitHub endpoint:
    GET /repos/{owner}/{repo}/commits?path=...
    """

    url = f"{GITHUB_API}/repos/{repo}/commits"

    commits = []

    for page in range(1, max_pages + 1):

        try:
            data = github_get(
                session,
                url,
                params={
                    "path": path,
                    "per_page": 100,
                    "page": page,
                }
            )

        except Exception as exc:
            print(
                f"Commit history error for {repo}:{path}: {exc}"
            )
            break

        if not data:
            break

        commits.extend(data)

        if len(data) < 100:
            break

        time.sleep(0.2)

    return commits


# ------------------------------------------------------------
# RQ2 Part 1: Fork detection and provenance
# ------------------------------------------------------------

def analyze_forks_and_history(
    rows,
    output_dir,
    history_limit,
    history_pages,
    pause
):

    print("\nStarting GitHub provenance analysis...")

    session = requests.Session()

    repositories = sorted({
        row["repo"]
        for row in rows
        if row["repo"]
    })

    metadata = {}

    # Retrieve repository-level fork information.
    for index, repo in enumerate(repositories, start=1):

        metadata[repo] = get_repository_metadata(
            session,
            repo
        )

        if index % 25 == 0:
            print(
                f"Repository metadata: "
                f"{index}/{len(repositories)}"
            )

        time.sleep(pause)

    metadata_rows = list(metadata.values())

    save_csv(
        Path(output_dir) / "exp2_repository_metadata.csv",
        [
            "repo",
            "is_fork",
            "parent_repo",
            "source_repo",
            "created_at",
            "pushed_at",
            "metadata_status",
        ],
        metadata_rows
    )

    # Group exact file hashes by repository.
    hash_groups = defaultdict(list)

    for row in rows:
        if row["sha"]:
            hash_groups[row["sha"]].append(row)

    exact_reuse_rows = []

    for sha, group in hash_groups.items():

        repos_with_skill = {
            item["repo"]
            for item in group
        }

        if len(repos_with_skill) < 2:
            continue

        for item in group:

            repo = item["repo"]
            repo_data = metadata.get(repo, {})

            parent = repo_data.get("parent_repo")

            parent_observed = (
                parent in repos_with_skill
                if parent
                else False
            )

            exact_reuse_rows.append({
                "file_sha": sha,
                "repo": repo,
                "path": item["path"],
                "is_fork": repo_data.get("is_fork"),
                "parent_repo": parent,
                "source_repo": repo_data.get("source_repo"),
                "parent_observed_with_same_skill": parent_observed,
                "repositories_with_same_skill": len(
                    repos_with_skill
                ),
            })

    save_csv(
        Path(output_dir) / "exp2_exact_reuse_and_forks.csv",
        [
            "file_sha",
            "repo",
            "path",
            "is_fork",
            "parent_repo",
            "source_repo",
            "parent_observed_with_same_skill",
            "repositories_with_same_skill",
        ],
        exact_reuse_rows
    )

    # Commit-history tracing is focused on files whose exact
    # contents occur in more than one repository.
    candidate_files = {}

    for group in hash_groups.values():

        if len({
            item["repo"]
            for item in group
        }) < 2:
            continue

        for item in group:
            candidate_files[
                (item["repo"], item["path"])
            ] = item

    candidates = list(candidate_files.values())

    if history_limit > 0:
        candidates = candidates[:history_limit]

    history_rows = []

    print(
        f"Tracing commit history for "
        f"{len(candidates)} exact-reuse candidate files..."
    )

    for index, item in enumerate(candidates, start=1):

        commits = get_file_commits(
            session,
            item["repo"],
            item["path"],
            max_pages=history_pages
        )

        for commit in commits:

            commit_data = commit.get("commit") or {}
            author_data = commit_data.get("author") or {}
            committer_data = commit_data.get("committer") or {}

            github_author = commit.get("author") or {}

            history_rows.append({
                "repo": item["repo"],
                "path": item["path"],
                "file_sha": item["sha"],
                "commit_sha": commit.get("sha"),
                "commit_date": author_data.get("date"),
                "committer_date": committer_data.get("date"),
                "author_name": author_data.get("name"),
                "author_login": github_author.get("login"),
                "message": commit_data.get("message"),
                "commit_url": commit.get("html_url"),
            })

        if index % 10 == 0:
            print(
                f"Commit history: "
                f"{index}/{len(candidates)}"
            )

        time.sleep(pause)

    save_csv(
        Path(output_dir) / "exp2_commit_history.csv",
        [
            "repo",
            "path",
            "file_sha",
            "commit_sha",
            "commit_date",
            "committer_date",
            "author_name",
            "author_login",
            "message",
            "commit_url",
        ],
        history_rows
    )

    return metadata


# ------------------------------------------------------------
# RQ2 Part 2: Local AI detection (ai-detect / DeBERTa)
# ------------------------------------------------------------


def analyze_with_ai_detect(rows, output_dir, limit, checkpoint_every=50, device="cpu"):
    """
    Run ai-detect on unique skill bodies with resumable CSV checkpoints.

    Successful results are saved every checkpoint_every documents. On restart,
    previously scored documents are skipped. Documents that errored are retried.
    """
    print("\nStarting local AI-detection analysis...")

    try:
        from ai_detect.detector import get_detector, classify_text
    except ImportError as exc:
        raise RuntimeError(
            "Could not import ai-detect. Activate the Python environment "
            "where ai-detect is installed, then install it from its cloned "
            "repository with `python -m pip install .`."
        ) from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "exp2_ai_detection_results.csv"
    sentences_path = output_dir / "exp2_ai_detection_sentences.csv"
    checkpoint_path = output_dir / "exp2_ai_detection_checkpoint.csv"
    sentence_checkpoint_path = output_dir / "exp2_ai_detection_sentences_checkpoint.csv"

    document_headers = [
        "content_sha1", "file_shas", "repositories", "paths",
        "model", "checkpoint", "detector_status", "model_ai_pct",
        "ai_count", "human_count", "skipped_count",
        "total_sentences", "scored_sentences",
        "mean_sentence_length", "sentence_length_stddev",
        "sentence_length_cv", "text_metrics_verdict",
        "pattern_totals", "error",
    ]
    sentence_headers = [
        "content_sha1", "sentence_index", "sentence", "label",
        "confidence", "ai_prob", "human_prob", "diagnostics",
    ]

    # Group identical normalized bodies so each is scored once.
    unique_contents = {}
    for row in rows:
        body = remove_frontmatter(row["content"]).strip()
        if len(body) < MIN_AI_DETECT_CHARS:
            continue

        digest = content_hash(body)
        if digest not in unique_contents:
            unique_contents[digest] = {
                "content": body,
                "file_shas": set(),
                "repos": set(),
                "paths": set(),
            }

        item = unique_contents[digest]
        if row.get("sha"):
            item["file_shas"].add(row["sha"])
        if row.get("repo"):
            item["repos"].add(row["repo"])
        if row.get("path"):
            item["paths"].add(row["path"])

    items = list(unique_contents.items())
    if limit > 0:
        items = items[:limit]

    print(
        f"Found {len(unique_contents):,} unique skill bodies "
        f"with at least {MIN_AI_DETECT_CHARS} characters."
    )
    if limit > 0 and len(unique_contents) > limit:
        print(f"Applying AI-detection limit: analyzing {limit:,} bodies.")

    def read_csv_rows(path):
        if not path.exists():
            return []
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def write_checkpoint():
        # Write temporary files first so an interrupted write does not
        # destroy the previous checkpoint.
        temp_docs = checkpoint_path.with_suffix(".csv.tmp")
        temp_sentences = sentence_checkpoint_path.with_suffix(".csv.tmp")

        with temp_docs.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=document_headers, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(document_results)
        temp_docs.replace(checkpoint_path)

        with temp_sentences.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=sentence_headers, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(sentence_results)
        temp_sentences.replace(sentence_checkpoint_path)

        print(
            f"Checkpoint saved: {len(document_results):,} document results "
            f"({checkpoint_path.name})"
        )

    # Resume from the checkpoint, not from the final output file.
    document_results = read_csv_rows(checkpoint_path)
    sentence_results = read_csv_rows(sentence_checkpoint_path)

    completed = {
        row.get("content_sha1")
        for row in document_results
        if row.get("content_sha1")
        and row.get("detector_status") in ("scored", "no_scorable_sentences")
    }

    if completed:
        print(f"Resuming: {len(completed):,} previously completed skill bodies will be skipped.")

    pending = [(digest, item) for digest, item in items if digest not in completed]
    print(f"Remaining AI-detection work: {len(pending):,} skill bodies.")

    if not pending:
        save_csv(results_path, document_headers, document_results)
        save_csv(sentences_path, sentence_headers, sentence_results)
        print("All requested AI-detection bodies already have saved results.")
        return

    print(
        f"Loading {AI_DETECT_CHECKPOINT} on {device.upper()}. "
        "The model is loaded once and reused."
    )
    detector = get_detector(model=AI_DETECT_MODEL, device=device)

    processed_since_checkpoint = 0
    try:
        for index, (digest, item) in enumerate(pending, start=1):
            try:
                result = classify_text(
                    item["content"][:150000],
                    detector=detector,
                )

                ai_count = int(result.get("ai_count") or 0)
                human_count = int(result.get("human_count") or 0)
                skipped_count = int(result.get("skipped_count") or 0)
                total_sentences = int(result.get("total") or 0)
                scored_sentences = ai_count + human_count
                metrics = result.get("text_metrics") or {}

                document_results.append({
                    "content_sha1": digest,
                    "file_shas": ";".join(sorted(item["file_shas"])),
                    "repositories": ";".join(sorted(item["repos"])),
                    "paths": ";".join(sorted(item["paths"])),
                    "model": result.get("model") or AI_DETECT_MODEL,
                    "checkpoint": AI_DETECT_CHECKPOINT,
                    "detector_status": (
                        "scored" if scored_sentences > 0
                        else "no_scorable_sentences"
                    ),
                    "model_ai_pct": result.get("model_ai_pct"),
                    "ai_count": ai_count,
                    "human_count": human_count,
                    "skipped_count": skipped_count,
                    "total_sentences": total_sentences,
                    "scored_sentences": scored_sentences,
                    "mean_sentence_length": metrics.get("mean"),
                    "sentence_length_stddev": metrics.get("stddev"),
                    "sentence_length_cv": metrics.get("cv"),
                    "text_metrics_verdict": metrics.get("verdict"),
                    "pattern_totals": json.dumps(
                        result.get("pattern_totals") or {},
                        ensure_ascii=False,
                    ),
                    "error": "",
                })

                for sentence_index, sentence in enumerate(
                    result.get("sentences") or [], start=1
                ):
                    sentence_results.append({
                        "content_sha1": digest,
                        "sentence_index": sentence_index,
                        "sentence": sentence.get("sentence"),
                        "label": sentence.get("label"),
                        "confidence": sentence.get("confidence"),
                        "ai_prob": sentence.get("ai_prob"),
                        "human_prob": sentence.get("human_prob"),
                        "diagnostics": json.dumps(
                            sentence.get("diagnostics") or [],
                            ensure_ascii=False,
                        ),
                    })

            except KeyboardInterrupt:
                print("\nInterrupted. Saving the completed work before exiting...")
                write_checkpoint()
                raise
            except Exception as exc:
                print(f"ai-detect error for {digest}: {exc}", file=sys.stderr)
                document_results.append({
                    "content_sha1": digest,
                    "file_shas": ";".join(sorted(item["file_shas"])),
                    "repositories": ";".join(sorted(item["repos"])),
                    "paths": ";".join(sorted(item["paths"])),
                    "model": AI_DETECT_MODEL,
                    "checkpoint": AI_DETECT_CHECKPOINT,
                    "detector_status": "error",
                    "error": str(exc),
                })

            processed_since_checkpoint += 1
            if (
                processed_since_checkpoint >= checkpoint_every
                or index == len(pending)
            ):
                write_checkpoint()
                processed_since_checkpoint = 0

            if index % 10 == 0 or index == len(pending):
                done_total = len(completed) + index
                print(
                    f"AI detection this run: {index:,}/{len(pending):,} "
                    f"(total completed: {done_total:,}/{len(items):,})"
                )

    except KeyboardInterrupt:
        print("AI detection stopped safely. Run the same command again to resume.")
        raise

    # Publish the final filenames after all requested items have been processed.
    save_csv(results_path, document_headers, document_results)
    save_csv(sentences_path, sentence_headers, sentence_results)
    print(
        "AI detection complete. These scores are model estimates, "
        "not proof that a skill was or was not written by AI."
    )


# ------------------------------------------------------------
# RQ2 Part 3: Text similarity
# ------------------------------------------------------------

def analyze_text_similarity(
    rows,
    output_dir,
    threshold,
    top_k
):

    print("\nStarting text similarity analysis...")

    documents = []

    for row in rows:

        body = remove_frontmatter(
            row["content"]
        ).strip()

        if len(body) < 100:
            continue

        documents.append({
            **row,
            "body": body,
        })

    if len(documents) < 2:
        print("Not enough documents for similarity analysis.")
        return

    print(
        f"Comparing {len(documents)} skill documents..."
    )

    texts = [
        item["body"]
        for item in documents
    ]

    # Character n-grams help detect copied text even when
    # small wording or formatting changes are made.
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=1,
        max_features=150000,
        sublinear_tf=True,
        dtype=float,
    )

    matrix = vectorizer.fit_transform(texts)

    neighbors = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=min(top_k + 1, len(documents)),
        n_jobs=-1,
    )

    neighbors.fit(matrix)

    similarity_rows = []
    seen_pairs = set()

    # Process chunks instead of calculating and storing the
    # entire N x N similarity matrix.
    chunk_size = 500

    for start in range(0, len(documents), chunk_size):

        end = min(
            start + chunk_size,
            len(documents)
        )

        distances, indices = neighbors.kneighbors(
            matrix[start:end]
        )

        for local_index, (row_distances, row_indices) in enumerate(
            zip(distances, indices)
        ):

            i = start + local_index
            first = documents[i]

            for distance, j in zip(
                row_distances,
                row_indices
            ):

                if i == j:
                    continue

                second = documents[j]

                # RQ2 is specifically about reuse across repos.
                if first["repo"] == second["repo"]:
                    continue

                similarity = 1.0 - float(distance)

                if similarity < threshold:
                    continue

                pair = tuple(sorted([
                    (first["repo"], first["path"]),
                    (second["repo"], second["path"]),
                ]))

                if pair in seen_pairs:
                    continue

                seen_pairs.add(pair)

                similarity_rows.append({
                    "repo_a": first["repo"],
                    "path_a": first["path"],
                    "repo_b": second["repo"],
                    "path_b": second["path"],
                    "skill_name_a": first["name"],
                    "skill_name_b": second["name"],
                    "sha_a": first["sha"],
                    "sha_b": second["sha"],
                    "cosine_similarity": round(
                        similarity,
                        4
                    ),
                    "exact_hash_match": (
                        first["sha"] == second["sha"]
                    ),
                })

        print(
            f"Similarity analysis: "
            f"{end}/{len(documents)} documents"
        )

    similarity_rows.sort(
        key=lambda x: x["cosine_similarity"],
        reverse=True
    )

    save_csv(
        Path(output_dir) / "exp2_text_similarity.csv",
        [
            "repo_a",
            "path_a",
            "repo_b",
            "path_b",
            "skill_name_a",
            "skill_name_b",
            "sha_a",
            "sha_b",
            "cosine_similarity",
            "exact_hash_match",
        ],
        similarity_rows
    )

    print(
        f"Found {len(similarity_rows)} cross-repository "
        f"pairs at similarity >= {threshold}."
    )


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="CS520 Experiment 2: Skill provenance and movement"
    )

    parser.add_argument(
        "--db",
        default="agent_skills_sample.db"
    )

    parser.add_argument(
        "--out",
        default="exp2_results"
    )

    parser.add_argument(
        "--ai-detect-limit",
        "--gptzero-limit",
        dest="ai_detect_limit",
        type=int,
        default=DEFAULT_AI_DETECT_LIMIT,
        help="Maximum unique skill bodies to analyze (0 = unlimited)."
    )

    parser.add_argument(
        "--history-limit",
        type=int,
        default=DEFAULT_HISTORY_LIMIT
    )

    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=50,
        help="Save resumable AI-detection progress every N documents."
    )

    parser.add_argument(
        "--ai-detect-device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Inference device. Use cuda only after confirming PyTorch CUDA works."
    )

    parser.add_argument(
        "--history-pages",
        type=int,
        default=5
    )

    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10
    )

    parser.add_argument(
        "--pause",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--skip-ai-detect",
        "--skip-gptzero",
        dest="skip_ai_detect",
        action="store_true",
        help="Skip local ai-detect analysis."
    )

    parser.add_argument(
        "--skip-history",
        action="store_true"
    )

    parser.add_argument(
        "--skip-similarity",
        action="store_true"
    )

    args = parser.parse_args()

    output_dir = Path(args.out)
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    database = Path(args.db)

    if not database.exists():
        raise FileNotFoundError(
            f"Database not found: {database}"
        )

    conn = sqlite3.connect(str(database))
    conn.row_factory = sqlite3.Row

    try:

        rows = load_artifacts(conn)

        print(
            f"\nLoaded {len(rows):,} skill records."
        )

        print(
            f"Found {len(set(r['repo'] for r in rows)):,} "
            f"unique repositories."
        )

        # 1. Fork detection and commit history.
        if not args.skip_history:

            analyze_forks_and_history(
                rows,
                output_dir,
                args.history_limit,
                args.history_pages,
                args.pause
            )

        # 2. Local AI detection.
        if not args.skip_ai_detect:

            analyze_with_ai_detect(
                rows,
                output_dir,
                args.ai_detect_limit,
                checkpoint_every=args.checkpoint_every,
                device=args.ai_detect_device,
            )

        # 3. Text similarity.
        if not args.skip_similarity:

            analyze_text_similarity(
                rows,
                output_dir,
                args.similarity_threshold,
                args.top_k
            )

        print("\nExperiment 2 completed.")
        print(f"Results directory: {output_dir.resolve()}")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
