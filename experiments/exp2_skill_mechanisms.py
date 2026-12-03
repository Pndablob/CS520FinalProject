
"""
Experiment 2: Identify mechanisms associated with agent-skill reuse.

Answers RQ2: Through what mechanisms do skills move between repositories?

This experiment uses exact file_sha matches to identify the same skill content
in multiple repositories, then checks GitHub repository metadata for fork
relationships. It does NOT infer a direction of copying from timestamps alone.
"""

import argparse
import os
import sys
import time
from typing import Dict, Optional

import pandas as pd
import requests

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.db import get_connection


GITHUB_API = "https://api.github.com"


def load_reused_skill_rows(conn) -> pd.DataFrame:
    """Return each exact skill-content occurrence in a repository."""

    return pd.read_sql_query(
        """
        SELECT file_sha, repo_full_name, name, description
        FROM artifacts
        WHERE file_sha IS NOT NULL
          AND repo_full_name IS NOT NULL
        ORDER BY file_sha, repo_full_name
        """,
        conn,
    )


def summarize_skill_reuse(rows: pd.DataFrame) -> pd.DataFrame:
    """Group exact hashes and retain only hashes found in multiple repositories."""

    grouped = (
        rows.groupby("file_sha")
        .agg(
            occurrence_count=("file_sha", "size"),
            repo_count=("repo_full_name", "nunique"),
            repositories=("repo_full_name", lambda x: sorted(set(x))),
            skill_names=(
                "name",
                lambda x: sorted(
                    {str(v) for v in x.dropna() if str(v).strip()}
                ),
            ),
        )
        .reset_index()
    )

    return grouped[grouped["repo_count"] > 1].sort_values(
        ["repo_count", "occurrence_count"],
        ascending=False,
    )


def github_headers(token: Optional[str]) -> Dict[str, str]:
    """Build headers for GitHub API requests."""

    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    if token:
        headers["Authorization"] = f"Bearer {token}"

    return headers


def fetch_repo_metadata(
    repo_full_name: str,
    headers: Dict[str, str],
    session: requests.Session,
    pause: float = 0.1,
) -> Dict[str, object]:
    """Fetch repository metadata with rate-limit handling and retries."""

    url = f"{GITHUB_API}/repos/{repo_full_name}"

    def error_result(status):
        return {
            "repo_full_name": repo_full_name,
            "is_fork": None,
            "parent_full_name": None,
            "source_full_name": None,
            "created_at": None,
            "pushed_at": None,
            "default_branch": None,
            "html_url": None,
            "description": None,
            "metadata_status": status,
        }

    for attempt in range(5):
        try:
            response = session.get(
                url,
                headers=headers,
                timeout=30,
            )

            if response.status_code == 200:
                data = response.json()
                parent = data.get("parent") or {}
                source = data.get("source") or {}

                time.sleep(pause)

                return {
                    "repo_full_name": data.get(
                        "full_name",
                        repo_full_name,
                    ),
                    "is_fork": bool(data.get("fork", False)),
                    "parent_full_name": parent.get("full_name"),
                    "source_full_name": source.get("full_name"),
                    "created_at": data.get("created_at"),
                    "pushed_at": data.get("pushed_at"),
                    "default_branch": data.get("default_branch"),
                    "html_url": data.get("html_url"),
                    "description": data.get("description"),
                    "metadata_status": "ok",
                }

            remaining = response.headers.get("X-RateLimit-Remaining")
            reset = response.headers.get("X-RateLimit-Reset")
            retry_after = response.headers.get("Retry-After")

            rate_limited = (
                response.status_code == 429
                or (
                    response.status_code == 403
                    and (
                        remaining == "0"
                        or "rate limit exceeded" in response.text.lower()
                        or "secondary rate limit" in response.text.lower()
                    )
                )
            )

            if rate_limited:
                if retry_after:
                    wait = int(retry_after) + 2
                elif reset:
                    wait = max(
                        5,
                        int(reset) - int(time.time()) + 2,
                    )
                else:
                    wait = min(60 * (attempt + 1), 300)

                print(
                    f"\nRate limit reached. Waiting {wait} seconds..."
                )
                time.sleep(wait)
                continue

            if response.status_code >= 500:
                time.sleep(5 * (attempt + 1))
                continue

            return error_result(f"http_{response.status_code}")

        except requests.RequestException:
            time.sleep(5 * (attempt + 1))

    return error_result("max_retries_exceeded")


def build_skill_repository_rows(reused: pd.DataFrame) -> pd.DataFrame:
    """Create one row per reused hash/repository combination."""

    records = []

    for _, row in reused.iterrows():
        for repo in row["repositories"]:
            records.append(
                {
                    "file_sha": row["file_sha"],
                    "repo_full_name": repo,
                    "repo_count_for_skill": int(row["repo_count"]),
                    "occurrence_count_for_skill": int(
                        row["occurrence_count"]
                    ),
                    "skill_names": "; ".join(row["skill_names"]),
                }
            )

    return pd.DataFrame(records)


def classify_reuse(
    skill_repo_rows: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Classify exact-reuse observations using observed fork-parent links."""

    metadata = metadata.copy()

    if metadata.empty:
        metadata_by_repo = {}
    else:
        # Keep one metadata record per repository.
        # Prefer successful API results over failed attempts.
        metadata["_is_success"] = metadata["metadata_status"].eq("ok")

        metadata = (
            metadata
            .sort_values("_is_success")
            .drop_duplicates(
                subset=["repo_full_name"],
                keep="last",
            )
            .drop(columns=["_is_success"])
        )

        metadata_by_repo = metadata.set_index(
            "repo_full_name"
        ).to_dict("index")

    repos_by_sha = (
        skill_repo_rows.groupby("file_sha")["repo_full_name"]
        .apply(lambda values: set(values))
        .to_dict()
    )

    output = []

    for sha, repos in repos_by_sha.items():
        for repo in sorted(repos):
            info = metadata_by_repo.get(repo, {})

            status = info.get("metadata_status", "not_fetched")
            is_fork = info.get("is_fork")
            parent = info.get("parent_full_name")

            if status != "ok":
                category = "unknown"
                parent_has_same_skill = None

            elif is_fork and parent:
                parent_has_same_skill = parent in repos

                category = (
                    "fork-associated"
                    if parent_has_same_skill
                    else "fork-but-parent-not-observed-with-skill"
                )

            else:
                parent_has_same_skill = False
                category = "cross-repository-duplicate"

            output.append(
                {
                    "file_sha": sha,
                    "repo_full_name": repo,
                    "is_fork": is_fork,
                    "parent_full_name": parent,
                    "parent_has_same_skill": parent_has_same_skill,
                    "evidence_category": category,
                    "metadata_status": status,
                }
            )

    return pd.DataFrame(output)


def create_figures(
    reused: pd.DataFrame,
    classifications: pd.DataFrame,
    figures_dir: str,
) -> None:
    """Generate and save Experiment 2 visualizations."""

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError(
            "Matplotlib is required to generate figures. "
            "Install it using: pip install matplotlib"
        )

    os.makedirs(figures_dir, exist_ok=True)

    # ---------------------------------------------------------
    # Figure 1: Distribution of reuse mechanisms
    # ---------------------------------------------------------

    category_labels = {
        "cross-repository-duplicate": "Cross-repository duplicate",
        "fork-associated": "Fork-associated",
        "fork-but-parent-not-observed-with-skill": (
            "Fork, parent not observed with skill"
        ),
        "unknown": "Unknown",
    }

    category_order = list(category_labels.keys())

    category_counts = (
        classifications["evidence_category"]
        .value_counts()
        .reindex(category_order, fill_value=0)
    )

    labels = [
        category_labels[category]
        for category in category_order
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        labels,
        category_counts.values,
    )

    ax.set_title("Distribution of Skill Reuse Evidence")
    ax.set_xlabel("Evidence Category")
    ax.set_ylabel("Number of Repository-Skill Observations")
    ax.tick_params(axis="x", rotation=20)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{int(height):,}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )

    fig.tight_layout()

    fig.savefig(
        os.path.join(figures_dir, "reuse_mechanisms.png"),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # Figure 2: Most frequently reused exact skill contents
    # ---------------------------------------------------------

    top_skills = (
        reused.sort_values(
            ["repo_count", "occurrence_count"],
            ascending=False,
        )
        .head(20)
        .copy()
    )

    top_skills = top_skills.sort_values("repo_count")

    skill_labels = [
        str(sha)[:12]
        for sha in top_skills["file_sha"]
    ]

    fig, ax = plt.subplots(figsize=(10, 8))

    bars = ax.barh(
        skill_labels,
        top_skills["repo_count"],
    )

    ax.set_title("20 Most Widely Reused Exact Skill Contents")
    ax.set_xlabel("Number of Repositories")
    ax.set_ylabel("Skill SHA (First 12 Characters)")

    for bar in bars:
        width = bar.get_width()
        ax.annotate(
            f"{int(width):,}",
            xy=(width, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
        )

    fig.tight_layout()

    fig.savefig(
        os.path.join(figures_dir, "most_reused_skills.png"),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # Figure 3: Distribution of repositories per reused skill
    # ---------------------------------------------------------

    repo_counts = reused["repo_count"]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        repo_counts,
        bins=20,
        edgecolor="black",
    )

    ax.set_title("Distribution of Repositories per Reused Skill")
    ax.set_xlabel("Number of Repositories Containing the Skill")
    ax.set_ylabel("Number of Distinct Reused Skills")

    fig.tight_layout()

    fig.savefig(
        os.path.join(figures_dir, "repositories_per_skill.png"),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved three figures to: {figures_dir}")


def write_report(
    report_path: str,
    reused: pd.DataFrame,
    metadata: pd.DataFrame,
    classifications: pd.DataFrame,
    total_occurrences: int,
    total_repositories: int,
) -> None:
    """Write the preliminary findings report."""

    os.makedirs(
        os.path.dirname(report_path) or ".",
        exist_ok=True,
    )

    fork_linked_repos = int(
        (
            classifications["evidence_category"]
            == "fork-associated"
        ).sum()
    )

    cross_repo_repos = int(
        (
            classifications["evidence_category"]
            == "cross-repository-duplicate"
        ).sum()
    )

    unknown_repos = int(
        (
            classifications["evidence_category"]
            == "unknown"
        ).sum()
    )

    # Count unique repositories rather than metadata rows.
    if metadata.empty:
        metadata_ok = 0
        metadata_total = 0
    else:
        metadata_total = metadata["repo_full_name"].nunique()

        metadata_ok = metadata.loc[
            metadata["metadata_status"].eq("ok"),
            "repo_full_name",
        ].nunique()

    lines = [
        "# Experiment 2 Preliminary Findings: Mechanisms Associated with Skill Reuse",
        "",
        "**Research question:** Through what mechanisms do skills move between repositories?",
        "**Matching method:** Exact `file_sha` equality.",
        "",
        "## Summary",
        "",
        f"- Artifact occurrences in the database: **{total_occurrences:,}**",
        f"- Repositories represented in the database: **{total_repositories:,}**",
        f"- Exact skill hashes found in more than one repository: **{len(reused):,}**",
        f"- Repositories with GitHub metadata retrieved: **{metadata_ok:,} / {metadata_total:,}**",
        "",
        "## Evidence from repository metadata",
        "",
        f"- Fork-associated repository/skill observations: **{fork_linked_repos:,}**",
        f"- Cross-repository duplicate observations without an observed direct parent link: **{cross_repo_repos:,}**",
        f"- Unknown observations because metadata was unavailable: **{unknown_repos:,}**",
        "",
        "These are repository/skill observations, not counts of unique copying events. "
        "A fork-parent match shows that both repositories contain the same exact skill "
        "content and that GitHub records a parent relationship. It does not prove that "
        "the skill was introduced by the fork. A non-fork duplicate does not identify "
        "the source repository or establish a copying direction.",
        "",
        "## Most widely reused exact skill contents",
        "",
        "| SHA prefix | Repositories | Occurrences |",
        "|---|---:|---:|",
    ]

    for _, row in reused.head(20).iterrows():
        lines.append(
            f"| `{str(row['file_sha'])[:12]}` | "
            f"{int(row['repo_count']):,} | "
            f"{int(row['occurrence_count']):,} |"
        )

    lines += [
        "",
        "## Figures",
        "",
        "- `figures/reuse_mechanisms.png`: distribution of reuse evidence categories.",
        "- `figures/most_reused_skills.png`: 20 most widely reused exact skill contents.",
        "- `figures/repositories_per_skill.png`: distribution of repositories per reused skill.",
        "",
        "## Interpretation and limitations",
        "",
        "This experiment identifies evidence consistent with two possible mechanisms: "
        "(1) repository-fork lineage, when a fork and its recorded parent both contain "
        "the same exact skill hash, and (2) distribution across repositories without "
        "an observed direct fork-parent link. The second category may include manual "
        "copying, templates, shared catalogs, or other distribution channels; this "
        "dataset and metadata alone cannot distinguish among them.",
        "",
        "Creation and push timestamps are retained in the repository metadata CSV for "
        "descriptive follow-up, but timestamps alone are not treated as proof of copying "
        "direction. This experiment intentionally uses exact hashes rather than fuzzy "
        "text similarity or modified-copy genealogy.",
        "",
        "## Output files",
        "",
        "- `experiment_2_reused_skills.csv`: reused exact hashes and repository counts.",
        "- `experiment_2_skill_repository_rows.csv`: one row per reused hash/repository.",
        "- `experiment_2_github_metadata.csv`: GitHub repository metadata.",
        "- `experiment_2_reuse_classifications.csv`: evidence category for each row.",
        "- `figures/`: three generated PNG figures.",
        "",
    ]

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def generate_figures_only(output_dir: str) -> None:
    """Generate figures from existing CSV files without GitHub API requests."""

    reused_path = os.path.join(
        output_dir,
        "experiment_2_reused_skills.csv",
    )

    classifications_path = os.path.join(
        output_dir,
        "experiment_2_reuse_classifications.csv",
    )

    if not os.path.exists(reused_path):
        raise FileNotFoundError(
            f"Could not find {reused_path}. "
            "Run Experiment 2 first."
        )

    if not os.path.exists(classifications_path):
        raise FileNotFoundError(
            f"Could not find {classifications_path}. "
            "Run Experiment 2 first."
        )

    reused = pd.read_csv(reused_path)
    classifications = pd.read_csv(classifications_path)

    figures_dir = os.path.join(output_dir, "figures")

    create_figures(
        reused,
        classifications,
        figures_dir,
    )


def run_experiment_2(
    output_dir: str,
    github_token: Optional[str] = None,
    max_repositories: Optional[int] = None,
    pause: float = 0.1,
) -> None:
    """Run the complete Experiment 2 pipeline."""

    start = time.time()
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 72)
    print("CS 520 Project: Running Experiment 2 (Mechanisms of Skill Reuse)")
    print("=" * 72)

    conn = get_connection()

    try:
        rows = load_reused_skill_rows(conn)
    finally:
        conn.close()

    if rows.empty:
        print(
            "No artifacts with both file_sha and repo_full_name were found."
        )
        return

    total_occurrences = len(rows)
    total_repositories = rows["repo_full_name"].nunique()

    reused = summarize_skill_reuse(rows)
    skill_repo_rows = build_skill_repository_rows(reused)

    reused.to_csv(
        os.path.join(output_dir, "experiment_2_reused_skills.csv"),
        index=False,
    )

    skill_repo_rows.to_csv(
        os.path.join(output_dir, "experiment_2_skill_repository_rows.csv"),
        index=False,
    )

    print(
        f"[1/4] Loaded {total_occurrences:,} artifact rows "
        f"from {total_repositories:,} repositories."
    )

    print(
        f"[2/4] Found {len(reused):,} exact skill hashes "
        "used in multiple repositories."
    )

    if skill_repo_rows.empty:
        print(
            "No cross-repository exact duplicates found; "
            "no GitHub lookups are needed."
        )
        return

    repo_counts = (
        skill_repo_rows.groupby("repo_full_name")
        .size()
        .sort_values(ascending=False)
    )

    repos_to_fetch = repo_counts.index.tolist()

    if max_repositories is not None:
        repos_to_fetch = repos_to_fetch[:max_repositories]

    session = requests.Session()
    headers = github_headers(github_token)

    metadata_path = os.path.join(
        output_dir,
        "experiment_2_github_metadata.csv",
    )

    # Load previously saved results so successful requests are not repeated.
    if os.path.exists(metadata_path):
        previous = pd.read_csv(metadata_path)
        metadata_records = previous.to_dict("records")

        print(
            f"Loaded {len(metadata_records):,} "
            "previously saved metadata rows."
        )

    else:
        metadata_records = []

    metadata_by_repo = {
        row["repo_full_name"]: row
        for row in metadata_records
    }

    print(
        f"[3/4] Fetching GitHub metadata for "
        f"{len(repos_to_fetch):,} repositories..."
    )

    for index, repo in enumerate(repos_to_fetch, start=1):

        # Skip repositories already retrieved successfully.
        previous = metadata_by_repo.get(repo)

        if previous and previous.get("metadata_status") == "ok":
            continue

        result = fetch_repo_metadata(
            repo,
            headers,
            session,
            pause=pause,
        )

        metadata_by_repo[repo] = result

        # Save progress every 25 repositories.
        if index % 25 == 0 or index == len(repos_to_fetch):
            metadata = pd.DataFrame(metadata_by_repo.values())
            metadata.to_csv(metadata_path, index=False)

            successful = sum(
                row.get("metadata_status") == "ok"
                for row in metadata_by_repo.values()
            )

            print(
                f"      Processed {index:,}/{len(repos_to_fetch):,}; "
                f"{successful:,} successful metadata records."
            )

    metadata = pd.DataFrame(metadata_by_repo.values())

    # Repositories omitted by --max-repositories remain explicitly unknown.
    fetched = set(repos_to_fetch)

    omitted = sorted(
        set(skill_repo_rows["repo_full_name"]) - fetched
    )

    if omitted:
        omitted_rows = pd.DataFrame(
            {
                "repo_full_name": omitted,
                "is_fork": [None] * len(omitted),
                "parent_full_name": [None] * len(omitted),
                "source_full_name": [None] * len(omitted),
                "created_at": [None] * len(omitted),
                "pushed_at": [None] * len(omitted),
                "default_branch": [None] * len(omitted),
                "html_url": [None] * len(omitted),
                "description": [None] * len(omitted),
                "metadata_status": [
                    "not_fetched_due_to_limit"
                ] * len(omitted),
            }
        )

        metadata = pd.concat(
            [metadata, omitted_rows],
            ignore_index=True,
        )

    metadata.to_csv(metadata_path, index=False)

    classifications = classify_reuse(
        skill_repo_rows,
        metadata,
    )

    classifications.to_csv(
        os.path.join(
            output_dir,
            "experiment_2_reuse_classifications.csv",
        ),
        index=False,
    )

    # Generate the three figures.
    figures_dir = os.path.join(output_dir, "figures")

    create_figures(
        reused,
        classifications,
        figures_dir,
    )

    report_path = os.path.join(
        output_dir,
        "experiment_2_preliminary_findings.md",
    )

    write_report(
        report_path,
        reused,
        metadata,
        classifications,
        total_occurrences,
        total_repositories,
    )

    print("[4/4] Saved CSV outputs, figures, and report:")
    print(f"      {output_dir}")
    print(f"      {figures_dir}")
    print(f"      {report_path}")
    print(
        f"Experiment 2 completed in {time.time() - start:.1f} seconds."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run Experiment 2: investigate mechanisms "
            "associated with exact skill reuse."
        )
    )

    parser.add_argument(
        "--output-dir",
        default=os.path.join(
            PROJECT_ROOT,
            "experiments",
            "experiment_2",
        ),
        help="Directory for CSV outputs, figures, and the report.",
    )

    parser.add_argument(
        "--github-token",
        default=os.environ.get("GITHUB_TOKEN"),
        help="GitHub token (or set GITHUB_TOKEN) to increase API rate limits.",
    )

    parser.add_argument(
        "--max-repositories",
        type=int,
        default=None,
        help="Optional cap on GitHub lookups; omitted repositories are marked unknown.",
    )

    parser.add_argument(
        "--pause",
        type=float,
        default=0.1,
        help="Seconds to wait between GitHub API requests.",
    )

    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Generate figures from existing CSV files without GitHub API requests.",
    )

    args = parser.parse_args()

    if args.figures_only:
        generate_figures_only(args.output_dir)
    else:
        run_experiment_2(
            output_dir=args.output_dir,
            github_token=args.github_token,
            max_repositories=args.max_repositories,
            pause=args.pause,
        )
