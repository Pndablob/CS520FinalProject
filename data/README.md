# GitSkills Dataset Guide

This project analyzes the **GitSkills** dataset from the **MSR 2027 Mining Challenge**.
- Preprint: [GitSkills: A Dataset of Agent Skills on GitHub (arXiv:2608.10906)](https://arxiv.org/abs/2608.10906)
- Hugging Face Mirror: [mvaccargiu/gitskills](https://huggingface.co/datasets/mvaccargiu/gitskills)
- Sample Repository: [giuseppedestefanis/gitskills-sample](https://github.com/giuseppedestefanis/gitskills-sample)

## Local Data Files

- `data/agent_skills_sample.db`: Self-contained SQLite database containing a deterministic sample of **13,000 distinct skill contents** across **29,786 file occurrences** and **11,841 repositories**.
- Note: Large database files (`*.db`, `*.zip`) are excluded from git tracking via `.gitignore`.

## Schema Overview

The database contains 4 primary relational tables:

1. **`artifacts`** (one row per file occurrence):
   - `repo_full_name`, `path`: Composite identifier
   - `file_sha`: Git blob SHA-1 hash (identical hash = exact Type-1 code clone)
   - `dedup_primary`: Binary flag (`1` for the single representative containing full text and enrichment)
   - `content`: Full text of the `SKILL.md` file (for `dedup_primary=1`)
   - `frontmatter_valid`, `name`, `description`, `body_chars`: Parsed YAML front matter and instruction body metrics
   - `location_class`: `canonical` (`.claude/skills/...`), `skills-dir` (`skills/...`), or `other`
   - `first_commit_at`, `last_commit_at`, `commit_count`: Historical commit activity at the current path
   - `first_commit_author`, `last_commit_author`: Anonymized author keys

2. **`repos`** (one row per repository):
   - `full_name`, `owner`, `stars`, `forks`, `is_fork`, `language`, `license`, `created_at`, `pushed_at`

3. **`artifact_siblings`** (bundled files inside the skill folder):
   - `repo_full_name`, `artifact_path`, `entry_name`, `entry_type`, `entry_size`, `content`

4. **`mining_runs`** (collection run logs):
   - `run_id`, `query`, `started_at`, `finished_at`, `discovered`

