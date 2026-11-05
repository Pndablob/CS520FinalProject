# Analyzing Agent Skill Reuse in GitSkills

CS 520 Final Project  
Dataset: MSR 2027 Mining Challenge GitSkills Dataset  

## Overview

This project analyzes the reuse and diffusion of LLM agent skills using the MSR 2027 Mining Challenge GitSkills dataset (3,797,117 `SKILL.md` files mined from 282,200 public GitHub repositories). Because agent skills currently lack centralized package registries, developers share and maintain them through direct repository copies.

### Research Questions

1. **RQ1:** How concentrated is the reuse of agent skills across repositories?
2. **RQ2:** Through what mechanisms (verbatim copies, forks, commit transfers, AI generation) do skills move between repositories?
3. **RQ3:** Do skill copies follow the genealogy patterns known from classical software code clones?

## Repository Structure

```
.
├── data/
│   ├── README.md                  # Dataset schema, source links, and local setup
│   └── agent_skills_sample.db     # SQLite sample database (ignored in git)
├── src/
│   ├── __init__.py
│   ├── db.py                      # Database access and query utilities
│   ├── preprocessing.py           # YAML frontmatter and instruction text normalization
│   ├── clone_detection.py         # Clone detection and clustering algorithms
│   └── genealogy.py               # Lineage tracing and diffusion tracking
├── experiments/
│   ├── exp3_clone_genealogy.py    # Experiment 3 runner (RQ3)
│   └── figures/                   # Output plots generated from experiments
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

### 1. Environment

Python 3.11 or later is recommended.

```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Dataset

For development, testing, and preliminary evaluation (mid-point milestone), the pipeline runs on the official MSR 2027 GitSkills sample database (`data/agent_skills_sample.db`), which contains ~29.8k skill occurrences and 11.8k repositories with schema identical to the full dataset.

For final scaling, the full dataset (3.8M records across 282k repositories, ~41 GB) is available at [mvaccargiu/gitskills on Hugging Face](https://huggingface.co/datasets/mvaccargiu/gitskills).

To verify database accessibility:

```bash
python -c "from src.db import get_table_counts; print(get_table_counts())"
```

## Experiments

### Experiment 1: Concentration of Agent Skill Reuse (RQ1)

*Objective:* Analyze how concentrated skill reuse is across repositories (dependency graphs, Gini coefficient, Pareto distributions).

```bash
# TODO: Add Experiment 1 execution command
```

---

### Experiment 2: Mechanisms of Skill Movement (RQ2)

*Objective:* Determine how skills move between repositories (verbatim copies, repository forks, commit transfers, AI generation indicators).

```bash
# TODO: Add Experiment 2 execution command
```

---

### Experiment 3: Clone Detection and Genealogies (RQ3)

*Objective:* Analyze whether agent skill copies exhibit classic code clone genealogy patterns:
- **Type-1 Clones:** Exact byte-for-byte SHA-1 matches across repositories.
- **Type-3 Clones:** Modified near-miss skills identified using pairwise vector similarity (default cosine threshold >= 0.80) and grouped into connected component clusters.
- **Clone Genealogies:** Commit timeline ordering, author reuse patterns (intra-author vs. inter-author adoption), and cross-repository diffusion paths.

To run Experiment 3:

```bash
python experiments/exp3_clone_genealogy.py
```

#### Preliminary Results (Sample Dataset)

- **Type-1 Duplication:** 56.4% of analyzed skill files are verbatim copies across repositories.
- **Type-3 Clones:** Semantic clustering identified distinct clone families modifying canonical skill templates.
- **Inter-Author Diffusion:** 92.1% of clone pairs crossed author boundaries.

| Type-1 Copy Distribution | Near-Miss Similarity Distribution | Clone Family Size Distribution |
| :---: | :---: | :---: |
| ![Figure 1](experiments/figures/figure1_type1_copy_distribution.png) | ![Figure 2](experiments/figures/figure2_near_miss_similarity_hist.png) | ![Figure 3](experiments/figures/figure3_clone_cluster_sizes.png) |
