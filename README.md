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

The completed analyses use the official MSR 2027 GitSkills sample database (`data/agent_skills_sample.db`), containing 13,000 distinct skill contents across 29,786 file occurrences and 11,841 repositories. The full dataset contains about 3.8 million files across 282,200 repositories (~41 GB), but running the complete experiments at that scale was not feasible with our available computation. We treat the official deterministic sample as representative of the full dataset for this project; results below are final sample-based findings, not measurements computed over the full corpus. The full dataset remains available at [mvaccargiu/gitskills on Hugging Face](https://huggingface.co/datasets/mvaccargiu/gitskills).

To verify database accessibility:

```bash
python -c "from src.db import get_table_counts; print(get_table_counts())"
```

The expected output for the GitSkills sample is:

```
{'mining_runs': 7, 'repos': 11841, 'artifact_siblings': 47829, 'artifacts': 29786}
```

## Experiments

### Experiment 1: Concentration of Agent Skill Reuse (RQ1)

**Research question:** How concentrated is the reuse of agent skills across repositories?

This experiment groups exact `file_sha` matches to measure how skills are reused across repositories. It reports Gini coefficients, HHI concentration scores, top-share/Pareto statistics, Lorenz curves, and a repository-skill dependency graph.

```bash
python experiments/exp1_skill_concentration.py
```

#### Final Findings (Representative Sample)

The experiment analyzes **29,786 skill occurrences**, **13,000 distinct skill contents**, and **11,841 repositories** from the representative sample. The results show a long-tailed reuse pattern:

| Metric | Result |
|---|---:|
| Skills reused across more than one repository | 2,854 (22.0%) |
| Occurrences belonging to reused skills | 18,855 (63.3%) |
| Skill occurrence Gini coefficient | 0.510 |
| Repository portfolio Gini coefficient | 0.475 |

#### Visualizations

The occurrence distribution shows how frequently each distinct skill content appears, using logarithmic axes to make the long tail visible.

![Figure 1: Occurrences per distinct skill](experiments/figures/figure1_occurrences_per_skill.png)

The Lorenz curves compare how unevenly occurrences are distributed across skill contents and how distinct skill contents are distributed across repositories. The dashed diagonal represents perfect equality.

![Figure 2: Lorenz curves for skill reuse and repository portfolios](experiments/figures/figure2_lorenz_curves.png)

The static dependency graph shows the most widely reused skills and the repositories containing them.

![Figure 3: Skill-repository dependency graph](experiments/figures/figure3_skill_repository_graph.png)

For exploration, open the [interactive skill-repository dependency graph](experiments/figures/interactive_skill_repository_graph.html). It supports zooming, panning, dragging, searching by repository, skill name, description, or SHA prefix, and clicking nodes to highlight direct dependencies. Hover over a skill to see its parsed name, description, and SHA prefix.

---

### Experiment 2: Mechanisms of Skill Movement (RQ2)

*Objective:* Determine how skills move between repositories (verbatim copies, repository forks, commit transfers, AI generation indicators).

This experiment investigates three potential mechanisms of skill movement:

- **AI Generation Indicators:** A locally run DeBERTa-based AI text detector estimates whether skill documents exhibit AI-like writing characteristics.
- **Repository Forks and Commit History:** The GitHub API is used to inspect repository metadata, identify forks and parent repositories, and collect available commit-history information.
- **Text Similarity and Exact Reuse:** Exact content hashes and TF-IDF character n-gram similarity are used to identify identical and highly similar skills across repositories.

#### Running Experiment 2

Experiment 2 uses the GitSkills sample database at `data/agent_skills_sample.db`.

A GitHub personal access token is recommended to increase API rate limits.

Install the project dependencies before running the experiment:

```bash
pip install -r requirements.txt
```

On Windows Command Prompt, set the token before running:
```bash
set GITHUB_TOKEN=YOUR_GITHUB_TOKEN
```

The AI detector is provided by [houtini-ai/ai-detect](https://github.com/houtini-ai/ai-detect). Follow the installation instructions in the `ai-detect` directory. The detector uses the `desklib/ai-text-detector-v1.01` model, which is downloaded when first used.

Run the experiment from the project root:
```bash
python experiments/exp2_provenance_movement_checkpoint.py --db data/agent_skills_sample.db --out exp2_results_full --ai-detect-limit 0 --ai-detect-device cuda
```

Use `--ai-detect-device cpu` if CUDA is unavailable.

The AI detection stage can take several hours depending on hardware. Progress is saved in checkpoint files, allowing interrupted AI detection runs to resume.

The script collects repository metadata, fork information, commit-history data, AI detection results, and text similarity results. Generated results are written to the specified output directory.

To regenerate the Experiment 2 visualizations after running the analysis:

```bash
python experiments/plot_exp2_results.py
```

#### Visualizations

The AI detection score distribution shows the range of AI-likelihood scores assigned to the analyzed skill documents.

![Figure 4: AI detection score distribution](experiments/figures/figure4_ai_detection_distribution.png)

The text similarity distribution shows cosine similarity scores for candidate pairs of skill documents across repositories.

![Figure 5: Text similarity distribution](experiments/figures/figure5_text_similarity_distribution.png)

The exact reuse distribution shows how many repositories share each identical skill content hash.

![Figure 6: Exact reuse spread](experiments/figures/figure6_exact_reuse_spread.png)

The reuse mechanisms figure summarizes fork-status evidence among repository-skill records identified through exact content reuse.

![Figure 7: Reuse mechanisms](experiments/figures/figure7_reuse_mechanisms.png)

#### Limitations

AI detector scores are estimates of AI-like writing characteristics and do not prove that a document was generated by AI. Text similarity identifies potentially copied or related content but does not independently establish copying or its direction. GitHub metadata and commit-history coverage may be incomplete due to API availability, rate limits, and repository history limitations.

---

### Experiment 3: Clone Detection and Genealogies (RQ3)

*Objective:* Analyze whether agent skill copies follow code clone genealogy patterns across all `29,786` file occurrences and `12,878` qualifying deduplicated skills in `data/agent_skills_sample.db`:
- **Type-1 Clones:** Exact byte-for-byte SHA-1 matches, separating cross-repo copying from intra-repo multi-harness duplication.
- **Type-2 Clones:** Distinct SHA-1 files sharing an identical normalized instruction body after YAML frontmatter removal (frontmatter-only or formatting/URL edits).
- **Type-3 Clones:** Modified near-miss skills detected via YAML-stripped TF-IDF similarity (chunked cosine $\ge 0.80$), threshold sensitivity ($\tau \in \{0.75, 0.80, 0.85, 0.90\}$), and `all-MiniLM-L6-v2` neural cross-validation.
- **Clone Genealogies & Statistical Validation:** Two-tier temporal ordering (`first_commit_at` with verified `repo_created_at` baseline), verified ownership (`repos.owner`) and commit-author tracking, and Mann-Whitney U / $\chi^2$ / binomial significance tests.

To run Experiment 3:

```bash
python experiments/exp3_clone_genealogy.py
```

#### Findings Summary (`agent_skills_sample.db`)

| Metric | Measured Result |
|---|---:|
| Total `SKILL.md` occurrences / unique SHA-1s | `29,786` / `13,000` (`56.4%` verbatim duplication) |
| Cross-repo exact clones (`Type-1`) | `2,854` SHAs (`18,855` files; `83.8%` inter-owner, $p = 6.0 \times 10^{-312}$) |
| Intra-repo multi-harness clones (`Type-1`) | `524` SHAs (`1,309` files across agent folders in 1 repo) |
| Normalized-body clones (`Type-2`) | `39` groups (`85` SHAs, `56` pairs; `20` frontmatter-only edits) |
| Near-miss modified clones (`Type-3`, $\ge 0.80$) | `4,766` pairs (`2,288` cross-repo; `252` connected families) |
| Type-3 cross-repo ownership split | `61.3%` intra-owner (`1,402`) vs `38.7%` inter-owner (`886`, $p = 3.0 \times 10^{-27}$) |
| Origin vs adopter stars (`Type-1`, $n=2,851$) | Median `11.0` vs `4.5` stars (Mann-Whitney $p = 6.4 \times 10^{-41}$) |
| Does copying breed mutation? (`Type-1` $\rightarrow$ `Type-3`) | `33.0%` vs `25.2%` verbatim copy rate ($p = 3.5 \times 10^{-7}$) |

| Type-1 Copy Distribution | Near-Miss Similarity & Sensitivity | Clone Family Size Distribution |
| :---: | :---: | :---: |
| ![Figure 8](experiments/figures/figure8_type1_copy_distribution.png) | ![Figure 9](experiments/figures/figure9_near_miss_similarity_hist.png) | ![Figure 10](experiments/figures/figure10_clone_cluster_sizes.png) |

| Genealogy, Popularity & Diffusion Span | Chronological Clone Family Case Study |
| :---: | :---: |
| ![Figure 11](experiments/figures/figure11_genealogy_diffusion.png) | ![Figure 12](experiments/figures/figure12_clone_family_case_study.png) |
