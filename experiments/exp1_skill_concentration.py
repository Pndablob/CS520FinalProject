"""Experiment 1: Measure concentration of agent-skill reuse.

Answers RQ1: How concentrated is the reuse of agent skills across repositories?
The analysis uses SQL aggregation so it can be run on the sample database and
scaled to the full dataset without loading skill contents into memory.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, Iterable, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.db import get_connection


def gini(values: Iterable[float]) -> float:
    """Return the Gini coefficient for a non-negative distribution."""
    array = np.asarray(list(values), dtype=float)
    if len(array) == 0 or np.all(array == 0):
        return 0.0
    array = np.sort(array)
    index = np.arange(1, len(array) + 1)
    return float((2 * np.sum(index * array) / (len(array) * np.sum(array))) - (len(array) + 1) / len(array))


def concentration_metrics(values: pd.Series) -> Dict[str, float]:
    """Calculate distribution-level concentration statistics."""
    counts = values.astype(float).sort_values(ascending=False).reset_index(drop=True)
    total = counts.sum()
    if total == 0:
        return {"gini": 0.0, "hhi": 0.0, "top_1_share": 0.0, "top_5_share": 0.0, "top_10_share": 0.0, "top_20_share": 0.0, "top_80_count": 0.0, "top_80_percent": 0.0}

    shares = counts / total
    top_share = lambda n: float(shares.head(n).sum())
    cumulative = shares.cumsum()
    top_80_count = int((cumulative < 0.8).sum() + 1)
    return {
        "gini": gini(counts),
        "hhi": float((shares ** 2).sum()),
        "top_1_share": top_share(1),
        "top_5_share": top_share(5),
        "top_10_share": top_share(10),
        "top_20_share": top_share(20),
        "top_80_count": top_80_count,
        "top_80_percent": float(top_80_count / len(counts)),
    }


def load_concentration_data(conn) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load only grouped counts needed for RQ1."""
    skill_reuse = pd.read_sql_query(
        """
        SELECT file_sha, COUNT(*) AS occurrence_count,
               COUNT(DISTINCT repo_full_name) AS repo_count
        FROM artifacts
        WHERE file_sha IS NOT NULL
        GROUP BY file_sha
        """,
        conn,
    )
    repo_portfolios = pd.read_sql_query(
        """
        SELECT repo_full_name, COUNT(*) AS occurrence_count,
               COUNT(DISTINCT file_sha) AS distinct_skill_count
        FROM artifacts
        GROUP BY repo_full_name
        """,
        conn,
    )
    return skill_reuse, repo_portfolios


def _lorenz(values: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    sorted_values = np.sort(values.astype(float).to_numpy())
    cumulative = np.insert(np.cumsum(sorted_values) / sorted_values.sum(), 0, 0)
    population = np.linspace(0, 1, len(sorted_values) + 1)
    return population, cumulative


def build_reuse_graph(conn, skill_reuse: pd.DataFrame, top_skills: int = 20) -> nx.Graph:
    """Build a readable top-skill/top-repository projection of the dependency graph."""
    selected = set(
        skill_reuse.sort_values(
            ["repo_count", "occurrence_count", "file_sha"],
            ascending=[False, False, True],
        ).head(top_skills)["file_sha"]
    )
    if not selected:
        return nx.Graph()
    rows = conn.execute(
        """
        SELECT repo_full_name, file_sha, name, description
        FROM artifacts
        WHERE file_sha IN ({})
        """.format(",".join("?" for _ in selected)),
        tuple(selected),
    ).fetchall()
    graph = nx.Graph()
    for row in rows:
        repo = row[0]
        skill = f"skill:{row[1]}"
        graph.add_node(repo, node_type="repository", label=repo)
        if skill not in graph:
            graph.add_node(
                skill,
                node_type="skill",
                label=row[2] or "Unnamed skill",
                sha=row[1][:12],
                description=row[3] or "No description available.",
            )
        if graph.has_edge(repo, skill):
            graph[repo][skill]["weight"] += 1
        else:
            graph.add_edge(repo, skill, weight=1)
    return graph


def write_interactive_graph(graph: nx.Graph, output_path: str, top_skills: int) -> None:
        """Write a standalone D3 force graph with search and neighborhood highlighting."""
        graph_data = {
                "nodes": [
                        {
                                "id": node,
                                "label": data.get("label", node),
                                "type": data["node_type"],
                                "degree": graph.degree(node),
                                "sha": data.get("sha", ""),
                                "description": data.get("description", ""),
                        }
                        for node, data in graph.nodes(data=True)
                ],
                "links": [
                        {"source": source, "target": target, "weight": data.get("weight", 1)}
                        for source, target, data in graph.edges(data=True)
                ],
        }
        graph_json = json.dumps(graph_data).replace("<", "\\u003c")
        html = """<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Interactive Skill Dependency Graph</title>
    <script src="https://cdn.jsdelivr.net/npm/d3@7"></script>
    <style>
        :root { color-scheme: light; font-family: system-ui, sans-serif; }
        body { margin: 0; color: #17212b; background: #f5f7fa; }
        header { padding: 18px 24px 12px; background: #17212b; color: white; }
        h1 { margin: 0 0 6px; font-size: 21px; }
        p { margin: 0; color: #cbd5df; font-size: 13px; }
        .toolbar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; padding: 12px 24px; background: white; border-bottom: 1px solid #d8dee6; }
        input, button { font: inherit; border: 1px solid #b8c2cc; border-radius: 4px; padding: 7px 10px; background: white; }
        input { width: min(360px, 70vw); }
        button { cursor: pointer; color: #17212b; }
        button:hover { background: #edf2f7; }
        .legend { display: inline-flex; gap: 12px; margin-left: auto; font-size: 13px; }
        .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; }
        #status { font-size: 13px; color: #526170; }
        svg { display: block; width: 100%; height: calc(100vh - 144px); min-height: 520px; background: #fbfcfe; }
        .link { stroke: #9aa8b6; stroke-opacity: .38; }
        .node { stroke: white; stroke-width: 1.5px; cursor: pointer; }
        .node.dim, .link.dim { opacity: .08; }
        .node.selected { stroke: #17212b; stroke-width: 3px; }
        .label { pointer-events: none; font-size: 11px; fill: #263443; }
        .label.dim { opacity: .08; }
        .tooltip { position: fixed; pointer-events: none; padding: 8px 10px; border-radius: 4px; color: white; background: #17212b; font-size: 12px; opacity: 0; }
    </style>
</head>
<body>
    <header>
        <h1>Interactive Agent Skill Dependency Graph</h1>
        <p>Top __TOP_SKILLS__ skills by repository reuse. Each edge means a repository contains that exact skill content.</p>
    </header>
    <div class="toolbar">
        <input id="search" type="search" placeholder="Search repository, skill name, or SHA..." aria-label="Search graph">
        <button id="reset">Reset view</button>
        <span id="status"></span>
        <span class="legend"><span><span class="dot" style="background:#d95f02"></span>Repository</span><span><span class="dot" style="background:#2b5c8f"></span>Skill</span></span>
    </div>
    <svg id="graph" role="img" aria-label="Interactive repository and skill dependency graph"></svg>
    <div class="tooltip" id="tooltip"></div>
    <script>
        const data = __GRAPH_DATA__;
        const svg = d3.select('#graph');
        const width = document.documentElement.clientWidth;
        const height = Math.max(520, window.innerHeight - 144);
        svg.attr('viewBox', `0 0 ${width} ${height}`);
        const viewport = svg.append('g');
        svg.call(d3.zoom().scaleExtent([0.2, 5]).on('zoom', event => viewport.attr('transform', event.transform)));
        const link = viewport.append('g').selectAll('line').data(data.links).join('line').attr('class', 'link').attr('stroke-width', d => Math.min(4, 0.8 + d.weight));
        const node = viewport.append('g').selectAll('circle').data(data.nodes).join('circle')
            .attr('class', 'node').attr('r', d => d.type === 'skill' ? 8 + Math.min(8, d.degree) : 5 + Math.min(9, d.degree / 2))
            .attr('fill', d => d.type === 'skill' ? '#2b5c8f' : '#d95f02')
            .on('click', selectNode).on('mouseover', showTooltip).on('mouseout', hideTooltip)
            .call(d3.drag().on('start', dragstarted).on('drag', dragged).on('end', dragended));
        const label = viewport.append('g').selectAll('text').data(data.nodes).join('text').attr('class', 'label').text(d => d.type === 'skill' ? d.label.slice(0, 28) : d.label.slice(0, 22));
        const simulation = d3.forceSimulation(data.nodes)
            .force('link', d3.forceLink(data.links).id(d => d.id).distance(55))
            .force('charge', d3.forceManyBody().strength(-75))
            .force('center', d3.forceCenter(width / 2, height / 2))
            .force('collide', d3.forceCollide().radius(d => d.type === 'skill' ? 18 : 12));
        simulation.on('tick', () => {
            link.attr('x1', d => d.source.x).attr('y1', d => d.source.y).attr('x2', d => d.target.x).attr('y2', d => d.target.y);
            node.attr('cx', d => d.x).attr('cy', d => d.y);
            label.attr('x', d => d.x + 8).attr('y', d => d.y + 3);
        });
        const tooltip = d3.select('#tooltip');
        const status = d3.select('#status');
        function escapeHtml(value) { return value.replace(/[&<>\"']/g, character => ({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',"'":'&#39;'}[character])); }
        function showTooltip(event, d) { const details = d.type === 'skill' ? `<strong>${escapeHtml(d.label)}</strong><br><span>${escapeHtml(d.description)}</span><br><small>SHA: ${escapeHtml(d.sha)}</small>` : `<strong>${escapeHtml(d.label)}</strong>`; tooltip.style('opacity', 1).html(`${details}<br>${d.degree} connected ${d.type === 'skill' ? 'repositories' : 'skills'}`).style('left', `${event.clientX + 12}px`).style('top', `${event.clientY + 12}px`); }
        function hideTooltip() { tooltip.style('opacity', 0); }
        function selectNode(event, selected) {
            const neighbors = new Set([selected.id]);
            data.links.forEach(d => { if (d.source.id === selected.id) neighbors.add(d.target.id); if (d.target.id === selected.id) neighbors.add(d.source.id); });
            node.classed('dim', d => !neighbors.has(d.id)).classed('selected', d => d.id === selected.id);
            label.classed('dim', d => !neighbors.has(d.id));
            link.classed('dim', d => d.source.id !== selected.id && d.target.id !== selected.id);
            status.text(`${selected.label}: ${neighbors.size - 1} direct dependencies`);
        }
        function reset() { node.classed('dim', false).classed('selected', false); label.classed('dim', false); link.classed('dim', false); status.text(`${data.nodes.length} nodes, ${data.links.length} dependencies`); }
        d3.select('#reset').on('click', reset);
        d3.select('#search').on('input', event => { const query = event.target.value.toLowerCase().trim(); if (!query) return reset(); const matches = new Set(data.nodes.filter(d => `${d.label} ${d.sha} ${d.description}`.toLowerCase().includes(query)).map(d => d.id)); node.classed('dim', d => !matches.has(d.id)); label.classed('dim', d => !matches.has(d.id)); link.classed('dim', d => !matches.has(d.source.id) && !matches.has(d.target.id)); status.text(`${matches.size} matching nodes`); });
        status.text(`${data.nodes.length} nodes, ${data.links.length} dependencies`);
        function dragstarted(event, d) { if (!event.active) simulation.alphaTarget(.3).restart(); d.fx = d.x; d.fy = d.y; }
        function dragged(event, d) { d.fx = event.x; d.fy = event.y; }
        function dragended(event, d) { if (!event.active) simulation.alphaTarget(0); d.fx = null; d.fy = null; }
    </script>
</body>
</html>
""".replace("__TOP_SKILLS__", str(top_skills)).replace("__GRAPH_DATA__", graph_json)
        with open(output_path, "w", encoding="utf-8") as graph_file:
                graph_file.write(html)


def run_experiment_1(
    output_dir: str = os.path.join(PROJECT_ROOT, "experiments", "figures"),
    report_path: Optional[str] = os.path.join(PROJECT_ROOT, "reports", "experiment_1_preliminary_findings.md"),
    top_skills: int = 20,
) -> Dict[str, object]:
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)
    if report_path:
        report_directory = os.path.dirname(report_path)
        if report_directory:
            os.makedirs(report_directory, exist_ok=True)

    print("=" * 70)
    print("CS 520 Project: Running Experiment 1 (Skill Reuse Concentration)")
    print("=" * 70)

    conn = get_connection()
    try:
        skill_reuse, repo_portfolios = load_concentration_data(conn)
        total_occurrences = int(skill_reuse["occurrence_count"].sum())
        reused_skills = skill_reuse[skill_reuse["repo_count"] > 1]
        reused_occurrences = int(reused_skills["occurrence_count"].sum())
        skill_metrics = concentration_metrics(skill_reuse["occurrence_count"])
        repo_metrics = concentration_metrics(repo_portfolios["distinct_skill_count"])

        print(f"[1/4] {total_occurrences:,} occurrences, {len(skill_reuse):,} distinct skills, {len(repo_portfolios):,} repositories")
        print(f"      Reused skills: {len(reused_skills):,} ({len(reused_skills) / len(skill_reuse):.1%})")
        print(f"      Occurrences belonging to reused skills: {reused_occurrences:,} ({reused_occurrences / total_occurrences:.1%})")
        print(f"[2/4] Skill occurrence concentration: Gini={skill_metrics['gini']:.3f}, HHI={skill_metrics['hhi']:.3f}")
        print(f"      Top 10 skills account for {skill_metrics['top_10_share']:.1%} of occurrences")
        print(f"[3/4] Repository portfolio concentration: Gini={repo_metrics['gini']:.3f}, HHI={repo_metrics['hhi']:.3f}")

        occurrence_counts = skill_reuse["occurrence_count"].astype(int)
        thresholds = np.arange(1, occurrence_counts.max() + 1)
        survival_percentages = np.array([(occurrence_counts >= threshold).mean() * 100 for threshold in thresholds])

        fig, axis = plt.subplots(figsize=(8, 5.5))
        axis.step(thresholds, survival_percentages, where="post", color="#2b5c8f", linewidth=2)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title("Skill Reuse Frequency (Complementary Cumulative Distribution)")
        axis.set_xlabel("Minimum occurrences per distinct skill (log scale)")
        axis.set_ylabel("Skills occurring at least this often (%)")
        axis.grid(True, which="both", linestyle="--", alpha=0.4)
        axis.text(
            0.97, 0.95,
            f"{(occurrence_counts == 1).mean():.1%} appear once",
            transform=axis.transAxes,
            ha="right", va="top",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#b8c2cc"},
        )
        fig.tight_layout()
        occurrence_path = os.path.join(output_dir, "figure1_occurrences_per_skill.png")
        fig.savefig(occurrence_path, dpi=300)
        plt.close(fig)

        population, cumulative = _lorenz(skill_reuse["occurrence_count"])
        repo_population, repo_cumulative = _lorenz(repo_portfolios["distinct_skill_count"])
        fig, axis = plt.subplots(figsize=(7, 5))
        axis.plot(population, cumulative, label=f"Skills (Gini {skill_metrics['gini']:.2f})")
        axis.plot(repo_population, repo_cumulative, label=f"Repositories (Gini {repo_metrics['gini']:.2f})")
        axis.plot([0, 1], [0, 1], "k--", linewidth=1, label="Equal distribution")
        axis.set_title("Lorenz Curves")
        axis.set_xlabel("Cumulative population")
        axis.set_ylabel("Cumulative share of reuse")
        axis.legend(fontsize=8)
        axis.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        lorenz_path = os.path.join(output_dir, "figure2_lorenz_curves.png")
        fig.savefig(lorenz_path, dpi=300)
        plt.close(fig)

        graph = build_reuse_graph(conn, skill_reuse, top_skills=top_skills)
        plt.figure(figsize=(12, 8))
        positions = nx.spring_layout(graph, seed=520, k=0.8)
        repo_nodes = [node for node, data in graph.nodes(data=True) if data["node_type"] == "repository"]
        skill_nodes = [node for node, data in graph.nodes(data=True) if data["node_type"] == "skill"]
        nx.draw_networkx_edges(graph, positions, alpha=0.18, width=0.6)
        nx.draw_networkx_nodes(graph, positions, nodelist=repo_nodes, node_color="#d95f02", node_size=70, label="Repository")
        nx.draw_networkx_nodes(graph, positions, nodelist=skill_nodes, node_color="#2b5c8f", node_size=150, label="Skill")
        labels = {node: node[6:14] + "..." for node in skill_nodes}
        labels.update({node: node.split("/")[-1][:18] for node in repo_nodes})
        nx.draw_networkx_labels(graph, positions, labels=labels, font_size=7)
        plt.title(f"Top {top_skills} Reused Skills and Their Repositories")
        plt.axis("off")
        plt.legend()
        graph_path = os.path.join(output_dir, "figure3_skill_repository_graph.png")
        plt.tight_layout()
        plt.savefig(graph_path, dpi=300)
        plt.close()
        interactive_path = os.path.join(output_dir, "interactive_skill_repository_graph.html")
        write_interactive_graph(graph, interactive_path, top_skills)
        print(f"[4/4] Saved figures to {output_dir}")
        print(f"      Interactive graph: {interactive_path}")

        top_skill_rows = skill_reuse.nlargest(10, "occurrence_count")
        top_repo_rows = repo_portfolios.nlargest(10, "distinct_skill_count")
        if report_path:
            report = f"""# Experiment 1 Preliminary Findings: Skill Reuse Concentration
**Course:** CS 520 Final Project  
**Research question:** How concentrated is the reuse of agent skills across repositories?  
**Dataset:** GitSkills sample database (`agent_skills_sample.db`)  

## Summary
We aggregate exact `file_sha` matches as the same skill content and count both file occurrences and distinct repositories. The sample contains **{total_occurrences:,} occurrences**, **{len(skill_reuse):,} distinct skill contents**, and **{len(repo_portfolios):,} repositories**. **{len(reused_skills):,} skills ({len(reused_skills) / len(skill_reuse):.1%})** occur in more than one repository; those reused skills account for **{reused_occurrences:,} occurrences ({reused_occurrences / total_occurrences:.1%})**.

## Concentration Metrics
| Distribution | Gini | HHI | Top 1 | Top 5 | Top 10 | Skills/repos for 80% |
|---|---:|---:|---:|---:|---:|---:|
| Occurrences per skill | {skill_metrics['gini']:.3f} | {skill_metrics['hhi']:.3f} | {skill_metrics['top_1_share']:.1%} | {skill_metrics['top_5_share']:.1%} | {skill_metrics['top_10_share']:.1%} | {int(skill_metrics['top_80_count']):,} ({skill_metrics['top_80_percent']:.1%}) |
| Distinct skills per repository | {repo_metrics['gini']:.3f} | {repo_metrics['hhi']:.3f} | {repo_metrics['top_1_share']:.1%} | {repo_metrics['top_5_share']:.1%} | {repo_metrics['top_10_share']:.1%} | {int(repo_metrics['top_80_count']):,} ({repo_metrics['top_80_percent']:.1%}) |

HHI is the sum of squared shares and ranges from near zero to one; higher values indicate concentration. Occurrence counts, Lorenz curves, and the top-skill repository graph are saved as `figure1_occurrences_per_skill.png`, `figure2_lorenz_curves.png`, and `figure3_skill_repository_graph.png`. An interactive searchable and zoomable version is saved as `interactive_skill_repository_graph.html`.

## Most Reused Skill Contents
| SHA-1 prefix | Occurrences | Repositories |
|---|---:|---:|
"""
            for _, row in top_skill_rows.iterrows():
                report += f"| `{row['file_sha'][:12]}` | {int(row['occurrence_count']):,} | {int(row['repo_count']):,} |\n"
            report += "\n## Repositories with the Most Distinct Skills\n| Repository | Skill contents | Occurrences |\n|---|---:|---:|\n"
            for _, row in top_repo_rows.iterrows():
                report += f"| `{row['repo_full_name']}` | {int(row['distinct_skill_count']):,} | {int(row['occurrence_count']):,} |\n"
            with open(report_path, "w", encoding="utf-8") as report_file:
                report_file.write(report)

        elapsed = time.time() - start_time
        print(f"Experiment 1 completed in {elapsed:.2f} seconds.")
        return {"skill_reuse": skill_reuse, "repo_portfolios": repo_portfolios, "skill_metrics": skill_metrics, "repo_metrics": repo_metrics}
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Experiment 1: Skill reuse concentration")
    parser.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "experiments", "figures"))
    parser.add_argument("--no-report", action="store_true", help="Skip writing the markdown report")
    parser.add_argument("--top-skills", type=int, default=20, help="Number of highly reused skills shown in the graph")
    args = parser.parse_args()
    report_file = None if args.no_report else os.path.join(PROJECT_ROOT, "reports", "experiment_1_preliminary_findings.md")
    run_experiment_1(output_dir=args.output_dir, report_path=report_file, top_skills=args.top_skills)