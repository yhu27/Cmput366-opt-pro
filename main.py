from __future__ import annotations
import csv
import os
from statistics import mean
from typing import Dict, List
import matplotlib.pyplot as plt
from environment import GridEnvironment
from search import (
    SearchResult,
    run_combined_model_search,
    run_single_model_search,
    run_uniform_search,
)

RESULTS_DIR = "results"


def ensure_results_dir() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
def run_experiments(
    grid_size: int = 20,
    obstacle_density: float = 0.50,
    trials: int = 20,
    max_expansions=200000
) -> Dict[str, List[SearchResult]]:
    results: Dict[str, List[SearchResult]] = {
        "Uniform Search": [],
        "Single Model (Distance)": [],
        "Combined Models": [],
    }
    for trial in range(trials):
        env = GridEnvironment(
            size=grid_size,
            obstacle_density=obstacle_density,
            seed=trial,
        )
        env1 = env.copy()
        env2 = env.copy()
        env3 = env.copy()
        r1 = run_uniform_search(env1, max_expansions=max_expansions)
        r2 = run_single_model_search(env2, max_expansions=max_expansions)
        r3 = run_combined_model_search(env3, max_expansions=max_expansions)
        results[r1.method_name].append(r1)
        results[r2.method_name].append(r2)
        results[r3.method_name].append(r3)
        #           print(f"Trial {trial + 1}/{trials} completed.")
    return results
def summarize_results(results: Dict[str, List[SearchResult]]) -> List[dict]:
    summary: List[dict] = []
    for method, runs in results.items():
        successes = [r for r in runs if r.success]
        row = {
            "Method": method,
            "Nodes Expanded": mean(r.nodes_expanded for r in runs),
            "Runtime (ms)": mean(r.runtime_ms for r in runs),
            "Success Rate": 100.0 * sum(r.success for r in runs) / len(runs),
            "Avg Path Length": mean(len(r.path) for r in successes) if successes else 0.0,
        }
        summary.append(row)
    return summary
def print_summary_table(summary: List[dict]) -> None:
    print("\n Summary ")
    print(
        f"{'Method':30s} {'Nodes Expanded':>16s} {'Runtime (ms)':>14s} "
        f"{'Success Rate':>14s} {'Avg Path Length':>16s}"
    )
    for row in summary:
        print(
            f"{row['Method']:30s} "
            f"{row['Nodes Expanded']:16.2f} "
            f"{row['Runtime (ms)']:14.2f} "
            f"{row['Success Rate']:13.2f}% "
            f"{row['Avg Path Length']:16.2f}"
        )
def save_csv(summary: List[dict], filename: str = "summary.csv") -> None:
    ensure_results_dir()
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Method",
                "Nodes Expanded",
                "Runtime (ms)",
                "Success Rate",
                "Avg Path Length",
            ],
        )
        writer.writeheader()
        writer.writerows(summary)
    print(f"Saved CSV to {path}")
def plot_metric(summary: List[dict], metric: str, filename: str) -> None:
    ensure_results_dir()
    methods = [row["Method"] for row in summary]
    values = [row[metric] for row in summary]
    plt.figure(figsize=(8, 5))
    plt.bar(methods, values)
    plt.ylabel(metric)
    plt.title(metric + " by Method")
    plt.xticks(rotation=15)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"Saved plot to {path}")
def save_example_grid() -> None:
    ensure_results_dir()
    env = GridEnvironment(size=12, obstacle_density=0.20, seed=999)
    result = run_combined_model_search(env)
    output = env.render(path=result.path, visited=result.visited)
    path = os.path.join(RESULTS_DIR, "example_grid.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(output)
    print(f"Saved example grid to {path}")
def main() -> None:
    results = run_experiments(
        grid_size=20,
        obstacle_density=0.20,
        trials=20,
        max_expansions=100000,
    )
    summary = summarize_results(results)
    print_summary_table(summary)
    save_csv(summary, "summary.csv")
    plot_metric(summary, "Nodes Expanded", "nodes_expanded.png")
    plot_metric(summary, "Runtime (ms)", "runtime_ms.png")
    plot_metric(summary, "Success Rate", "success_rate.png")
    save_example_grid()
if __name__ == "__main__":
    main()