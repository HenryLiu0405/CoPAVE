"""Cross-check the published CSVs without models, logs, or simulator access."""

import csv
from pathlib import Path


def read_results(name):
    path = Path(__file__).resolve().parents[1] / "results" / name
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_summary_matches_per_task_counts():
    tasks = read_results("per_task.csv")
    summary = read_results("summary.csv")
    metadata = {"task_order", "suite", "task_id", "perturbation_variant", "episodes"}
    methods = {row["method"] for row in summary}
    assert len(methods) == len(summary)
    assert methods == set(tasks[0]) - metadata
    assert len({(t["suite"], t["task_id"], t["perturbation_variant"]) for t in tasks}) == len(tasks)
    groups = {
        "environment": [t for t in tasks if t["perturbation_variant"] == "use_environment"],
        "position": [t for t in tasks if t["perturbation_variant"] == "use_swap"],
        "overall": tasks,
    }
    assert len(groups["environment"]) == len(groups["position"]) == 10
    assert len(tasks) == 20 and all(int(t["episodes"]) == 2 for t in tasks)
    for row in summary:
        method = row["method"]
        assert all(0 <= int(t[method]) <= int(t["episodes"]) for t in tasks)
        for group, selected in groups.items():
            episodes = sum(int(t["episodes"]) for t in selected)
            successes = sum(int(t[method]) for t in selected)
            assert int(row[f"{group}_episodes"]) == episodes
            assert int(row[f"{group}_successes"]) == successes
            assert float(row[f"{group}_success_rate"]) == successes / episodes


def test_slow_loop_matrix_counts_only_post_update_episodes():
    tasks = read_results("per_task.csv")
    matrix = read_results("slow_loop_matrix.csv")
    assert len(matrix) == len(tasks) + 1
    evaluated = 0
    for stage, row in enumerate(matrix):
        assert int(row["stage"]) == stage
        for order, task in enumerate(tasks, start=1):
            assert int(task["task_order"]) == order
            cell = row[f"task_{order:02d}"]
            if stage and order > stage:
                assert cell == ""
                continue
            episodes = int(task["episodes"])
            successes = float(cell) * episodes
            assert successes in range(episodes + 1)
            if stage == 0:
                assert successes == int(task["v44"])
                continue
            evaluated += episodes
            if stage == len(tasks):
                assert successes == int(task["slow_loop_alpha_0_8"])
    assert evaluated == 420
