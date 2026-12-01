# File: scripts/score_flaws.py
# Created: 2026-11-30
# Created by: Lathika
# Purpose: Score logged math and figure checks against the planted errors, after the runs.
#
# Usage: python3 scripts/score_flaws.py <answer_key.json> <results folder> [--out <folder>]
# The answer key is read only here. It is never given to an agent or a model.

import argparse
import json
import re
from pathlib import Path


def planted_errors(key):
    """(paper, kind, item) -> numbers that only the planted text contains."""
    errors = {}
    for paper in key:
        for error in paper["errors"]:
            if error["type"] == "math_error":
                item = re.search(r"\((\w+)\)", error["location"]).group(1)
                errors[(paper["paper_id"], "math", item)] = set()
            elif error["type"] in ("figure_mismatch", "table_mismatch"):
                found = re.search(r"(Fig|Table)\.?\w*\s*(\d+)", error["location"])
                item = f"{'Figure' if found[1] == 'Fig' else 'Table'} {found[2]}"
                numbers = [set(re.findall(r"\d+(?:\.\d+)?", error[name]))
                           for name in ("planted_text", "correct_text")]
                errors[(paper["paper_id"], "vision", item)] = numbers[0] - numbers[1]
    return errors


def normalise(row):
    """Read a task row of either runner."""
    if "task_type" in row:
        findings = (row.get("agent_result") or {}).get("findings", [])
        return (row["paper_id"], row["task_type"], str(row["item_id"]),
                (row.get("decision") or {}).get("model"), row["status"], findings)
    kind = "math" if row["agent"] == "math_checker" else "vision"
    item = (row["item"].get("numbers") or row["item"].get("ids"))[0]
    return (row["paper_id"], kind, str(item), row["model"], row["status"],
            row.get("findings") or [])


def outcome(kind, status, findings, numbers):
    """found/missed for a planted item, false_alarm/passed for a clean one, or no_answer.

    numbers is None for a clean item. A figure or table error counts as found only when
    a mismatch finding quotes the planted number.
    """
    wrong = [f for f in findings
             if (f["type"] == "math_error" if kind == "math" else f["type"].endswith("_mismatch"))]
    if numbers is not None and numbers:
        wrong_planted = [f for f in wrong
                         if any(re.search(rf"(?<![\d.]){re.escape(n)}(?!\.?\d)",
                                          f["evidence"].split(", the ")[0]) for n in numbers)]
    else:
        wrong_planted = wrong
    if numbers is None:
        if wrong:
            return "false_alarm"
        return "passed" if status == "completed" else "no_answer"
    if wrong_planted:
        return "found"
    return "missed" if status == "completed" else "no_answer"


def score(rows, errors):
    """Counts per (task type, model)."""
    table = {}
    for row in rows:
        paper, kind, item, model, status, findings = normalise(row)
        if model is None:
            continue
        numbers = errors.get((paper, kind, item))
        entry = table.setdefault((kind, model), dict.fromkeys(
            ("found", "missed", "planted_no_answer", "false_alarm", "passed",
             "clean_no_answer"), 0))
        result = outcome(kind, status, findings, numbers)
        if result == "no_answer":
            result = ("clean" if numbers is None else "planted") + "_no_answer"
        entry[result] += 1
    return table


def markdown(table, unchecked):
    lines = ["| Task | Model | Planted: found | missed | no answer "
             "| Clean: false alarm | passed | no answer |", "|---" * 8 + "|"]
    for (kind, model), e in sorted(table.items()):
        lines.append(f"| {kind} | {model} | {e['found']} | {e['missed']} | "
                     f"{e['planted_no_answer']} | {e['false_alarm']} | {e['passed']} | "
                     f"{e['clean_no_answer']} |")
    lines.append("\nCounts are checks, so repeated runs count the same item again.")
    if unchecked:
        lines.append("Planted errors never selected for checking: "
                     + ", ".join(f"{p} {i}" for p, _, i in unchecked))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("key", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    errors = planted_errors(json.loads(args.key.read_text()))
    rows = [json.loads(line) for path in sorted(args.results.rglob("tasks.jsonl"))
            for line in path.read_text().splitlines()]
    seen = {normalise(r)[:3] for r in rows}
    papers = {s[0] for s in seen}
    unchecked = sorted(k for k in errors if k[0] in papers and k not in seen)
    text = markdown(score(rows, errors), unchecked)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "quality_on_benchmark.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
