# File: scripts/quality_check.py
# Created: 2026-11-30
# Created by: Lathika
# Purpose: Compare each checker model on planted errors and clean twins, with timings.
#
# Usage: python3 scripts/quality_check.py [--agents math_checker figure_checker] [--runs 1]

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import math_check, vision_check  # noqa: E402
from src.agents.math_checker import check_math  # noqa: E402
from src.agents.vision_checker import check_vision  # noqa: E402
from src.serving.agent_client import AgentClient  # noqa: E402
from src.serving.client import LLMClient  # noqa: E402
from src.serving.pool import ModelPool  # noqa: E402
from src.tools.embedder import OLLAMA_URL  # noqa: E402

OUT = Path("/data/results/quality/quality.jsonl")
MODELS = {"math_checker": ["deepseek-r1:7b", "qwen3:14b"],
          "figure_checker": ["gemma3:4b", "qwen2.5vl:7b"]}
CHECKS = {"math_checker": (math_check, check_math),
          "figure_checker": (vision_check, check_vision)}


def flagged(agent, findings, changed=None):
    """Did the checker report an error?

    Planted paper: on the planted item (equation 2, or the changed number).
    Clean paper (math: changed is None): any confirmed or unverified error.
    """
    if agent == "math_checker":
        if changed:
            return any(f.evidence.startswith("Equation (2):") for f in findings)
        return any(f.type == "math_error" for f in findings)
    wrong = [f for f in findings if f.type.endswith("_mismatch")]
    if changed:
        return any(f"the text says {changed}" in f.evidence for f in wrong)
    return bool(wrong)


async def run_case(agent, model, number, planted):
    module, check = CHECKS[agent]
    if agent == "math_checker":
        paper = module.make_paper(number, flipped=planted)
        changed = "2" if planted else None
    else:
        paper, changed = module.make_paper(number, flawed=planted)
    pool = ModelPool({model: 1}, max_concurrent_total=1,
                     client=LLMClient(use_mock=False, ollama_url=OLLAMA_URL))
    client = AgentClient(pool, allowed_models=[model])
    start = time.perf_counter()
    result = await check(paper, client, model=model)
    metrics = client.metrics()
    return {"agent": agent, "model": model, "case": number, "planted": planted,
            "flagged": flagged(agent, result.findings, changed),
            "seconds": time.perf_counter() - start,
            "model_latency_seconds": metrics["model_latency_seconds"],
            "tokens_in": metrics["tokens_in"], "tokens_out": metrics["tokens_out"],
            "failed_calls": metrics["calls_attempted"] - metrics["calls_completed"],
            "result": result.model_dump()}


def summary(rows):
    """One line per model: planted found, clean flagged, mean seconds per paper."""
    lines = []
    for agent, model in sorted({(r["agent"], r["model"]) for r in rows}):
        mine = [r for r in rows if (r["agent"], r["model"]) == (agent, model)]
        planted = [r for r in mine if r["planted"]]
        clean = [r for r in mine if not r["planted"]]
        lines.append(f"{agent:15s} {model:15s} found {sum(r['flagged'] for r in planted)}/{len(planted)}"
                     f"  false alarms {sum(r['flagged'] for r in clean)}/{len(clean)}"
                     f"  mean {sum(r['seconds'] for r in mine) / len(mine):.1f} s"
                     f"  failed calls {sum(r['failed_calls'] for r in mine)}")
    return "\n".join(lines)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", nargs="*", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows, stamp = [], time.strftime("%Y-%m-%dT%H:%M:%S")
    for run in range(1, args.runs + 1):
        for agent in args.agents:
            for model in MODELS[agent]:
                for number in range(1, len(CHECKS[agent][0].CASES) + 1):
                    for planted in (True, False):
                        row = await run_case(agent, model, number, planted)
                        row.update(run=run, started=stamp)
                        rows.append(row)
                        with args.out.open("a", encoding="utf-8") as file:
                            file.write(json.dumps(row, ensure_ascii=False) + "\n")
                        print(f"{agent} {model} case {number} planted={planted} "
                              f"flagged={row['flagged']} {row['seconds']:.1f} s", flush=True)
    print("\n" + summary(rows), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
