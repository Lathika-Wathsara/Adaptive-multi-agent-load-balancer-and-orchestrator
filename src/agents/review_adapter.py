# File: src/agents/review_adapter.py
# Created: 2026-11-30
# Created by: Lathika
# Purpose: Add the reference and novelty checkers to the real agent adapter.

import asyncio
import json

from src.agents import novelty, ref_verifier
from src.orchestrator.real_agent_adapter import RealAgentAdapter
from src.tools import scholar

SEARCH_AGENTS = ("ref_verifier", "novelty")     # fixed or no models, so nothing to route


def track(sources, failed, answered):
    """The same search sources, noting each lookup as failed or answered (source name)."""
    def wrap(name, search):
        def run(query, **options):
            try:
                found = search(query, **options)
            except scholar.ScholarError:
                failed.append(name)
                raise
            answered.append(name)
            return found
        return run

    return [(name, wrap(name, search)) for name, search in sources]


def check_references(references, sources):
    """A reference is not called fake if one of its lookups failed."""
    checks = []
    for ref in references:
        failed = []
        check = ref_verifier.verify_reference(ref, sources=track(sources, failed, []))
        if failed and check["status"] == "not_found":
            check.update(status="unchecked", reason="lookup failed: " + ", ".join(failed))
        checks.append(check)
    return ref_verifier.to_agent_result(checks)


def apply_coverage(result, failed, answered):
    """Mark novelty verdicts that were reached while paper searches were failing.

    No lookup answered: every claim is unchecked. Some failed: a "novel" claim goes to
    a human, because the earlier work may be in the source that did not answer.
    """
    if not failed:
        return result
    records = json.loads(result.raw_output)
    counts = {name: failed.count(name) for name in sorted(set(failed))}
    for record in records:
        record["search_failures"] = counts
        if not answered:
            record.update(verdict="unchecked", decision="final", confidence=0.0,
                          reason="all paper searches failed", evidence=[])
        elif record["verdict"] == "novel" and record["decision"] == "final":
            record.update(decision="human", best_matches=record["evidence"],
                          doubts=f"Searched with reduced coverage, failed lookups: {counts}")
    marked = novelty.to_agent_result(records)
    marked.needs_human = marked.needs_human or not answered
    return marked


class ReviewAdapter(RealAgentAdapter):
    """Math and figure checks as before, plus "ref_verifier" and "novelty".

    Pass model=None for the two added agents: the reference check uses no model and
    the novelty checker has fixed models (novelty.CLAIM_MODEL and COMPARE_MODEL),
    which the client must allow.
    """

    def __init__(self, max_equations=3, max_items=2, ref_sources=None,
                 novelty_sources=None, embed=None):
        super().__init__(max_equations=max_equations, max_items=max_items)
        self.ref_sources = ref_sources
        self.novelty_sources = novelty_sources
        self.embed = embed

    async def execute(self, paper, agent, model, client, paper_year=None, **options):
        if agent not in SEARCH_AGENTS:
            return await super().execute(paper, agent, model, client, **options)
        if model is not None:
            raise ValueError(f"{agent!r} takes model=None.")

        if agent == "ref_verifier":
            sources = scholar.SOURCES if self.ref_sources is None else self.ref_sources
            return await asyncio.to_thread(check_references, paper.references, sources)

        sources = (novelty.default_sources(paper_year) if self.novelty_sources is None
                   else self.novelty_sources)
        failed, answered = [], []
        result = await novelty.check_novelty(
            paper, client, sources=track(sources, failed, answered), embed=self.embed,
            paper_year=paper_year)
        return apply_coverage(result, failed, answered)
