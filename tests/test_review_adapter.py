# File: tests/test_review_adapter.py
# Created: 2026-11-30
# Created by: Lathika
# Purpose: Tests for src/agents/review_adapter.py with fake models and sources.

import asyncio
import json

import pytest

from src.agents.review_adapter import ReviewAdapter
from src.common.schemas import ModelResponse, PaperDoc
from src.tools import scholar

TITLE = "Delay phase precoding for wideband terahertz massive arrays"
REF = f'[1] A. Smith, "{TITLE}," IEEE Trans., 2020.'
PAPER = PaperDoc(id="p", title="A new beamformer",
                 sections={"Abstract": "We propose a new beamformer."}, references=[REF])
FOUND = {"title": TITLE, "authors": ["Smith"], "year": 2020, "doi": "",
         "url": "http://x", "abstract": "This paper studies delay phase precoding " * 3,
         "source": "fake"}


def works(query, limit=5):
    return [FOUND]


def empty(query, limit=5):
    return []


def down(query, limit=5):
    raise scholar.ScholarError("down")


class FakeClient:
    """Answers the claim prompt with one claim and every comparison with "novel"."""

    def __init__(self):
        self.models = []

    async def call_model(self, model, messages, images=None):
        self.models.append(model)
        if "novelty claims" in messages[-1]["content"]:
            text = {"claims": [{"claim": "We propose a new beamformer.", "query": "beamformer"}]}
        else:
            text = {"verdict": "novel", "closest": [1], "reason": "different",
                    "confidence": 0.9, "supports": False, "search_next": []}
        return ModelResponse(text=json.dumps(text), model_name=model, latency=0.1)


def embed(texts, kind="document"):
    return [[1.0, 0.0] for _ in texts]


def run(agent, sources, model=None):
    adapter = ReviewAdapter(ref_sources=sources, novelty_sources=sources, embed=embed)
    client = FakeClient()
    result = asyncio.run(adapter.execute(PAPER, agent, model, client, paper_year=2025))
    return result, client


@pytest.mark.parametrize("sources, status", [
    ([("a", works)], "exists"),
    ([("a", empty)], "not_found"),
    ([("a", empty), ("b", down)], "unchecked"),
    ([("a", down), ("b", works)], "exists"),
])
def test_reference_status(sources, status):
    result, client = run("ref_verifier", sources)
    assert json.loads(result.raw_output)[0]["status"] == status
    assert bool(result.findings) == (status == "not_found")
    assert client.models == []


@pytest.mark.parametrize("sources, verdict, decision, findings", [
    ([("a", works)], "novel", "final", 0),
    ([("a", works), ("b", down)], "novel", "human", 1),
    ([("a", down)], "unchecked", "final", 0),
])
def test_novelty_coverage(sources, verdict, decision, findings):
    result, _ = run("novelty", sources)
    [record] = json.loads(result.raw_output)
    assert (record["verdict"], record["decision"]) == (verdict, decision)
    assert len(result.findings) == findings
    assert result.needs_human == (len(sources) != 1 or sources[0][1] is down)


@pytest.mark.parametrize("agent", ["ref_verifier", "novelty"])
def test_a_routed_model_is_refused(agent):
    with pytest.raises(ValueError):
        run(agent, [("a", works)], model="qwen3:14b")


def test_other_agents_go_to_the_real_adapter():
    with pytest.raises(NotImplementedError):
        run("methodology", [])
