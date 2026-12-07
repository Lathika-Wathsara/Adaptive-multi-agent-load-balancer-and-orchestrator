# Adaptive Multi-Agent Load Balancer and Orchestrator — Research Paper Reviewer

A multi-agent system that checks research papers for errors, built on Microsoft AutoGen. A coordinator splits a paper into small checking tasks, a router decides which local LLM runs each task, and a shared serving pool controls when each task is allowed to run.

## How it works

```
PDF papers → PyMuPDF parser → Paper JSON
                                  │
         Model router ◄──► Coordinator ──► Reviewer
                                  │
              ┌───────────────────┼───────────────────┐
         Math checker     Figure/table checker   Reference checker
              └─────────┬─────────┘                    │
              Model pool (Ollama)               Scholarly lookup
```

1. **Parsing.** Each PDF is processed with PyMuPDF. It extracts the text, numbered equations, figures, tables, and references, and stores them as structured JSON. Parsing is separate from inference, so the same JSON can be reused across routing experiments.
2. **Coordinator.** The coordinator creates one task per equation, per figure or table, and per reference. For each task that needs an LLM, it asks the router which model to use.
3. **Checking agents.** Three specialized agents run the tasks (details below).
4. **Reviewer.** The reviewer collects all returned assessments into one report. Incomplete or uncertain results are kept as such. They are never treated as evidence that a paper has no errors.

## The three checking agents

| Agent | Input | What it does | Uses an LLM? |
|---|---|---|---|
| **Math checker** | One numbered equation, its surrounding text, and earlier symbol definitions | Looks for sign or missing-term errors, index or dimension inconsistencies, notation that conflicts with earlier definitions, and steps that do not follow from the text. Returns the suspected error, an explanation, and a confidence level. | Yes |
| **Figure and table checker** | A figure or table image, its caption, and the text that discusses it | A multimodal model reads the numbers and labels, then compares them with the claims in the text. For example, if the text says 95% accuracy but the table says 90%, it flags the mismatch and returns both values. | Yes (multimodal) |
| **Reference checker** | One parsed bibliography entry | Looks the entry up in scholarly search services and compares title, authors, year, and venue with the best match. A failed search is recorded as *unresolved*. It is not treated as proof that the reference is fabricated. | No |

An optional novelty and verification step can be added on top of these (see `src/agents/novelty.py` and `src/agents/verifier.py`).

## Routing and serving

- **Router.** The router decides *which* model runs a task. The router is adaptive (LinUCB-based, see `src/orchestrator/linucb.py`), and routing strategies can be compared without changing the agents.
- **Shared serving pool.** The pool decides *when* a task can start. Models are served through Ollama. Let $a_m(t)$ be the number of active calls for model $m$ at time $t$, and let $\mathcal{M}$ be the set of available models. The pool enforces

$$
a_m(t) \le 1, \qquad \sum_{m \in \mathcal{M}} a_m(t) \le K,
$$

where $K = 2$ is the global concurrency limit. Requests wait in the pool when their model or a global slot is busy.

## AutoGen's role

AutoGen provides the agent messaging and asynchronous execution: agents are `RoutedAgent` classes in a `SingleThreadedAgentRuntime` and communicate with `send_message()`. Model selection and the compute budget are handled by the custom router and serving pool in this repo.

## Repository layout

| Path | Contents |
|---|---|
| `src/ingest/` | PDF parsing and feature extraction |
| `src/agents/` | Math, vision, reference, novelty, and verifier agents, plus the review adapter |
| `src/orchestrator/` | Coordinator, planner, router, LinUCB policy, AutoGen executor, experiment runner |
| `src/serving/` | Shared model-serving pool and Ollama client |
| `src/tools/` | Helpers (SymPy check, scholarly search, figure and equation image handling) |
| `src/eval/` | Metrics and planted-error scoring |
| `configs/`, `experiments/`, `scripts/` | Configuration, experiment definitions, helper scripts |
| `tests/` | Tests |

## Setup

```bash
pip install -r requirements.txt -r requirements-orchestration.txt
cp .env.example .env   # add your API keys
# TODO: add run commands for the paper workflow and experiment runner
```