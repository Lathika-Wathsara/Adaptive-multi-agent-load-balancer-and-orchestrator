# Filename: src/orchestrator/demo_extensions.py
# Created: 2026-12-01
# Created by: Thulashan
# Purpose: Optional novelty and Microsoft AutoGen verification stages for
#          the coordinated demo, isolated from routing benchmarks and budgets.

import asyncio
import copy
import json
import math
import multiprocessing
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from autogen_core import MessageContext, RoutedAgent, message_handler
from src.common.schemas import AgentResult, ModelResponse
from src.orchestrator.experiment_runner import LoggedTaskClient, LoggedBackend, ACTIVE_CALL

EMBED_MODEL = "nomic-embed-text"
NOVELTY_MODELS = ("qwen3:4b-instruct", "qwen3:14b", EMBED_MODEL)


class DemoLoggedBackend(LoggedBackend):
    async def call_model(self, model, messages, images=None):
        response = await super().call_model(model, messages, images)
        record = ACTIVE_CALL.get()
        if record.get("embedding_input_tokens_known") is False:
            record["tokens_in"] = None
        return response


class MultiModelClient:
    """Keep a shared per-stage call ledger while allowing explicitly named models."""
    def __init__(self, state, phase, task_id, allowed):
        self.state, self.phase, self.task_id = state, phase, task_id
        self.allowed = frozenset(allowed)
        self.calls = []

    async def call_model(self, model, messages, images=None):
        if model not in self.allowed:
            raise ValueError(f"Model {model!r} is not allowed for {self.phase}.")
        client = LoggedTaskClient(self.state.pool, model, {
            "run_id": self.state.run_id, "paper_id": self.state.paper.id,
            "task_id": self.task_id, "task_type": self.phase,
            "cost_scope": "demo_extension", "operation": "embed" if model == EMBED_MODEL else "chat",
        }, self.state.call_log)
        client.calls = self.calls  # unique call indexes across all stage models
        return await client.call_model(model, messages, images)

    def metrics(self):
        return {
            "calls_attempted": len(self.calls),
            "calls_completed": sum(c["status"] == "completed" for c in self.calls),
            "service_seconds": sum(c["service_seconds"] for c in self.calls),
            "queue_seconds": sum(c["queue_seconds"] or 0 for c in self.calls),
        }


class EmbeddingBackend:
    """Handle embedding requests AFTER the existing pool grants capacity.

    The internal message carries an embedding payload, not a chat prompt.
    No embedding request goes directly from the novelty child to Ollama.
    """
    def __init__(self, chat_backend, url):
        self.chat_backend, self.url = chat_backend, url.rstrip("/")

    async def call_model(self, model, messages, images=None):
        if model != EMBED_MODEL:
            return await self.chat_backend.call_model(model, messages, images)
        import httpx
        request = json.loads(messages[0]["content"])
        prefix = "search_query: " if request["kind"] == "query" else "search_document: "
        started = time.monotonic()
        async with httpx.AsyncClient(timeout=120) as http:
            response = await http.post(self.url + "/api/embed", json={
                "model": EMBED_MODEL, "input": [prefix + t for t in request["texts"]],
            })
            response.raise_for_status()
            data = response.json()
        vectors = data["embeddings"]
        if len(vectors) != len(request["texts"]):
            raise ValueError("Embedding response has the wrong number of vectors.")
        # ModelResponse requires integer token counts. Preserve unknown input
        # counts in the actual call ledger rather than inventing a measured zero.
        from src.orchestrator.experiment_runner import ACTIVE_CALL
        ACTIVE_CALL.get()["embedding_input_tokens_known"] = "prompt_eval_count" in data
        return ModelResponse(text=json.dumps(vectors), model_name=EMBED_MODEL,
                             latency=time.monotonic() - started,
                             tokens_in=data.get("prompt_eval_count", 0), tokens_out=0)


class _WorkerClient:
    def __init__(self, connection):
        self.connection = connection
        self.lock = threading.Lock()

    def exchange(self, request):
        # Novelty may call embeddings from a worker thread. Serialize IPC.
        with self.lock:
            self.connection.send(request)
            response = self.connection.recv()
        if "error" in response:
            raise RuntimeError(response["error"])
        return ModelResponse.model_validate(response["response"])

    async def call_model(self, model, messages, images=None):
        return await asyncio.to_thread(self.exchange, {
            "op": "call", "model": model, "messages": messages, "images": images,
        })

    def embed(self, texts, kind="document"):
        response = self.exchange({"op": "call", "model": EMBED_MODEL,
            "messages": [{"role": "user", "content": json.dumps({"texts": texts, "kind": kind})}],
            "images": None})
        return json.loads(response.text)


def _novelty_worker(connection, paper_json, paper_year, cache_dir):
    try:
        from src.agents.review_adapter import ReviewAdapter
        from src.ingest.models import ParsedPaper, from_json
        from src.tools import scholar
        scholar.CACHE_DIR = Path(cache_dir)
        client = _WorkerClient(connection)
        result = asyncio.run(ReviewAdapter(embed=client.embed).execute(
            paper=from_json(ParsedPaper, paper_json), agent="novelty", model=None,
            client=client, paper_year=paper_year,
        ))
        connection.send({"op": "done", "result": result.model_dump()})
    except Exception as error:
        connection.send({"op": "error", "error": f"{type(error).__name__}: {error}"})
    finally:
        connection.close()


async def novelty_isolated(paper, client, paper_year, cache_dir):
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_novelty_worker,
        args=(child, paper.model_dump_json(), paper_year, str(cache_dir)), daemon=True)
    process.start()
    child.close()
    try:
        while True:
            while not parent.poll():
                if not process.is_alive():
                    raise RuntimeError("Novelty worker exited without a result.")
                await asyncio.sleep(0.02)
            message = parent.recv()
            if message["op"] == "done":
                return AgentResult.model_validate(message["result"])
            if message["op"] == "error":
                raise RuntimeError(message["error"])
            if message["op"] != "call":
                raise RuntimeError("Unexpected novelty worker message.")
            try:
                response = await client.call_model(message["model"], message["messages"], message.get("images"))
                parent.send({"response": response.model_dump()})
            except Exception as error:
                parent.send({"error": f"{type(error).__name__}: {error}"})
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
        process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join(timeout=1)
        process.close()


@dataclass
class ExtendReview:
    results: list


class ExtensionAgent(RoutedAgent):
    def __init__(self, state, phase):
        super().__init__(f"Run the optional {phase} demo stage.")
        self.state, self.phase = state, phase

    @message_handler
    async def extend(self, message: ExtendReview, ctx: MessageContext) -> list:
        self.state.event("received", "coordinator", self.phase)
        return await self.state.linked(
            self.state.extensions.run_phase(self.state, self.phase, message.results), ctx)


class DemoExtensions:
    def __init__(self, *, novelty=False, verify=False, paper_year=None,
                 timeout=300, url="http://127.0.0.1:11500", cache_dir=None,
                 pdf_path=None, crop_dir=None, novelty_check=None, verifier=None):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Extension timeout must be finite and positive.")
        if novelty and (isinstance(paper_year, bool) or not isinstance(paper_year, int)
                        or not 1000 <= paper_year <= 9999):
            raise ValueError("Novelty requires an explicit four-digit --paper-year.")
        if novelty and cache_dir is None:
            raise ValueError("Novelty requires a cache directory inside your output folder.")
        self.novelty, self.verify, self.paper_year = novelty, verify, paper_year
        self.timeout, self.url = timeout, url
        self.cache_dir, self.pdf_path, self.crop_dir = cache_dir, pdf_path, crop_dir
        self.novelty_check = novelty_check or novelty_isolated
        self.verifier = verifier
        self.clients = {"novelty": [], "verification": []}
        self.stage_status = {phase: "not_started" for phase in self.phases}
        self.completed_rows = None

    @property
    def phases(self):
        return (["verification"] if self.verify else []) + (["novelty"] if self.novelty else [])

    @property
    def extra_models(self):
        return NOVELTY_MODELS if self.novelty else ()

    def logged_backend(self, backend):
        return DemoLoggedBackend(EmbeddingBackend(backend, self.url) if self.novelty else backend)

    def report(self):
        metrics = {}
        for phase, clients in self.clients.items():
            calls = [call for client in clients for call in client.calls]
            metrics[phase] = {
                "calls_attempted": len(calls),
                "calls_completed": sum(c["status"] == "completed" for c in calls),
                "service_seconds": sum(c["service_seconds"] for c in calls),
                "queue_seconds": sum(c["queue_seconds"] or 0 for c in calls),
            }
        return {"novelty_enabled": self.novelty, "verification_enabled": self.verify,
                "paper_year": self.paper_year, "statuses": self.stage_status,
                "metrics": metrics, "budget_scope": "outside_specialist_routing_budget",
                "verifier_runtime_scope": "Microsoft AutoGen runtime per attempted debate" if self.verify else "disabled"}

    async def run_phase(self, state, phase, results):
        rows = copy.deepcopy(results)
        self.completed_rows = rows
        self.stage_status[phase] = "running"
        if phase == "novelty":
            task_id = f"{state.paper.id}:novelty"
            row = {"task_id": task_id, "kind": "novelty", "item_id": "paper_claims", "status": "running",
                   "decision": {"model": None, "status": "fixed_models", "models": list(NOVELTY_MODELS)}}
            rows.append(row)
            client = MultiModelClient(state, phase, task_id, NOVELTY_MODELS)
            self.clients[phase].append(client)
            started = time.monotonic()
            try:
                result = await asyncio.wait_for(self.novelty_check(
                    state.paper, client, self.paper_year, self.cache_dir), self.timeout)
                row["agent_result"] = result.model_dump()
                records = json.loads(result.raw_output)
                row["status"] = "completed" if (
                    isinstance(records, list) and bool(records)
                    and all(isinstance(r, dict) and r.get("verdict") in
                            ("novel", "partly_known", "already_known") and r.get("decision") == "final"
                            for r in records) and not result.needs_human
                ) else "incomplete"
                if any(c["status"] != "completed" for c in client.calls):
                    row["status"] = "incomplete"
            except asyncio.CancelledError:
                row["status"] = "cancelled"
                raise
            except asyncio.TimeoutError:
                row.update(status="timeout", error_message="Novelty stage exceeded its deadline.")
            except Exception as error:
                row.update(status="failed", error_message=f"{type(error).__name__}: {error}")
            finally:
                row.update(client.metrics(), elapsed_seconds=time.monotonic() - started)
                self.stage_status[phase] = row["status"]
                state.event("result", phase, "coordinator", status=row["status"])
            return rows

        from src.agents.verifier import verify_findings, is_uncertain, VERIFIER_MODELS, COPY_MODEL
        verify = self.verifier or verify_findings
        stage_ok = True
        for row in rows:
            if row["kind"] not in ("math", "vision"):
                continue
            if "agent_result" not in row:
                row["verification_status"] = "not_applicable"
                continue
            original = AgentResult.model_validate(row["agent_result"])
            uncertain = [i for i, f in enumerate(original.findings) if is_uncertain(f)]
            if not uncertain:
                row.update(verification_status="no_uncertain_findings", verification=[])
                continue
            agent = "math_checker" if row["kind"] == "math" else "figure_checker"
            model = row["decision"]["model"]
            allowed = {model, VERIFIER_MODELS[agent], COPY_MODEL}
            client = MultiModelClient(state, phase, row["task_id"], allowed)
            self.clients[phase].append(client)
            row.update(verification_status="running", verification=[])
            started = time.monotonic()
            async def collect():
                # One call per uncertain finding retains completed records if a
                # later finding times out. Remap to the original finding index.
                for index in uncertain:
                    one = AgentResult(findings=[original.findings[index].model_copy(deep=True)],
                                      needs_human=original.needs_human, raw_output=original.raw_output)
                    records = await verify(paper=state.paper, agent=agent, result=one,
                        client=client, checker_model=model, enabled=True,
                        image_root=state.image_root or Path("/workspace"),
                        pdf_path=self.pdf_path, crop_dir=self.crop_dir)
                    if not isinstance(records, list) or len(records) != 1:
                        raise ValueError("Expected one verifier record per uncertain finding.")
                    row["verification"].append({**records[0], "finding_index": index})
            try:
                await asyncio.wait_for(collect(), self.timeout)
                row["verification_status"] = "completed" if (
                    all(r["verdict"] in ("confirmed", "rejected") for r in row["verification"])
                    and all(c["status"] == "completed" for c in client.calls)
                ) else "incomplete"
            except asyncio.CancelledError:
                row["verification_status"] = "cancelled"
                raise
            except asyncio.TimeoutError:
                row.update(verification_status="timeout", verification_error="Verification deadline exceeded.")
            except Exception as error:
                row.update(verification_status="failed", verification_error=f"{type(error).__name__}: {error}")
            finally:
                seen = {r["finding_index"] for r in row["verification"]}
                for index in uncertain:
                    if index not in seen:
                        row["verification"].append({"finding_index": index,
                            "type": original.findings[index].type, "confidence": original.findings[index].confidence,
                            "verdict": "not_verified", "reason": row.get("verification_error", "Verification cancelled."),
                            "checker_model": model, "verifier_model": VERIFIER_MODELS[agent],
                            "same_model": model == VERIFIER_MODELS[agent], "debated": False, "rechecked": False})
                row["verification_metrics"] = client.metrics()
                row["verification_seconds"] = time.monotonic() - started
                if row["verification_status"] != "completed":
                    stage_ok = False
                self.stage_status[phase] = "completed" if stage_ok else "incomplete"
                state.event("result", phase, "coordinator", task_id=row["task_id"], status=row["verification_status"])
        self.stage_status[phase] = "completed" if stage_ok else "incomplete"
        return rows
