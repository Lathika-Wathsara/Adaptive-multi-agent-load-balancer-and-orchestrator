# Filename: src/orchestrator/autogen_executor.py
# Created: 2026-11-30
# Created by: Thulashan
# Purpose: Execute a selected specialist through Microsoft's AutoGen
#          Core runtime, with cancellation propagated to model calls.

import asyncio
from dataclasses import dataclass
from typing import Awaitable, Callable

from autogen_core import (
    AgentId,
    CancellationToken,
    MessageContext,
    RoutedAgent,
    SingleThreadedAgentRuntime,
    message_handler,
)

from src.common.schemas import AgentResult


@dataclass
class ExecuteCheck:
    """Request execution of the already selected specialist task."""
    pass


class SpecialistAgent(RoutedAgent):
    def __init__(self, callback: Callable[[], Awaitable[AgentResult]]):
        super().__init__("Execute a routed equation or figure check.")
        self.callback = callback
        self.used = False

    @message_handler
    async def execute_check(
        self,
        message: ExecuteCheck,
        ctx: MessageContext,
    ) -> AgentResult:
        if self.used:
            raise RuntimeError("This specialist task has already executed.")
        self.used = True

        work = asyncio.create_task(self.callback())
        ctx.cancellation_token.link_future(work)
        return await work


async def run_autogen(callback):
    """Dispatch one task through Microsoft's agent runtime.

    The callback uses the selected model through our existing shared pool.
    No extra model request is needed for dispatch.
    """
    runtime = SingleThreadedAgentRuntime()
    cancellation = CancellationToken()

    await SpecialistAgent.register(
        runtime,
        "specialist",
        lambda: SpecialistAgent(callback),
    )
    runtime.start()

    try:
        result = await runtime.send_message(
            ExecuteCheck(),
            recipient=AgentId("specialist", "default"),
            cancellation_token=cancellation,
        )
        if not isinstance(result, AgentResult):
            raise TypeError("Specialist returned an unexpected result.")
        return result
    finally:
        cancellation.cancel()
        try:
            await runtime.stop_when_idle()
        finally:
            await runtime.close()