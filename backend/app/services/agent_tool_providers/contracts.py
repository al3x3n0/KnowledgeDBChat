"""Provider types shared by catalog extensions and the guarded dispatcher.

Loading an extension can construct a provider before the catalog exists.
Keep these types independent of the registry and its policy checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Iterable, Optional, Protocol


@dataclass(slots=True)
class AgentToolExecutionContext:
    """Execution context for app-side tool providers."""

    mode: str
    db: Any
    service: Any
    user_id: Any = None
    job: Any = None
    state: Optional[Dict[str, Any]] = None
    idempotency_key: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class AgentToolProvider(Protocol):
    @property
    def supported_tools(self) -> set[str]:
        ...

    def can_handle(self, tool_name: str, context: AgentToolExecutionContext) -> bool:
        ...

    async def execute(
        self,
        tool_name: str,
        params: Dict[str, Any],
        context: AgentToolExecutionContext,
    ) -> Any:
        ...


class FunctionToolProvider:
    """Simple provider backed by async callables."""

    def __init__(
        self,
        *,
        name: str,
        handlers: Dict[
            str, Callable[[Dict[str, Any], AgentToolExecutionContext], Awaitable[Any]]
        ],
        modes: Optional[Iterable[str]] = None,
    ) -> None:
        self.name = name
        self._handlers = dict(handlers)
        self._modes = set(modes or [])

    @property
    def supported_tools(self) -> set[str]:
        return set(self._handlers.keys())

    def can_handle(self, tool_name: str, context: AgentToolExecutionContext) -> bool:
        if self._modes and context.mode not in self._modes:
            return False
        return tool_name in self._handlers

    async def execute(
        self,
        tool_name: str,
        params: Dict[str, Any],
        context: AgentToolExecutionContext,
    ) -> Any:
        job_config = (
            context.job.config
            if isinstance(getattr(context.job, "config", None), dict)
            else {}
        )

        def _tool_set(value: Any) -> set[str]:
            if isinstance(value, list):
                return {str(item).strip() for item in value if str(item).strip()}
            if isinstance(value, str):
                return {item.strip() for item in value.split(",") if item.strip()}
            return set()

        allowed_tools = _tool_set(
            job_config.get("allowed_tools") or job_config.get("tool_allowlist")
        )
        blocked_tools = _tool_set(
            job_config.get("blocked_tools") or job_config.get("tool_denylist")
        )
        if tool_name in blocked_tools or (
            allowed_tools and tool_name not in allowed_tools
        ):
            return {
                "success": False,
                "error": (
                    f"Tool '{tool_name}' is not permitted by this agent's "
                    "enforced tool policy"
                ),
            }
        return await self._handlers[tool_name](params, context)
