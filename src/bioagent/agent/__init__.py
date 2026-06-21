"""Agent module: FSM-driven clinical reasoning and audit persistence.

Public API:
- ClinicalAgentStateMachine: Full INTAKE → OUTPUT / ESCALATE state machine.
- RunContext: Mutable per-run execution context dataclass.
- StateMachineError: Raised on invalid FSM state transitions.
- get_engine / persist_run / fetch_run / get_recent_runs / count_escalations:
  Async SQLAlchemy Core audit-log helpers.
"""

from __future__ import annotations

from bioagent.agent.audit import (
    count_escalations,
    fetch_run,
    get_engine,
    get_recent_runs,
    persist_run,
)
from bioagent.agent.state_machine import (
    ClinicalAgentStateMachine,
    RunContext,
    StateMachineError,
)

__all__ = [
    "count_escalations",
    "fetch_run",
    "get_engine",
    "get_recent_runs",
    "persist_run",
    "ClinicalAgentStateMachine",
    "RunContext",
    "StateMachineError",
]
