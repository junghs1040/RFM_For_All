"""Simulator-neutral ESA execution state machine.

The state machine owns the common lifecycle (validation, dispatch, monitoring and
bounded recovery). Robot/task-specific motion remains behind ``ActionHandler``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from esa.ontology import ActionType, Predicate, RecoveryStrategy
from esa.schema import ExecutableSemanticAction
from esa.validator import validate_esa


class ExecutionState(str, Enum):
    IDLE = "idle"
    VALIDATING = "validating"
    RESOLVING = "resolving"
    PLANNING = "planning"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    RECOVERING = "recovering"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REJECTED = "rejected"


@dataclass(frozen=True)
class ResolvedAction:
    """Handler-owned grounded references derived from an ESA."""

    esa: ExecutableSemanticAction
    target: Any
    effect_object: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionEvent:
    state: ExecutionState
    message: str
    attempt: int = 0
    phase: str | None = None


@dataclass
class ExecutionResult:
    success: bool
    final_state: ExecutionState
    action_type: ActionType
    handler_name: str | None = None
    backend_kind: str | None = None
    observed_predicates: dict[Predicate, bool] = field(default_factory=dict)
    missing_success_predicates: list[Predicate] = field(default_factory=list)
    fired_failure_predicates: list[Predicate] = field(default_factory=list)
    events: list[ExecutionEvent] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@runtime_checkable
class ActionHandler(Protocol):
    """Task-specific operations required by the generic executor."""

    action_type: ActionType
    name: str
    backend_kind: str

    def resolve(self, esa: ExecutableSemanticAction) -> ResolvedAction: ...
    def plan(self, action: ResolvedAction) -> Sequence[str]: ...
    def execute_phase(self, phase: str, action: ResolvedAction) -> None: ...
    def observe(self, action: ResolvedAction) -> tuple[Mapping[Predicate, bool], Mapping[str, Any]]: ...
    def recover(self, action: ResolvedAction, strategy: RecoveryStrategy) -> bool: ...


class ActionExecutor:
    """Dispatch a typed ESA and drive a handler through a bounded state machine."""

    def __init__(self, handlers: Sequence[ActionHandler], max_recovery_attempts: int = 1) -> None:
        if max_recovery_attempts < 0:
            raise ValueError("max_recovery_attempts must be >= 0")
        self.handlers: dict[ActionType, ActionHandler] = {}
        for handler in handlers:
            if handler.action_type in self.handlers:
                raise ValueError(f"duplicate handler for {handler.action_type.name}")
            self.handlers[handler.action_type] = handler
        self.max_recovery_attempts = max_recovery_attempts

    def execute(self, esa: ExecutableSemanticAction) -> ExecutionResult:
        events: list[ExecutionEvent] = []

        def emit(state: ExecutionState, message: str, attempt: int = 0, phase: str | None = None) -> None:
            events.append(ExecutionEvent(state, message, attempt, phase))

        emit(ExecutionState.VALIDATING, "validating ESA")
        validation = validate_esa(esa)
        if esa.status != "ok" or not validation.valid:
            reasons = validation.errors or [f"ESA status is {esa.status!r}"]
            emit(ExecutionState.REJECTED, "; ".join(reasons))
            return ExecutionResult(
                False, ExecutionState.REJECTED, esa.action_type, events=events, error="; ".join(reasons)
            )

        handler = self.handlers.get(esa.action_type)
        if handler is None:
            message = f"no handler registered for {esa.action_type.name}"
            emit(ExecutionState.REJECTED, message)
            return ExecutionResult(
                False, ExecutionState.REJECTED, esa.action_type, events=events, error=message
            )

        try:
            emit(ExecutionState.RESOLVING, f"resolving references with {handler.name}")
            action = handler.resolve(esa)
            strategy = esa.recovery.get("default", RecoveryStrategy.ABORT)
            last_observed: dict[Predicate, bool] = {}
            last_details: dict[str, Any] = {}
            last_missing: list[Predicate] = []
            last_failures: list[Predicate] = []

            for attempt in range(self.max_recovery_attempts + 1):
                emit(ExecutionState.PLANNING, "building execution phases", attempt)
                phases = tuple(handler.plan(action))
                if not phases:
                    raise RuntimeError(f"handler {handler.name} returned an empty plan")

                for phase in phases:
                    emit(ExecutionState.EXECUTING, f"executing phase {phase}", attempt, phase)
                    handler.execute_phase(phase, action)

                emit(ExecutionState.VERIFYING, "checking ESA predicates", attempt)
                observed, details = handler.observe(action)
                last_observed = dict(observed)
                last_details = dict(details)
                last_missing = [p for p in esa.success_predicates if p not in last_observed]
                false_success = [p for p in esa.success_predicates if last_observed.get(p) is False]
                last_failures = [p for p in esa.failure_predicates if last_observed.get(p) is True]

                if esa.success_predicates and not last_missing and not false_success and not last_failures:
                    emit(ExecutionState.SUCCEEDED, "all requested success predicates satisfied", attempt)
                    return ExecutionResult(
                        success=True,
                        final_state=ExecutionState.SUCCEEDED,
                        action_type=esa.action_type,
                        handler_name=handler.name,
                        backend_kind=handler.backend_kind,
                        observed_predicates=last_observed,
                        events=events,
                        details=last_details,
                    )

                if attempt >= self.max_recovery_attempts or strategy is RecoveryStrategy.ABORT:
                    break
                emit(ExecutionState.RECOVERING, f"applying {strategy.name}", attempt)
                if not handler.recover(action, strategy):
                    last_details["recovery_unavailable"] = strategy.name.lower()
                    break

            message = "success predicates were not satisfied"
            emit(ExecutionState.FAILED, message)
            return ExecutionResult(
                success=False,
                final_state=ExecutionState.FAILED,
                action_type=esa.action_type,
                handler_name=handler.name,
                backend_kind=handler.backend_kind,
                observed_predicates=last_observed,
                missing_success_predicates=last_missing,
                fired_failure_predicates=last_failures,
                events=events,
                details=last_details,
                error=message,
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            emit(ExecutionState.FAILED, message)
            return ExecutionResult(
                False,
                ExecutionState.FAILED,
                esa.action_type,
                handler.name,
                handler.backend_kind,
                events=events,
                error=message,
            )
