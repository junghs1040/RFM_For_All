import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from esa.ontology import (
    ActionType, ContactMode, DesiredEffectPredicate, ForceStrategy, Predicate, RecoveryStrategy,
)
from esa.schema import (
    ApproachGeometry, ContactStrategy, DesiredEffect, ExecutableSemanticAction,
    ForceStrategyOutput, FunctionalRegion, TargetRef,
)
from executor.state_machine import ActionExecutor, ExecutionState, ResolvedAction


def _esa(**overrides) -> ExecutableSemanticAction:
    values = dict(
        action_type=ActionType.GRASP_AND_LIFT,
        target=TargetRef(object_id="red_block", confidence=0.9),
        functional_region=FunctionalRegion(semantic_part="body", part_confidence=0.9),
        desired_effect=DesiredEffect(
            subject="red_block", predicate=DesiredEffectPredicate.HELD_BY, object="gripper"
        ),
        contact=ContactStrategy(mode=ContactMode.BILATERAL),
        approach=ApproachGeometry(
            direction_object_frame=(-1.0, 0.0, 0.0), precontact_distance_m=0.14
        ),
        force=ForceStrategyOutput(objective=ForceStrategy.MINIMUM_STABLE_FORCE),
        success_predicates=[Predicate.OBJECT_FOLLOWS_GRIPPER],
        failure_predicates=[Predicate.OBJECT_DROPPED],
        recovery={"default": RecoveryStrategy.RETRY_SAME_POSE},
    )
    values.update(overrides)
    return ExecutableSemanticAction(**values)


@dataclass
class FakeHandler:
    observations: list[dict[Predicate, bool]]
    action_type: ActionType = ActionType.GRASP_AND_LIFT
    name: str = "fake_grasp"
    backend_kind: str = "test"
    attempts: int = 0
    recoveries: int = 0

    def resolve(self, esa):
        return ResolvedAction(esa, target=esa.target.object_id)

    def plan(self, action):
        return ("approach", "act")

    def execute_phase(self, phase, action):
        if phase == "act":
            self.attempts += 1

    def observe(self, action):
        index = min(self.attempts - 1, len(self.observations) - 1)
        return self.observations[index], {"attempts": self.attempts}

    def recover(self, action, strategy):
        self.recoveries += 1
        return True


def test_executor_runs_generic_lifecycle_to_success():
    handler = FakeHandler([{Predicate.OBJECT_FOLLOWS_GRIPPER: True, Predicate.OBJECT_DROPPED: False}])
    result = ActionExecutor([handler]).execute(_esa())
    assert result.success
    assert result.final_state is ExecutionState.SUCCEEDED
    assert [event.state for event in result.events] == [
        ExecutionState.VALIDATING, ExecutionState.RESOLVING, ExecutionState.PLANNING,
        ExecutionState.EXECUTING, ExecutionState.EXECUTING, ExecutionState.VERIFYING,
        ExecutionState.SUCCEEDED,
    ]


def test_executor_applies_bounded_recovery_then_succeeds():
    handler = FakeHandler([
        {Predicate.OBJECT_FOLLOWS_GRIPPER: False, Predicate.OBJECT_DROPPED: True},
        {Predicate.OBJECT_FOLLOWS_GRIPPER: True, Predicate.OBJECT_DROPPED: False},
    ])
    result = ActionExecutor([handler], max_recovery_attempts=1).execute(_esa())
    assert result.success
    assert handler.attempts == 2
    assert handler.recoveries == 1
    assert any(event.state is ExecutionState.RECOVERING for event in result.events)


def test_executor_rejects_non_ok_esa_before_dispatch():
    handler = FakeHandler([{Predicate.OBJECT_FOLLOWS_GRIPPER: True}])
    result = ActionExecutor([handler]).execute(_esa(status="infeasible"))
    assert not result.success
    assert result.final_state is ExecutionState.REJECTED
    assert handler.attempts == 0


def test_executor_reports_missing_success_observation():
    handler = FakeHandler([{Predicate.OBJECT_DROPPED: False}])
    result = ActionExecutor([handler], max_recovery_attempts=0).execute(_esa())
    assert not result.success
    assert result.missing_success_predicates == [Predicate.OBJECT_FOLLOWS_GRIPPER]
