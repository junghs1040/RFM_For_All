"""ESA(Executable Semantic Action) 필드에서 사용하는 discrete class 정의.

Document/RFM_For_All/03.2 문서의 6.x절(Typed Output Heads)에서 정의한
카테고리를 그대로 코드로 옮긴 것이다. 새 클래스가 필요하면 여기에만 추가하고,
esa_decoder.py의 head out_features는 len(...)을 참조하도록 되어 있어 자동으로 반영된다.
"""

from __future__ import annotations

from enum import IntEnum


class ActionType(IntEnum):
    GRASP_AND_LIFT = 0
    PLACE_INSIDE = 1
    PLACE_ON = 2
    PUSH = 3
    PULL = 4
    ROTATE = 5
    OPEN = 6
    CLOSE = 7
    INSERT = 8
    PRESS = 9
    WIPE = 10
    HANDOVER = 11


class ContactMode(IntEnum):
    NON_CONTACT = 0
    PINCH = 1
    BILATERAL = 2
    ENVELOPING = 3
    SUCTION = 4
    PUSH_CONTACT = 5
    PULL_CONTACT = 6
    SLIDING_CONTACT = 7
    ROLLING_CONTACT = 8
    SUPPORT_CONTACT = 9


class ForceStrategy(IntEnum):
    MINIMUM_STABLE_FORCE = 0
    SOFT_COMPLIANCE = 1
    RIGID_MODERATE_FORCE = 2
    HIGH_PRECISION_LOW_FORCE = 3
    HIGH_FORCE_STABLE = 4
    ADAPTIVE_SLIP_RESPONSE = 5
    FRAGILE_MINIMUM_CONTACT = 6
    NOT_APPLICABLE = 7


class Predicate(IntEnum):
    """Success / Failure multi-label predicate에 공통으로 사용하는 vocabulary."""

    BILATERAL_CONTACT = 0
    OBJECT_FOLLOWS_GRIPPER = 1
    LIFT_HEIGHT_ABOVE_THRESHOLD = 2
    INSIDE_TARGET = 3
    POSE_ALIGNED = 4
    NO_SLIP_FOR_DURATION = 5
    STABLE_FORCE = 6
    DRAWER_OPEN_DISTANCE_REACHED = 7
    TARGET_LOST = 8
    UNREACHABLE = 9
    COLLISION = 10
    PERSISTENT_SLIP = 11
    EXCESSIVE_FORCE = 12
    WRONG_CONTACT = 13
    TIMEOUT = 14
    OBJECT_DROPPED = 15
    TARGET_ZONE_REACHED = 16
    OBJECT_OUT_OF_WORKSPACE = 17
    OBJECT_RELEASED = 18
    STACK_STABLE = 19
    OBJECT_TOPPLED = 20
    BUTTON_TRAVEL_REACHED = 21
    BUTTON_ACTIVATED = 22
    INSERTED_DEPTH_REACHED = 23
    INSERTION_JAM = 24
    SURFACE_COVERAGE_REACHED = 25


DEFAULT_PART_VOCABULARY: list[str] = [
    "lateral_surface",
    "top_surface",
    "bottom_surface",
    "handle",
    "rim",
    "edge",
    "stem",
    "body",
    "button_face",
    "drawer_front",
    "hole",
    "surface",
    "unknown",
]


class RecoveryStrategy(IntEnum):
    RETRY_SAME_POSE = 0
    INCREASE_FORCE = 1
    DECREASE_FORCE = 2
    OPEN_AND_REGRASP = 3
    CHOOSE_NEW_CONTACT_REGION = 4
    RETURN_TO_PREGRASP = 5
    RELOCALIZE_TARGET = 6
    REQUEST_SEMANTIC_REPLAN = 7
    ABORT = 8


class DesiredEffectPredicate(IntEnum):
    ON = 0
    INSIDE = 1
    HELD_BY = 2
    ATTACHED_TO = 3
    ALIGNED_WITH = 4
    OPEN = 5
    CLOSED = 6
    INSERTED_INTO = 7
    SEPARATED_FROM = 8
    CONTACTING = 9
    ACTIVATED = 10
    ROTATED_TO = 11
    COVERED = 12


# 필드 사이의 논리적 일관성 규칙. esa/validator.py에서 사용한다.
# 03.2 문서 7절 "Typed ESA Compiler"의 검사 항목을 최소 rule set으로 구현.
CONSISTENCY_RULES = {
    "grasp_requires_contact_region": (
        "action_type in {GRASP_AND_LIFT} implies functional_region is not None"
    ),
    "lift_requires_follow_predicate": (
        "action_type in {GRASP_AND_LIFT} implies "
        "OBJECT_FOLLOWS_GRIPPER in success_predicates"
    ),
    "noncontact_forbids_force": (
        "contact_mode == NON_CONTACT implies force_strategy == NOT_APPLICABLE"
    ),
}
