"""Qwen2.5-VL을 '추론기'로 쓰는 ESA 의미 필드 생성기.

qwen_backbone.py(frozen feature extractor)와 대비되는 축이다.
여기서는 VLM의 *생성(generation)* 능력을 직접 써서, image + instruction으로부터
ESA의 의미·전략 필드(action_type / contact / force / success·failure / recovery 등)를
JSON으로 뽑아낸다. 기하(approach 방향·거리)와 target 좌표처럼 VLM이 약한 계량 필드는
여기서 다루지 않고 sim/센서 라벨에 맡긴다 (03.2.2 문서의 '의미형 vs 기하형' 분리).

핵심 안전장치:
  1) 허용값 목록을 esa/ontology.py에서 직접 뽑아 프롬프트에 넣는다 → ontology와 항상 동기화.
  2) 생성된 JSON을 esa/schema.py + esa/validator.py로 검증한다 → ontology 밖 값/논리 모순 차단.

세 가지 용도가 동시에 성립한다:
  - 데이터 엔진 수정: 하드코딩 라벨 대신 VLM이 상황별로 추론한 라벨 생성 (scripts/generate_esa_labels.py).
  - 추론기 baseline: "VLM 생성 ESA vs 학습 decoder" 비교 실험의 VLM 쪽.
  - 온라인 simulator baseline: scene object 후보 안에서 target을 고르고 완전한 ESA를 생성.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

import torch
from PIL import Image

from esa.generated_compiler import compile_generated_executable
from esa.ontology import (
    ActionType,
    ContactMode,
    DesiredEffectPredicate,
    DEFAULT_PART_VOCABULARY,
    ForceStrategy,
    Predicate,
    RecoveryStrategy,
)
from esa.schema import (
    ApproachGeometry,
    ContactStrategy,
    DesiredEffect,
    ExecutableSemanticAction,
    ForceStrategyOutput,
    FunctionalRegion,
    TargetRef,
)
from esa.validator import validate_esa

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


def _names(enum_cls) -> list[str]:
    """IntEnum -> 소문자 name 리스트 (디스크 라벨 포맷과 일치: GRASP_AND_LIFT -> grasp_and_lift)."""

    return [member.name.lower() for member in enum_cls]


# ontology.Predicate는 성공형/실패형을 한 vocabulary에 섞어 둔다. VLM이 둘을 혼동하지 않도록
# 여기서 명시적으로 분리해서 각 필드의 허용 어휘로 쓴다 (프롬프트 + 검증 양쪽에서 사용).
_SUCCESS_PREDICATES: tuple[Predicate, ...] = (
    Predicate.BILATERAL_CONTACT,
    Predicate.OBJECT_FOLLOWS_GRIPPER,
    Predicate.LIFT_HEIGHT_ABOVE_THRESHOLD,
    Predicate.INSIDE_TARGET,
    Predicate.POSE_ALIGNED,
    Predicate.NO_SLIP_FOR_DURATION,
    Predicate.STABLE_FORCE,
    Predicate.DRAWER_OPEN_DISTANCE_REACHED,
    Predicate.TARGET_ZONE_REACHED,
    Predicate.OBJECT_RELEASED,
    Predicate.STACK_STABLE,
    Predicate.BUTTON_TRAVEL_REACHED,
    Predicate.BUTTON_ACTIVATED,
    Predicate.INSERTED_DEPTH_REACHED,
    Predicate.SURFACE_COVERAGE_REACHED,
)
_FAILURE_PREDICATES: tuple[Predicate, ...] = (
    Predicate.TARGET_LOST,
    Predicate.UNREACHABLE,
    Predicate.COLLISION,
    Predicate.PERSISTENT_SLIP,
    Predicate.EXCESSIVE_FORCE,
    Predicate.WRONG_CONTACT,
    Predicate.TIMEOUT,
    Predicate.OBJECT_DROPPED,
    Predicate.OBJECT_OUT_OF_WORKSPACE,
    Predicate.OBJECT_TOPPLED,
    Predicate.INSERTION_JAM,
)


def _pred_names(members: tuple[Predicate, ...]) -> list[str]:
    return [m.name.lower() for m in members]


@dataclass
class GeneratedESA:
    """generate()의 결과. 라벨 병합과 실패 분석에 필요한 정보를 모두 담는다."""

    semantic_fields: dict          # esa_label.json에 병합할 의미 필드들
    valid: bool                    # schema + validator 통과 여부
    errors: list[str] = field(default_factory=list)
    raw_text: str = ""             # 모델이 실제로 뱉은 원문 (디버깅용)


@dataclass
class GeneratedExecutableESA:
    """Online generation result containing a fully typed executor input."""

    esa: ExecutableSemanticAction | None
    valid: bool
    errors: list[str] = field(default_factory=list)
    raw_text: str = ""


class QwenESAGenerator:
    """image + instruction -> ESA 의미 필드(dict)를 생성하고 검증하는 VLM 추론기."""

    # VLM이 생성해야 하는 의미 필드. 기하(approach)와 target 좌표는 제외한다.
    SEMANTIC_FIELDS = (
        "action_type",
        "functional_region",
        "contact",
        "force",
        "desired_effect",
        "success_predicates",
        "failure_predicates",
        "recovery",
    )

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "cuda",
        load_in_4bit: bool = True,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 640 * 28 * 28,
        max_new_tokens: int = 512,
    ) -> None:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        quantization_config = None
        # Colab commonly assigns a T4 (compute capability 7.5), which does not
        # provide native bfloat16. Ampere-or-newer GPUs can use bfloat16.
        supports_bf16 = bool(
            device != "cpu"
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        )
        compute_dtype = torch.bfloat16 if supports_bf16 else torch.float16
        torch_dtype = compute_dtype
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
            torch_dtype = None

        logger.info("Loading %s for ESA generation (4bit=%s) ...", model_id, load_in_4bit)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            device_map=device,
            quantization_config=quantization_config,
            torch_dtype=torch_dtype,
            attn_implementation="sdpa",
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(
            model_id, min_pixels=min_pixels, max_pixels=max_pixels
        )
        self.max_new_tokens = max_new_tokens
        self._prompt = self._build_prompt()

    # ------------------------------------------------------------------ prompt
    def _build_prompt(self) -> str:
        """ontology 어휘를 그대로 박아 넣은 지시 프롬프트. ontology가 바뀌면 자동 반영된다."""

        return (
            "You are a robot manipulation planner. Look at the image and the task "
            "instruction, then decide HOW the robot should perform the task. "
            "Reason about the object and the action, and output ONLY a JSON object "
            "(no markdown, no prose) with exactly these fields:\n\n"
            "{\n"
            '  "action_type": <one of ' + str(_names(ActionType)) + ">,\n"
            '  "functional_region": {"semantic_part": <one of '
            + str(DEFAULT_PART_VOCABULARY) + ">},\n"
            '  "contact": {"mode": <one of ' + str(_names(ContactMode)) + ">},\n"
            '  "force": {"objective": <one of ' + str(_names(ForceStrategy)) + ">},\n"
            '  "desired_effect": {"predicate": <one of '
            + str(_names(DesiredEffectPredicate)) + '>, "object": <string, e.g. "gripper_1">},\n'
            '  "success_predicates": <list, ONLY from ' + str(_pred_names(_SUCCESS_PREDICATES)) + ">,\n"
            '  "failure_predicates": <list, ONLY from ' + str(_pred_names(_FAILURE_PREDICATES)) + ">,\n"
            '  "recovery": {"default": <one of ' + str(_names(RecoveryStrategy)) + ">}\n"
            "}\n\n"
            "Rules:\n"
            "- Use ONLY values from the allowed lists. Do not invent new values.\n"
            "- success_predicates and failure_predicates are DIFFERENT: success = conditions "
            "that mean the task succeeded; failure = things that went wrong. They must not overlap.\n"
            "- Pick only the FEW most relevant predicates for THIS task (about 2-4 each), not the whole list.\n"
            "- If action_type is grasp_and_lift, success_predicates MUST include "
            "'object_follows_gripper', and functional_region MUST be a real part.\n"
            "- If contact.mode is non_contact, force.objective MUST be 'not_applicable'.\n"
            "- Choose a gentle force for small/fragile objects.\n"
            "Output the JSON now."
        )

    def _build_executable_prompt(self, object_ids: list[str]) -> str:
        """Prompt for an online, scene-grounded complete ESA."""

        return (
            "You are a robot manipulation planner. Inspect the image and task instruction. "
            "Choose references only from the detected scene object IDs below and output ONLY JSON.\n"
            f"Detected object IDs: {object_ids}\n\n"
            "{\n"
            '  "target_object_id": <one detected object ID>,\n'
            '  "target_confidence": <number from 0 to 1>,\n'
            '  "action_type": <one of ' + str(_names(ActionType)) + ">,\n"
            '  "functional_region": {"semantic_part": <one of '
            + str(DEFAULT_PART_VOCABULARY) + ">},\n"
            '  "contact": {"mode": <one of ' + str(_names(ContactMode)) + ">},\n"
            '  "force": {"objective": <one of ' + str(_names(ForceStrategy)) + ">},\n"
            '  "desired_effect": {"predicate": <one of '
            + str(_names(DesiredEffectPredicate))
            + '>, "object": <detected object ID or "NONE">},\n'
            '  "approach": {"direction_object_frame": [x,y,z], '
            '"precontact_distance_m": <0.01..0.5>},\n'
            '  "success_predicates": <list from ' + str(_pred_names(_SUCCESS_PREDICATES)) + ">,\n"
            '  "failure_predicates": <list from ' + str(_pred_names(_FAILURE_PREDICATES)) + ">,\n"
            '  "recovery": {"default": <one of ' + str(_names(RecoveryStrategy)) + ">}\n"
            "}\n\n"
            "Use only ontology values and detected object IDs. Keep success and failure predicates "
            "disjoint. A grasp_and_lift action must include object_follows_gripper and use the "
            "current side-grasp approach direction [-1, 0, 0]. Output JSON only."
        )

    # -------------------------------------------------------------- generation
    @torch.no_grad()
    def _run_model(
        self, image: Image.Image, instruction: str, prompt: str | None = None
    ) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {
                        "type": "text",
                        "text": f"Task instruction: {instruction}\n\n{prompt or self._prompt}",
                    },
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        generated = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,  # 라벨링은 결정론적으로
        )
        # 입력 프롬프트 토큰을 잘라내고 새로 생성된 부분만 디코딩한다.
        new_tokens = generated[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]

    # ------------------------------------------------------------------ public
    def generate(self, image: Image.Image, instruction: str) -> GeneratedESA:
        """image + instruction -> 검증된 ESA 의미 필드. 실패해도 예외 대신 GeneratedESA(valid=False)."""

        raw_text = self._run_model(image, instruction)
        parsed = _extract_json(raw_text)
        if parsed is None:
            return GeneratedESA({}, valid=False, errors=["JSON 파싱 실패"], raw_text=raw_text)

        try:
            semantic = _normalize_semantic_fields(parsed)
        except (KeyError, ValueError) as exc:
            return GeneratedESA({}, valid=False, errors=[f"필드 정규화 실패: {exc}"], raw_text=raw_text)

        result = validate_esa(_assemble_for_validation(semantic))
        return GeneratedESA(
            semantic_fields=semantic,
            valid=result.valid,
            errors=result.errors,
            raw_text=raw_text,
        )

    def generate_executable(
        self, image: Image.Image, instruction: str, object_ids: list[str]
    ) -> GeneratedExecutableESA:
        """Image + instruction + perceived candidates -> validated full ESA."""

        candidates = list(dict.fromkeys(object_ids))
        if not candidates:
            return GeneratedExecutableESA(None, False, ["detected object candidate가 없음"])

        raw_text = self._run_model(
            image, instruction, prompt=self._build_executable_prompt(candidates)
        )
        parsed = _extract_json(raw_text)
        if parsed is None:
            return GeneratedExecutableESA(
                None, False, ["JSON 파싱 실패"], raw_text=raw_text
            )

        try:
            esa = compile_generated_executable(parsed, candidates)
            validation = validate_esa(esa)
            if not validation.valid:
                return GeneratedExecutableESA(
                    esa, False, validation.errors, raw_text=raw_text
                )
        except (KeyError, TypeError, ValueError) as exc:
            return GeneratedExecutableESA(
                None, False, [f"완전한 ESA 조립 실패: {exc}"], raw_text=raw_text
            )

        return GeneratedExecutableESA(esa, True, raw_text=raw_text)


# ----------------------------------------------------------------- 파싱/정규화


def _extract_json(text: str) -> Optional[dict]:
    """모델 출력에서 첫 번째 JSON object를 관대하게 추출한다 (```json 펜스, 앞뒤 잡담 허용)."""

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            return None
        candidate = text[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def _coerce_enum(enum_cls, value: str):
    """소문자/대문자 name 문자열을 IntEnum 멤버로. 실패 시 ValueError."""

    try:
        return enum_cls[str(value).strip().upper()]
    except KeyError as exc:
        raise ValueError(f"{enum_cls.__name__}에 없는 값: {value!r}") from exc


def _coerce_predicates(
    values, allowed: Optional[tuple[Predicate, ...]] = None
) -> list[Predicate]:
    if not isinstance(values, list):
        raise ValueError(f"predicate 리스트여야 함: {values!r}")
    result = [_coerce_enum(Predicate, v) for v in values]
    if allowed is not None:
        allowed_set = set(allowed)
        bad = [p.name.lower() for p in result if p not in allowed_set]
        if bad:
            raise ValueError(f"허용 파티션 밖 predicate: {bad}")
    return result


def _normalize_semantic_fields(parsed: dict) -> dict:
    """parsed(JSON) -> esa_label.json에 병합할 소문자-name dict. 값 유효성도 여기서 강제."""

    action = _coerce_enum(ActionType, parsed["action_type"])
    part = str(parsed["functional_region"]["semantic_part"]).strip().lower()
    if part not in DEFAULT_PART_VOCABULARY:
        raise ValueError(f"part vocabulary에 없는 값: {part!r}")
    contact = _coerce_enum(ContactMode, parsed["contact"]["mode"])
    force = _coerce_enum(ForceStrategy, parsed["force"]["objective"])
    effect_pred = _coerce_enum(DesiredEffectPredicate, parsed["desired_effect"]["predicate"])
    effect_obj = str(parsed["desired_effect"].get("object", "gripper_1"))
    success = _coerce_predicates(parsed["success_predicates"], allowed=_SUCCESS_PREDICATES)
    failure = _coerce_predicates(parsed["failure_predicates"], allowed=_FAILURE_PREDICATES)
    recovery = _coerce_enum(RecoveryStrategy, parsed["recovery"]["default"])

    return {
        "action_type": action.name.lower(),
        "functional_region": {"semantic_part": part},
        "contact": {"mode": contact.name.lower()},
        "force": {"objective": force.name.lower()},
        "desired_effect": {"predicate": effect_pred.name.lower(), "object": effect_obj},
        "success_predicates": [p.name.lower() for p in success],
        "failure_predicates": [p.name.lower() for p in failure],
        "recovery": {"default": recovery.name.lower()},
    }


def _assemble_for_validation(semantic: dict) -> ExecutableSemanticAction:
    """의미 필드 + placeholder(target/approach)로 검증용 ESA 객체를 만든다.

    validator는 완전한 ESA를 요구하므로, 기하/target은 검증을 통과할 수 있는
    최소 placeholder로 채운다 (실제 값은 sim 라벨이 나중에 채운다).
    """

    return ExecutableSemanticAction(
        action_type=_coerce_enum(ActionType, semantic["action_type"]),
        target=TargetRef(object_id="placeholder", confidence=1.0),
        functional_region=FunctionalRegion(
            semantic_part=semantic["functional_region"]["semantic_part"], part_confidence=1.0
        ),
        desired_effect=DesiredEffect(
            subject="placeholder",
            predicate=_coerce_enum(DesiredEffectPredicate, semantic["desired_effect"]["predicate"]),
            object=semantic["desired_effect"]["object"],
        ),
        contact=ContactStrategy(mode=_coerce_enum(ContactMode, semantic["contact"]["mode"])),
        approach=ApproachGeometry(
            direction_object_frame=(0.0, 0.0, -1.0), precontact_distance_m=0.08
        ),
        force=ForceStrategyOutput(
            objective=_coerce_enum(ForceStrategy, semantic["force"]["objective"])
        ),
        success_predicates=_coerce_predicates(semantic["success_predicates"]),
        failure_predicates=_coerce_predicates(semantic["failure_predicates"]),
        recovery={"default": _coerce_enum(RecoveryStrategy, semantic["recovery"]["default"])},
    )
