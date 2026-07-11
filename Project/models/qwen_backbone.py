"""Qwen2.5-VL-3B backbone wrapper: ESA decoder를 위한 frozen VLM feature extractor.

Document 03.2.md 6절(Backbone을 얼마나 학습해야 하는가) 1단계 전략 그대로:
    Frozen VLM + Trainable projection + Trainable ESA decoder

RTX 3070(8GB)에서 3B 모델을 돌리기 위해 기본값은 4bit(bitsandbytes, nf4) 양자화다.
학습 시에는 이 클래스의 encode()를 반복 호출하지 말고,
data/feature_cache.py로 hidden state를 미리 캐싱한 뒤 ESA decoder만 반복 학습하는 것을 권장한다
(03.2.md 9.1절 Feature Cache 전략).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

# Qwen2.5-VL 계열은 min_pixels/max_pixels로 해상도(=vision token 수)를 제어한다.
# ESA decoder의 cross-attention 비용은 vision token 수에 선형 비례하므로,
# 8GB GPU에서는 문서 권장보다 다소 낮은 해상도로 시작하는 것이 안전하다.
DEFAULT_MIN_PIXELS = 256 * 28 * 28
DEFAULT_MAX_PIXELS = 640 * 28 * 28


@dataclass
class VLMFeatures:
    """encode() 결과. ESA decoder(memory)와 object encoder(patch grid) 양쪽에서 사용한다."""

    hidden_states: torch.Tensor  # [B, N, D] 마지막(or 지정) layer의 전체 token hidden state
    attention_mask: torch.Tensor  # [B, N]
    image_token_mask: torch.Tensor  # [B, N] bool, True = vision patch token 위치
    image_grid_hw: list[tuple[int, int]]  # 이미지별 (grid_h, grid_w), merge 적용 후 크기


class QwenVLBackbone:
    """Qwen2.5-VL-3B을 얼려서(frozen) feature extractor로만 사용하는 wrapper.

    forward만 지원하고 gradient는 흐르지 않는다 (requires_grad_(False)).
    나중에 LoRA 단계(03.2.md 9.2절)로 넘어갈 때는 이 클래스 대신
    peft.get_peft_model()로 감싼 별도 wrapper를 사용하는 것을 권장한다.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "cuda",
        load_in_4bit: bool = True,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        hidden_layer: int = -1,
    ) -> None:
        try:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:  # pragma: no cover - 환경 의존적
            raise ImportError(
                "Qwen2.5-VL을 쓰려면 transformers>=4.49가 필요합니다. "
                "`pip install -U transformers accelerate qwen-vl-utils` 로 설치하세요."
            ) from exc

        quantization_config = None
        torch_dtype = torch.bfloat16
        if load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "4bit 로딩에는 bitsandbytes가 필요합니다. `pip install bitsandbytes`"
                ) from exc

            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            torch_dtype = None  # quantization_config가 dtype을 결정

        logger.info("Loading %s (4bit=%s) ...", model_id, load_in_4bit)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            device_map=device,
            quantization_config=quantization_config,
            torch_dtype=torch_dtype,
            attn_implementation="sdpa",
        )
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self.processor = AutoProcessor.from_pretrained(
            model_id, min_pixels=min_pixels, max_pixels=max_pixels
        )

        # feature cache key의 단일 출처. processor 내부 속성(min_pixels/size dict 등)은
        # transformers 버전마다 저장 위치가 달라 신뢰할 수 없으므로, 생성자 인자를 그대로 보관한다.
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels

        self.hidden_layer = hidden_layer
        self.merge_size = self.model.config.vision_config.spatial_merge_size
        self.image_token_id = self.model.config.image_token_id
        self.hidden_size = self.model.config.text_config.hidden_size

    @torch.no_grad()
    def encode(self, image: Image.Image, instruction: str) -> VLMFeatures:
        """이미지 한 장 + 명령 한 문장 -> VLMFeatures.

        배치 처리가 필요하면 여러 messages를 한 번에 processor에 넣을 수도 있지만,
        MVP 단계에서는 feature caching(오프라인 1회 forward)을 전제로 하므로
        굳이 배치를 만들지 않고 sample 단위로 단순하게 구현했다.
        """

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": instruction},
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

        # ForConditionalGeneration을 그대로 호출한다.
        # (내부에서 vision tower forward + text embedding 치환 + text decoder forward를
        #  전부 수행하고, output_hidden_states=True면 각 layer의 hidden_states를 반환한다.
        #  내부 속성명(.model / .language_model 등)에 의존하지 않기 위해 이 방식을 쓴다.)
        outputs = self.model(
            **inputs,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden_states = outputs.hidden_states[self.hidden_layer]  # [B, N, D]

        image_token_mask = inputs["input_ids"] == self.image_token_id

        grid_hw: list[tuple[int, int]] = []
        image_grid_thw = inputs.get("image_grid_thw")
        if image_grid_thw is not None:
            for t, h, w in image_grid_thw.tolist():
                grid_hw.append((h // self.merge_size, w // self.merge_size))

            expected_tokens = sum(
                t * (h // self.merge_size) * (w // self.merge_size)
                for t, h, w in image_grid_thw.tolist()
            )
            found_tokens = int(image_token_mask.sum().item())
            if expected_tokens != found_tokens:
                raise RuntimeError(
                    f"image token 개수 불일치: input_ids 안의 image token={found_tokens}, "
                    f"image_grid_thw로 계산한 값={expected_tokens}. "
                    "transformers 버전에 따라 spatial_merge_size 적용 방식이 다를 수 있으니 "
                    "qwen_backbone.py의 grid_hw 계산부를 현재 설치된 transformers 소스와 "
                    "대조해서 확인하세요."
                )

        return VLMFeatures(
            hidden_states=hidden_states,
            attention_mask=inputs.get("attention_mask"),
            image_token_mask=image_token_mask,
            image_grid_hw=grid_hw,
        )

    def get_vision_patch_grid(self, features: VLMFeatures, batch_index: int = 0) -> torch.Tensor:
        """features.hidden_states에서 첫 번째 이미지의 vision patch만 뽑아 (grid_h, grid_w, D)로 reshape.

        object_encoder.py의 masked ROI pooling 입력으로 사용한다.
        """

        if not features.image_grid_hw:
            raise ValueError("이 sample에는 이미지 token이 없습니다.")

        grid_h, grid_w = features.image_grid_hw[0]
        mask = features.image_token_mask[batch_index]
        patch_tokens = features.hidden_states[batch_index][mask]  # [grid_h*grid_w, D]

        if patch_tokens.shape[0] != grid_h * grid_w:
            raise RuntimeError(
                f"patch token 수({patch_tokens.shape[0]})가 grid_h*grid_w"
                f"({grid_h}*{grid_w}={grid_h * grid_w})와 다릅니다. "
                "다중 이미지 입력이라면 batch_index별로 image_grid_hw를 분리해서 slicing해야 합니다."
            )

        return patch_tokens.view(grid_h, grid_w, -1)
