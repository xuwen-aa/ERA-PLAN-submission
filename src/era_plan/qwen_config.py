from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


MODEL_PATH = "/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct"


def model_class_for(model_type, transformers):
    classes = {'qwen2_5_vl': 'Qwen2_5_VLForConditionalGeneration',
               'qwen3_vl': 'Qwen3VLForConditionalGeneration'}
    if model_type not in classes:
        raise ValueError(f'unsupported official model_type: {model_type}')
    name = classes[model_type]
    if not hasattr(transformers, name):
        raise RuntimeError(f'installed transformers does not provide {name}')
    return getattr(transformers, name)


@dataclass(frozen=True)
class QwenConfig:
    model_path: str = MODEL_PATH
    dtype: str = "auto"
    device_map: str = "auto"
    max_memory: dict[str, str] | None = None
    attn_implementation: str | None = None
    max_context_tokens: int = 8192
    max_evidence_tokens: int = 4096

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in (self.max_context_tokens, self.max_evidence_tokens)):
            raise ValueError('token limits must be positive integers')
        if self.max_evidence_tokens >= self.max_context_tokens:
            raise ValueError('evidence limit must leave room for task and image context')
        if not isinstance(self.model_path, str) or not self.model_path.strip():
            raise ValueError("model_path must be a nonempty local path")
        if self.dtype not in {"auto", "bfloat16", "float16", "float32"}:
            raise ValueError("unsupported Qwen dtype")
        if self.device_map not in {"auto", "balanced", "balanced_low_0", "sequential", "cuda", "cpu"}:
            raise ValueError("unsupported Qwen device_map")
        if self.attn_implementation not in {None, "eager", "sdpa", "flash_attention_2"}:
            raise ValueError("unsupported attention implementation")
        if self.max_memory is not None:
            if not isinstance(self.max_memory, dict) or not self.max_memory:
                raise ValueError("max_memory must be a nonempty device-to-capacity mapping")
            for device, capacity in self.max_memory.items():
                if not isinstance(device, str) or not (device.isdecimal() or device == "cpu"):
                    raise ValueError("max_memory keys must be GPU indices or cpu")
                if not isinstance(capacity, str) or not capacity.strip():
                    raise ValueError("max_memory capacities must be strings such as 88GiB")

    @classmethod
    def from_json(cls, path: str | Path) -> "QwenConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(values, dict):
            raise ValueError("Qwen configuration must be a JSON object")
        return cls(**values)

    def to_dict(self):
        return asdict(self)

    def validate_input_budget(self, prompt_tokens, evidence_tokens, generation_budget):
        if evidence_tokens > self.max_evidence_tokens:
            raise ValueError('EVIDENCE_TOKEN_BUDGET_EXCEEDED')
        if prompt_tokens + generation_budget > self.max_context_tokens:
            raise ValueError('CONTEXT_TOKEN_BUDGET_EXCEEDED')

    def load_kwargs(self, torch):
        kwargs = {
            "torch_dtype": "auto" if self.dtype == "auto" else getattr(torch, self.dtype),
            "device_map": self.device_map,
            "local_files_only": True,
        }
        if self.max_memory is not None:
            kwargs["max_memory"] = {
                int(device) if device.isdecimal() else device: capacity
                for device, capacity in self.max_memory.items()
            }
        if self.attn_implementation is not None:
            kwargs["attn_implementation"] = self.attn_implementation
        return kwargs
