"""
Utilities for loading pretrained Qwen2Audio weights into the custom model.
"""
import torch
from transformers import AutoProcessor

from .modeling_qwen2audio import Qwen2AudioForConditionalGeneration


def load_pretrained(
    model_name_or_path: str,
    torch_dtype=torch.bfloat16,
    device_map: str = "auto",
) -> tuple[Qwen2AudioForConditionalGeneration, AutoProcessor]:
    """
    Load a custom Qwen2Audio model from pretrained HF weights.

    Args:
        model_name_or_path: HF model ID or local path (e.g. "Qwen/Qwen2-Audio-7B-Instruct")
        torch_dtype: dtype to load weights in
        device_map: device placement strategy

    Returns:
        (model, processor) tuple. The model has the LLM tokenizer wired for PCLM.
    """
    processor = AutoProcessor.from_pretrained(model_name_or_path)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        model_name_or_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )
    # PCLM needs the LLM tokenizer to decode input_ids → prompt text.
    model.set_llm_tokenizer(processor.tokenizer)
    # Catch ZeRO-3-corrupted saves (zero-sized PCLM tensors) at load time
    # rather than silently doing inference with random gate weights.
    model.validate_pclm_weights()
    return model, processor
