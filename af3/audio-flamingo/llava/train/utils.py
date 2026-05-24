# Minimal `llava.train.utils` for the inference-only public release.
#
# `calculate_loss_weight` is imported by `llava.model.language_model.llava_llama`
# at module load time, but only invoked inside the loss-computation branch
# (gated by `get_pg_manager() is not None`, which is only true during
# sequence-parallel training). It is therefore safe to ship just the function
# definition for inference, without the rest of the original training utils.
#
# This file intentionally contains nothing else from the upstream NVIDIA
# `llava/train/utils.py`. If you need the training utilities, refer to the
# Audio Flamingo 3 source: https://github.com/NVIDIA/audio-flamingo


import deepspeed.comm as dist


def calculate_loss_weight(labels, ignore_index=-100):
    """Per-rank weight for sequence-parallel loss aggregation.

    Returns a scalar `(num_active_local / num_active_global) * world_size` so
    that the cross-entropy loss, after all_reduce-mean, equals the true
    sequence-mean over all active (non-ignore) tokens. Only meaningful when
    sequence parallelism is active; for vanilla data-parallel training the
    weight is approximately 1.
    """
    shift_labels = labels[..., 1:].contiguous().view(-1)
    padding_mask = shift_labels.eq(ignore_index)
    num_active_elements = padding_mask.numel() - padding_mask.long().sum()

    global_active_sum = num_active_elements.detach().clone()
    dist.all_reduce(global_active_sum)
    return num_active_elements / global_active_sum * dist.get_world_size()
