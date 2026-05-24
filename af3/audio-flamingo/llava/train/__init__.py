# Inference-only release: only `sequence_parallel` is shipped from `llava/train/`.
# It contains runtime distributed-attention utilities (ring, zigzag, ulysses) that
# are imported by `llava.model.llava_arch` and `llava.data.dataset`.
