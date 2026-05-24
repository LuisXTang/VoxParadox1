# Copyright (c) 2025 NVIDIA CORPORATION.
# Licensed under the MIT license.

# Adapted from https://github.com/NVlabs/VILA/tree/main under the Apache 2.0 license.
# LICENSE is in incl_licenses directory.

# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

# This file is modified from https://github.com/haotian-liu/LLaVA/

import os

import torch
import torch.nn as nn
from transformers import PretrainedConfig, PreTrainedModel

from .base_projector import MultimodalProjector, MultimodalProjectorConfig
from .sound_base_projector import SoundMultimodalProjector, SoundMultimodalProjectorConfig

from typing import List, Optional


def _gathered_state_dict(module: nn.Module) -> dict:
    """Return a CPU state_dict, gathering DeepSpeed ZeRO-3 sharded params if needed."""
    try:
        from deepspeed import zero
        from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
        sd = module.state_dict()  # includes buffers; may have 0-sized params
        # Overwrite params with gathered copies
        for name, p in module.named_parameters():
            if hasattr(p, "ds_id") and p.ds_status == ZeroParamStatus.NOT_AVAILABLE:
                with zero.GatheredParameters([p]):
                    sd[name] = p.data.detach().cpu().clone()
            else:
                sd[name] = p.detach().cpu().clone()
        return sd
    except Exception:
        # No DeepSpeed or not sharded yet: normal path
        return module.state_dict()


def build_sound_mm_projector(model_type_or_path: str, config: PretrainedConfig) -> PreTrainedModel:
    if model_type_or_path is None:
        return None

    ## load from pretrained model
    if config.resume_path:
        print(f'[DEBUG] build_sound_mm_projector (final), resume_path = {config.resume_path}')
        assert os.path.exists(model_type_or_path), f"Resume sound mm projector path {model_type_or_path} does not exist!"
        return SoundMultimodalProjector.from_pretrained(model_type_or_path, config, torch_dtype=eval(config.model_dtype))
    # build from scratch
    else:
        print("WARNING: Building sound multimodal projector from scratch!")
        sound_mm_projector_cfg = SoundMultimodalProjectorConfig(model_type_or_path)
        sound_mm_projector = SoundMultimodalProjector(sound_mm_projector_cfg, config).to(eval(config.model_dtype))
    return sound_mm_projector

def build_sound_mid_mm_projectors(
    expose_layers: List[int],
    config: PretrainedConfig,
    clone_from: Optional[PreTrainedModel] = None
) -> nn.ModuleDict:
    """
    Build a SEPARATE mid projector for each layer index in `expose_layers`.

    Priority for each layer j:
      1) If resuming, try {resume_path}/sound_mid_mm_projector_{j}
      2) Else build from scratch with the given type_or_path (or fallback to sound_mm_projector_cfg/"mlp")
         and clone weights from `clone_from` (the final projector) for initialization.

    Returns:
        nn.ModuleDict mapping keys like "L3" -> projector, on config.model_dtype device/dtype.
    """
    mdtype = eval(config.model_dtype)
    proj_type = 'mlp'

    mds = nn.ModuleDict()
    resume_path = getattr(config, "resume_path", None) or ""

    for j in expose_layers:
        key = f"L{int(j)}"
        ckpt_dir = os.path.join(resume_path, f"sound_mid_mm_projector_{int(j)}") if resume_path else None

        if ckpt_dir and os.path.exists(ckpt_dir):
            print(f"[DEBUG] Loading mid projector for layer {j} from {ckpt_dir}")
            proj = SoundMultimodalProjector.from_pretrained(ckpt_dir, config, torch_dtype=mdtype)
        else:
            print(f'[DEBUG] Building mid projector for layer {j} from scratch (type="{proj_type}")')
            cfg = SoundMultimodalProjectorConfig(proj_type)
            proj = SoundMultimodalProjector(cfg, config).to(mdtype)
            if clone_from is not None:
                src_sd = _gathered_state_dict(clone_from)
                try:
                    proj.load_state_dict(src_sd, strict=True)
                    print(f"[DEBUG] Cloned weights from final projector for layer {j}.")
                except Exception as e:
                    print(f"[DEBUG] WARNING: clone_from failed for layer {j}: {e}")

        mds[key] = proj
    return mds
