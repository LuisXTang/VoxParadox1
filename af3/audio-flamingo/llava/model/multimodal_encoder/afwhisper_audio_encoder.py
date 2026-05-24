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
import torch
from typing import List, Tuple, Optional, Union
from transformers import PretrainedConfig
from llava.model.multimodal_encoder.modeling_whisper import AFWhisperEncoder
from llava.model.multimodal_encoder.sound_encoder import SoundTower

Tensor = torch.Tensor


class AFWhisperSoundTower(SoundTower):
    def __init__(self, model_name_or_path: str, config: PretrainedConfig):
        super().__init__(model_name_or_path, config)
        self.sound_tower = AFWhisperEncoder.from_pretrained(model_name_or_path)
        self.is_loaded = True

        raw = getattr(config, "expose_layers", None)
        if raw:
            self.expose_layers: List[int] = [int(x) for x in raw]

    # ----------------------- utilities -----------------------

    @staticmethod
    def _maybe_squeeze(sound: Tensor, mask: Optional[Tensor]) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Normalize to [B, M, T].
        """
        if sound.dim() == 5:  # [1, 1, B, M, T] -> [B, M, T]
            sound = sound.squeeze(0).squeeze(1)
            if mask is not None and mask.dim() > 1:
                mask = mask.squeeze(0)
        if sound.dim() == 4 and sound.size(1) == 1:  # [B, 1, M, T] -> [B, M, T]
            sound = sound.squeeze(1)
        return sound, mask

    def _to_pairs(
        self,
        sounds: Union[Tensor, List[Tensor]],
        mask: Optional[Union[Tensor, List[Tensor]]],
    ) -> Tuple[List[Tuple[Tensor, Optional[Tensor]]], bool]:
        """
        Return a list of (sound, mask) pairs and a flag indicating whether input was a list.
        """
        if isinstance(sounds, list):
            masks = mask if isinstance(mask, list) else [mask] * len(sounds)
            pairs = [self._maybe_squeeze(s, m) for s, m in zip(sounds, masks)]
            return pairs, True
        else:
            s, m = self._maybe_squeeze(sounds, mask if isinstance(mask, Tensor) else None)
            return [(s, m)], False

    def _pool_and_ln(self, h: Tensor) -> Tensor:
        """Apply the SAME avg_pool + LayerNorm used by the encoder final path."""
        h = h.permute(0, 2, 1)                  # [B, T, D] -> [B, D, T]
        h = self.sound_tower.avg_pooler(h)      # stride=2
        h = h.permute(0, 2, 1)                  # [B, D, T] -> [B, T, D]
        h = self.sound_tower.layer_norm(h)
        return h

    @torch.no_grad()
    def _compute_attn_mask(self, x: Tensor, mask_: Optional[Tensor]) -> Tensor:
        """
        Build a [B, 1, Tconv, Tconv] mask where Tconv is the conv-stack time length (pre-transformer).
        Robust to bogus/too-short masks that would create conv_out_lengths==0 (-> all -inf -> NaNs).
        """
        # x: [B, M, Tmel]
        bsz = x.size(0)
        Tmel = x.size(-1)
        device = x.device

        # ---------------------------
        # 1) Compute mel_lengths safely
        # ---------------------------
        if mask_ is None:
            mel_lengths = torch.full((bsz,), Tmel, dtype=torch.long, device=device)
        else:
            m = mask_.to(device=device)

            # common shapes:
            #   [B, 1, T] -> [B, T]
            #   [B, T]    -> [B, T]
            if m.dim() == 3 and m.size(1) == 1:
                m = m[:, 0, :]
            elif m.dim() == 2:
                pass
            else:
                # last resort: flatten everything after batch
                m = m.view(bsz, -1)

            # treat non-bool masks as 0/1-ish
            mel_lengths = m.to(torch.long).sum(dim=-1)

            # Whisper conv1 often has kernel_size=3; if mel_len < 3, conv_out can be 0.
            # If this happens, the mask is effectively unusable (or the sample is too short).
            bad = mel_lengths < 3
            if bad.any():
                bad_idx = torch.where(bad)[0]
                print(
                    "[BADMASK] mel_lengths<3 -> fallback to full length:",
                    "idx=", bad_idx.tolist(),
                    "mel_lengths=", mel_lengths[bad_idx].tolist(),
                    "mask_dtype=", mask_.dtype,
                    "mask_shape=", tuple(mask_.shape),
                    "Tmel=", Tmel,
                    flush=True,
                )
                # Fallback: ignore the mask for these samples
                mel_lengths = mel_lengths.clone()
                mel_lengths[bad] = Tmel

        # ---------------------------
        # 2) Compute conv output lengths and clamp
        # ---------------------------
        conv_out_lengths, _ = self._get_feat_extract_output_lengths(mel_lengths)

        # conv_out_lengths can come back with extra singleton dims depending on implementation
        conv_out_lengths = conv_out_lengths.to(device=device).to(torch.long)
        conv_out_lengths = conv_out_lengths.view(-1)  # [B]
        if conv_out_lengths.numel() != bsz:
            conv_out_lengths = conv_out_lengths.reshape(bsz)

        # Absolutely ensure >= 1
        if (conv_out_lengths <= 0).any():
            bad_idx = torch.where(conv_out_lengths <= 0)[0]
            print(
                "[BADMASK] conv_out_lengths<=0 -> clamping to 1:",
                "idx=", bad_idx.tolist(),
                "mel_lengths=", mel_lengths[bad_idx].tolist(),
                "conv_out_lengths=", conv_out_lengths[bad_idx].tolist(),
                flush=True,
            )
            conv_out_lengths = conv_out_lengths.clamp(min=1)

        # ---------------------------
        # 3) Build [B,1,Tconv,Tconv] causal/padding mask
        # ---------------------------
        # This matches your previous "derived from input shape" logic.
        max_tconv = (Tmel - 2) // 2 + 1
        seq_range = torch.arange(max_tconv, device=device).unsqueeze(0).expand(bsz, max_tconv)

        padding_mask = seq_range >= conv_out_lengths.unsqueeze(1)  # [B, Tconv]
        causal = padding_mask.view(bsz, 1, 1, max_tconv).expand(bsz, 1, max_tconv, max_tconv)

        # Use dtype/device consistent with the tower weights
        attn_dtype = self.sound_tower.conv1.weight.dtype
        attn_device = self.sound_tower.conv1.weight.device

        attn_mask = torch.zeros((bsz, 1, max_tconv, max_tconv), dtype=attn_dtype, device=attn_device)
        # Using finfo.min is often safer than -inf in fp16 kernels.
        attn_mask = attn_mask.masked_fill(causal.to(attn_device), torch.finfo(attn_dtype).min)

        # The clamp(min=1) on conv_out_lengths above already guarantees at least
        # one unmasked key position per row, so no further all-masked rescue is needed.

        return attn_mask


    @staticmethod
    def _uniq_preserve_order(ids: List[int]) -> List[int]:
        seen = set()
        out = []
        for i in ids:
            if i not in seen:
                out.append(i)
                seen.add(i)
        return out

    def _normalize_layer_ids(
        self,
        layer_ids: Optional[List[int]],
        include_final: bool = True,
    ) -> List[int]:
        """
        Validate & normalize requested layer ids.
        - Final pooled tokens are encoded as -1.
        - Valid mid ids: 0..L-2 (post-layer j, pre-pool; we then pool+LN).
        """
        L = int(self.sound_tower.config.encoder_layers) # 32

        base = self.expose_layers if layer_ids is None else layer_ids
        base = [int(x) for x in base]

        cleaned: List[int] = []
        for lid in base:
            if lid == -1:
                continue  # we'll add final via include_final
            if 0 <= lid <= L - 2:
                cleaned.append(lid)
            else:
                raise ValueError(f"Invalid layer id {lid}. Valid: -1 (final) or 0..{L-2}.")
        cleaned = self._uniq_preserve_order(cleaned)

        if include_final:
            return [-1] + cleaned
        return cleaned

    def _auto_mid_index(self) -> int:
        """Pick a reasonable middle layer index when none is configured."""
        L = int(self.sound_tower.config.encoder_layers)
        return max(0, (L - 2) // 2)

    # ----------------------- encoders -----------------------

    def _encode_final(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        out = self.sound_tower(x, attention_mask=attn_mask, output_hidden_states=False, return_dict=True)
        return out.last_hidden_state.to(x.dtype)  # [B, Tconv, D]

    def _encode_with_states(self, x: Tensor, attn_mask: Tensor):
        """Return model output with hidden_states."""
        return self.sound_tower(x, attention_mask=attn_mask, output_hidden_states=True, return_dict=True)

    # ----------------------- public API -----------------------

    def forward(self, sounds: Union[Tensor, List[Tensor]], mask: Optional[Union[Tensor, List[Tensor]]] = None) -> Union[Tensor, List[Tensor]]:
        """
        Return ONLY the final path tokens [B, T, D_enc] (backward-compatible default).
        """
        pairs, as_list = self._to_pairs(sounds, mask)
        outs = []
        for s, m in pairs:
            attn = self._compute_attn_mask(s, m)
            outs.append(self._encode_final(s, attn))
        return outs if as_list else outs[0]

    def forward_layers(
        self,
        sounds: Union[Tensor, List[Tensor]],
        mask: Optional[Union[Tensor, List[Tensor]]] = None,
        layer_ids: Optional[List[int]] = None,
        include_final: bool = True,
    ) -> Union[List[Tensor], List[List[Tensor]]]:
        """
        Generalized layer picker.

        Args:
            sounds: [B, M, T] mel inputs or a list of such tensors.
            mask: optional time mask over mel frames; same semantics as forward().
            layer_ids: list of layer indices; if None uses self.expose_layers.
                       -1  -> final pooled tokens (last_hidden_state)
                        j  -> post-layer j (pre-pool) pooled + LN (valid j in [0..L-2])
            include_final: if True, always include -1 as the first element.

        Returns:
            If `sounds` is a tensor:
                List[Tensor] with one [B, T_enc, D_enc] per requested id (in order).
            If `sounds` is a list:
                List[List[Tensor]] where each outer index is an id (matching order),
                and the inner list contains per-sample tensors.
        """
        ids = self._normalize_layer_ids(layer_ids, include_final=include_final)
        if not ids:
        # expose_layers=[] and include_final=False -> nothing requested
            raise ValueError("No layer ids requested (after normalization).")

        pairs, as_list = self._to_pairs(sounds, mask)
        per_id_per_sample = {lid: [] for lid in ids}

        for s, m in pairs:
            attn = self._compute_attn_mask(s, m)
            out = self._encode_with_states(s, attn)

            if -1 in per_id_per_sample:
                per_id_per_sample[-1].append(out.last_hidden_state.to(s.dtype))

            enc_states = out.hidden_states  # [emb, post-l0, post-l1, ..., pooled_final]
            for lid in ids:
                if lid == -1:
                    continue
                mid_pre = enc_states[lid + 1]  # post-layer j (pre-pool)
                per_id_per_sample[lid].append(self._pool_and_ln(mid_pre).to(s.dtype))
        if as_list:
            return [per_id_per_sample[lid] for lid in ids]
        else:
            return [per_id_per_sample[lid][0] for lid in ids]
        