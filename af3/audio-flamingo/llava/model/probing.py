# Copyright (c) 2025 NVIDIA CORPORATION.
# Licensed under the MIT license.
#
# Layer-wise probing helpers for LlavaMetaForCausalLM.
#
# None of this code is required for training or inference. It only runs when
# ``config.probing`` is True, in which case it dumps encoder and LLM hidden
# states to disk for downstream analyses (the probing figures in the paper).
# Kept in its own module so `llava_arch.py` stays focused on the model forward
# path and the PCLM additions.

from __future__ import annotations

import os
import time
import uuid
import warnings
from typing import Any, Dict, List, Optional

import torch

from llava.train.sequence_parallel import get_pg_manager


__all__ = ["ProbeSaver", "setup_probe_saver", "ProbingMixin"]


# ----------------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------------


def setup_probe_saver(config) -> Optional["ProbeSaver"]:
    """Build a :class:`ProbeSaver` when ``config.probing`` is enabled, else ``None``."""
    if not getattr(config, "probing", False):
        return None

    save_dir = getattr(config, "probe_save_dir", None) or "./probe_dumps"
    run_id = getattr(config, "probe_run_id", None) or time.strftime("%Y%m%d-%H%M%S")
    print(f"[DEBUG] Initializing probe saver -> {save_dir}; run_id = {run_id}")
    shard_size = int(getattr(config, "probe_shard_size", 128))

    rank = 0
    try:
        pgm = get_pg_manager()
        if pgm is not None:
            rank = getattr(pgm, "rank", rank)
            rank = getattr(pgm, "get_rank", (lambda: rank))()
    except Exception:
        pass

    os.makedirs(save_dir, exist_ok=True)
    return ProbeSaver(save_dir, run_id, rank, shard_size)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


def _resolve_example_ids(
    host,
    input_ids: torch.Tensor,
    media_meta: Optional[Dict[str, Any]],
) -> List[str]:
    """Pick a stable per-sample id for every row in a batch.

    Order of preference:
      1. ids already attached to ``host`` (``host._pending_example_ids``)
      2. ids found in ``media_meta`` under a handful of common keys
      3. fresh UUIDs
    """
    B = int(input_ids.shape[0])

    ex_ids = getattr(host, "_pending_example_ids", None)
    if isinstance(ex_ids, list) and len(ex_ids) == B and all(x is not None for x in ex_ids):
        return [str(x) for x in ex_ids]

    if media_meta is not None:
        meta_ids = None
        for k in ("example_ids", "example_id", "ids", "id"):
            if k in media_meta:
                meta_ids = media_meta[k]
                break
        if meta_ids is None and isinstance(media_meta.get("sound", None), dict):
            for k in ("example_ids", "example_id", "ids", "id"):
                if k in media_meta["sound"]:
                    meta_ids = media_meta["sound"][k]
                    break
        if meta_ids is not None:
            if isinstance(meta_ids, (str, int)):
                return [str(meta_ids)] * B
            ids = [str(x) for x in list(meta_ids)]
            if len(ids) != B:
                ids = ids[:B] + [uuid.uuid4().hex for _ in range(max(0, B - len(ids)))]
            return ids

    return [uuid.uuid4().hex for _ in range(B)]


# ----------------------------------------------------------------------------
# Mixin
# ----------------------------------------------------------------------------


class ProbingMixin:
    """Probe-output hooks mixed into :class:`LlavaMetaForCausalLM`.

    Every method is a no-op when ``config.probing`` is False or no
    :class:`ProbeSaver` is attached, so call sites can invoke them
    unconditionally.
    """

    # ----- attribute management --------------------------------------------

    def _set_pending_example_ids(
        self,
        input_ids: torch.Tensor,
        media_meta: Optional[Dict[str, Any]],
    ) -> None:
        """Refresh ``self._pending_example_ids`` for the current batch."""
        if not getattr(self.config, "probing", False):
            if hasattr(self, "_pending_example_ids"):
                delattr(self, "_pending_example_ids")
            return
        self._pending_example_ids = _resolve_example_ids(self, input_ids, media_meta)

    def _record_probe_audio_rows(
        self,
        batch_size: int,
        inputs: torch.Tensor,                 # [B, T_pack, H]
        final_attention_mask: torch.Tensor,   # [B, T_merged] pre-pack mask
        audio_to_overwrite: torch.Tensor,     # [B, T_merged] audio positions in pre-pack seq
    ) -> None:
        """Record the audio-row indices (in the padded batch) so ``_save_llm_hidden`` can dump them."""
        if not getattr(self.config, "probing", False):
            return

        max_len = inputs.shape[1]
        pad_right = (self.tokenizer.padding_side == "right")
        self._probe_audio_rows = []
        self._probe_ex_ids = []

        for b in range(batch_size):
            keep = final_attention_mask[b].bool()
            seqlen = int(keep.sum().item())
            compact_audio_mask = audio_to_overwrite[b][keep]
            compact_idx = torch.where(compact_audio_mask)[0].cpu()
            if pad_right:
                idx_batch = compact_idx
            else:
                idx_batch = compact_idx + (max_len - seqlen)
            self._probe_audio_rows.append(idx_batch)

            if hasattr(self, "_pending_example_ids") and isinstance(self._pending_example_ids, list):
                ex_id = self._pending_example_ids[min(b, len(self._pending_example_ids) - 1)]
            else:
                ex_id = uuid.uuid4().hex
            self._probe_ex_ids.append(ex_id)

    # ----- persist pre-LLM projector tokens --------------------------------

    def _save_pre_llm(
        self,
        audio_embeds: torch.Tensor,          # [B, T_audio_max, H]
        num_audio_tokens: torch.Tensor,      # [B] valid lengths
        media_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persist projector tokens for each sample before entering the LLM.

        Assumes at most one ``<sound>`` per sample.
        """
        if not getattr(self.config, "probing", False):
            return
        if getattr(self, "_probe_saver", None) is None:
            warnings.warn("[PROBING] probing=True but saver is not initialized.")
            return

        with torch.no_grad():
            B, Tmax, H = audio_embeds.shape

            meta_ids = None
            if media_meta is not None:
                for k in ("example_ids", "example_id", "ids", "id"):
                    if k in media_meta:
                        meta_ids = media_meta[k]
                        break
                if meta_ids is None and isinstance(media_meta.get("sound", None), dict):
                    for k in ("example_ids", "example_id", "ids", "id"):
                        if k in media_meta["sound"]:
                            meta_ids = media_meta["sound"][k]
                            break

            for b in range(B):
                valid = int(num_audio_tokens[b].item())
                if valid <= 0:
                    continue
                if valid > Tmax:
                    valid = Tmax

                if (
                    hasattr(self, "_pending_example_ids")
                    and isinstance(self._pending_example_ids, list)
                    and len(self._pending_example_ids) > 0
                ):
                    ex_id = self._pending_example_ids[min(b, len(self._pending_example_ids) - 1)]
                elif meta_ids is not None:
                    if isinstance(meta_ids, (str, int)):
                        ex_id = str(meta_ids)
                    else:
                        meta_ids_list = list(meta_ids)
                        ex_id = (
                            str(meta_ids_list[min(b, len(meta_ids_list) - 1)])
                            if len(meta_ids_list) > 0
                            else uuid.uuid4().hex
                        )
                else:
                    ex_id = uuid.uuid4().hex

                item_meta = {
                    "example_id": ex_id,
                    "valid_len": valid,
                    "Tmax": int(Tmax),
                    "hidden": int(H),
                }

                feat = audio_embeds[b, :valid, :].detach().to("cpu").to(torch.float16).contiguous()
                self._probe_saver.add_pre_llm({"pre_llm": feat, "meta": item_meta})

    # ----- persist LLM hidden states ---------------------------------------

    def _save_llm_hidden(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor) -> None:
        """Minimal teacher-forced forward to persist hidden states at sampled layers.

        Assumes ``self._probe_audio_rows`` / ``self._probe_ex_ids`` were set by
        :meth:`_record_probe_audio_rows` and no downstream truncation occurred.
        """
        if not getattr(self.config, "probing", False) or getattr(self, "_probe_saver", None) is None:
            return

        with torch.no_grad():
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(~attention_mask.bool(), 0)

            out = self.llm.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )

            hs = out.hidden_states  # tuple len = num_layers+1 (0 is embedding output)
            save_all = bool(getattr(self.config, "probe_save_all_layers", False))
            include_embed = bool(getattr(self.config, "probe_llm_include_embedding", True))

            if save_all:
                sample = list(range(len(hs))) if include_embed else list(range(1, len(hs)))
            else:
                L = len(hs) - 1
                stride = int(getattr(self.config, "probe_layer_stride", 2))
                start = 0 if include_embed else 1
                sample = list(range(start, L + 1, stride))
                if L not in sample:
                    sample.append(L)

            B = inputs_embeds.size(0)
            for layer_idx in sample:
                X = hs[layer_idx]  # [B, T, H]
                for b in range(B):
                    idx = self._probe_audio_rows[b]
                    if idx is None or idx.numel() == 0:
                        continue
                    xb = X[b]
                    idx_dev = idx.to(xb.device)
                    idx_dev = idx_dev[(idx_dev >= 0) & (idx_dev < xb.shape[0])]
                    if idx_dev.numel() == 0:
                        continue
                    feat = xb.index_select(0, idx_dev).detach().to("cpu").to(torch.float16).contiguous()
                    meta = {
                        "example_id": self._probe_ex_ids[b],
                        "batch_index": int(b),
                        "layer": int(layer_idx),
                        "T": int(X.shape[1]),
                        "H": int(X.shape[2]),
                        "num_audio_rows": int(idx_dev.numel()),
                    }
                    self._probe_saver.add_llm({"layer": int(layer_idx), "audio": feat, "meta": meta})

    # ----- persist generic encoder hidden states ---------------------------

    def _save_encoder_hidden(
        self,
        hidden_states,              # tuple/list of [B, T_enc, H_enc] per layer
        feature_masks,              # list[Tensor] length B, each [T_enc] bool/int mask of valid frames
        modality: str = "sound",
    ) -> None:
        """Persist HF-style ``hidden_states`` for the given modality."""
        if not getattr(self.config, "probing", False):
            return
        if getattr(self, "_probe_saver", None) is None:
            warnings.warn("[PROBING] probing=True but saver is not initialized.")
            return
        if hidden_states is None:
            return

        hs = tuple(hidden_states)

        save_all = bool(getattr(self.config, "probe_save_all_layers", False))
        if save_all:
            sample_layers = list(range(len(hs)))
        else:
            stride = int(getattr(self.config, "encoder_probe_layer_stride", 2))
            start = 1 if len(hs) and hasattr(hs[0], "dim") and hs[0].dim() == 3 else 0
            sample_layers = list(range(start, len(hs), stride))
            if (len(hs) - 1) not in sample_layers:
                sample_layers.append(len(hs) - 1)

        def _exid_at(b: int) -> str:
            if hasattr(self, "_pending_example_ids"):
                return self._pending_example_ids[min(b, len(self._pending_example_ids) - 1)]
            if hasattr(self, "_probe_ex_ids"):
                return self._probe_ex_ids[min(b, len(self._probe_ex_ids) - 1)]
            return uuid.uuid4().hex

        with torch.no_grad():
            X0 = hs[sample_layers[0]]
            B = X0.shape[0]
            for li in sample_layers:
                X = hs[li]
                B, T_enc, H_enc = X.shape
                for b in range(B):
                    mask_b = feature_masks[b]
                    if not torch.is_tensor(mask_b):
                        mask_b = torch.as_tensor(mask_b, device=X.device)
                    mask_b = mask_b.bool().view(-1)

                    if mask_b.numel() != T_enc:
                        if mask_b.numel() > T_enc:
                            mask_b = mask_b[:T_enc]
                        else:
                            pad = torch.zeros(T_enc - mask_b.numel(), dtype=torch.bool, device=mask_b.device)
                            mask_b = torch.cat([mask_b, pad], dim=0)

                    idx = torch.where(mask_b)[0]
                    if idx.numel() == 0:
                        idx = torch.arange(T_enc, device=X.device)
                    xb = X[b]
                    idx_d = idx.to(xb.device)
                    idx_d = idx_d[idx_d < xb.shape[0]]
                    if idx_d.numel() == 0:
                        continue
                    feat = xb.index_select(0, idx_d).detach().to("cpu").to(torch.float16).contiguous()
                    self._probe_saver.add_encoder({
                        "modality": modality,
                        "layer": int(li),
                        "audio": feat,
                        "meta": {
                            "example_id": _exid_at(b),
                            "batch_index": int(b),
                            "T": int(T_enc),
                            "H": int(H_enc),
                            "num_audio_rows": int(idx.numel()),
                        },
                    })

    # ----- dump full encoder-layer stack during __embed_media_tokens -------

    def _save_encoder_layers(
        self,
        media: Dict[str, Any],
        media_meta: Optional[Dict[str, Any]],
        name: str = "sound",
    ) -> None:
        """Run the sound tower's ``forward_layers`` and persist each layer's
        activations. Called from ``__embed_media_tokens``. No-op when probing
        is off, the modality isn't "sound", or the tower lacks
        ``forward_layers``.
        """
        if not getattr(self.config, "probing", False):
            return
        if name != "sound":
            return
        if getattr(self, "_probe_saver", None) is None:
            return
        tower = self.get_sound_tower()
        if not hasattr(tower, "forward_layers"):
            return

        # 0) Decide what batch size we expect (text batch), to avoid
        #    "windowed audio" mismatch where the sound pipeline stacks windows
        #    along the batch dim.
        expected_B = None
        if hasattr(self, "_pending_example_ids") and isinstance(self._pending_example_ids, list):
            expected_B = len(self._pending_example_ids)
        elif hasattr(self, "_probe_ex_ids") and isinstance(self._probe_ex_ids, list):
            expected_B = len(self._probe_ex_ids)

        # 1) Build a probing-only sound input: keep only the FIRST audio
        #    window/clip and align its batch to ``expected_B`` when possible.
        probe_sounds = media[name]
        probe_mask = media_meta.get("sound_feature_masks") if media_meta else None

        keep_first = bool(getattr(self.config, "probe_keep_first_sound_only", True))
        if keep_first:
            if isinstance(probe_sounds, list) and len(probe_sounds) > 0:
                probe_sounds = probe_sounds[0]
                if isinstance(probe_mask, list) and len(probe_mask) > 0:
                    probe_mask = probe_mask[0]

            if torch.is_tensor(probe_sounds) and expected_B is not None:
                if probe_sounds.dim() >= 3 and probe_sounds.size(0) != expected_B:
                    probe_sounds = probe_sounds[:expected_B]
                    if torch.is_tensor(probe_mask):
                        if probe_mask.size(0) >= expected_B:
                            probe_mask = probe_mask[:expected_B]
                        else:
                            probe_mask = None
                    elif isinstance(probe_mask, list):
                        probe_mask = probe_mask[:1] if len(probe_mask) > 0 else None

        if torch.is_tensor(probe_sounds) and torch.is_tensor(probe_mask):
            if probe_mask.size(0) != probe_sounds.size(0):
                probe_mask = None

        # 2) Choose which encoder layers to dump.
        #    (Whisper Large v3: 32 layers; valid mids 0..30.)
        L = 32
        MAX_MID = L - 2  # 30

        save_all = bool(getattr(self.config, "probe_save_all_layers", False))
        if save_all:
            layer_ids = list(range(0, MAX_MID + 1))
        else:
            stride = int(getattr(self.config, "encoder_probe_layer_stride", 2))
            layer_ids = list(range(0, MAX_MID + 1, stride))
            if MAX_MID not in layer_ids:
                layer_ids.append(MAX_MID)

        # enc_layers order is [-1] + layer_ids because include_final=True
        enc_layers = tower.forward_layers(
            probe_sounds,
            mask=probe_mask,
            layer_ids=layer_ids,
            include_final=True,
        )
        out_ids = [-1] + layer_ids

        # 3) Per-sample feat_masks — only governs which pooled time steps to save.
        feat_masks = media_meta.get("sound_embed_masks") if media_meta else None
        if torch.is_tensor(feat_masks):
            feat_masks = [feat_masks[b] for b in range(feat_masks.size(0))]

        as_list = (len(enc_layers) > 0 and isinstance(enc_layers[0], list))
        if not as_list:
            self._dump_encoder_tensor_mode(enc_layers, out_ids, feat_masks, name)
        else:
            self._dump_encoder_list_mode(enc_layers, out_ids, feat_masks, name)

    def _dump_encoder_tensor_mode(self, enc_layers, out_ids, feat_masks, name):
        """``enc_layers`` is ``List[Tensor]``, each ``[B, T_enc, D_enc]``."""
        X0 = enc_layers[0]
        if X0.dim() == 4:
            X0 = X0.squeeze(0)
        B, T0, _ = X0.shape

        if feat_masks is None:
            feat_masks = [torch.ones(T0, dtype=torch.bool, device=X0.device) for _ in range(B)]
        else:
            if len(feat_masks) != B:
                feat_masks = list(feat_masks)[:B]
                while len(feat_masks) < B:
                    feat_masks.append(torch.ones(T0, dtype=torch.bool, device=X0.device))

        for lid, X in zip(out_ids, enc_layers):
            if X.dim() == 4:
                X = X.squeeze(0)
            B, T_enc, H_enc = X.shape
            for b in range(B):
                mb = feat_masks[b]
                if not torch.is_tensor(mb):
                    mb = torch.as_tensor(mb, device=X.device)
                mb = mb.bool().view(-1)
                if mb.numel() != T_enc:
                    if mb.numel() > T_enc:
                        mb = mb[:T_enc]
                    else:
                        pad = torch.zeros(T_enc - mb.numel(), dtype=torch.bool, device=mb.device)
                        mb = torch.cat([mb, pad], dim=0)

                idx = torch.where(mb)[0]
                if idx.numel() == 0:
                    idx = torch.arange(T_enc, device=X.device)

                xb = X[b]
                feat = xb.index_select(0, idx.to(xb.device)).detach().to("cpu").to(torch.float16).contiguous()

                ex_id = self._probe_exid_at(b)

                self._probe_saver.add_encoder({
                    "modality": name,
                    "layer": int(lid),
                    "audio": feat,
                    "meta": {
                        "example_id": ex_id,
                        "batch_index": int(b),
                        "T": int(T_enc),
                        "H": int(H_enc),
                        "num_audio_rows": int(idx.numel()),
                    },
                })

    def _dump_encoder_list_mode(self, enc_layers, out_ids, feat_masks, name):
        """``enc_layers`` is ``List[List[Tensor]]`` (per-layer, per-sample)."""
        B = len(enc_layers[0])

        if feat_masks is None:
            feat_masks = []
            for b in range(B):
                xb0 = enc_layers[0][b]
                if torch.is_tensor(xb0) and xb0.dim() == 3 and xb0.shape[0] == 1:
                    xb0 = xb0.squeeze(0)
                T0 = int(xb0.shape[0])
                feat_masks.append(torch.ones(T0, dtype=torch.bool, device=xb0.device))
        else:
            if len(feat_masks) != B:
                feat_masks = list(feat_masks)[:B]
                while len(feat_masks) < B:
                    xb0 = enc_layers[0][len(feat_masks)]
                    if torch.is_tensor(xb0) and xb0.dim() == 3 and xb0.shape[0] == 1:
                        xb0 = xb0.squeeze(0)
                    T0 = int(xb0.shape[0])
                    feat_masks.append(torch.ones(T0, dtype=torch.bool, device=xb0.device))

        for lid, per_sample in zip(out_ids, enc_layers):
            for b, xb in enumerate(per_sample):
                if torch.is_tensor(xb) and xb.dim() == 3 and xb.shape[0] == 1:
                    xb = xb.squeeze(0)
                T_enc, H_enc = int(xb.shape[0]), int(xb.shape[1])

                mb = feat_masks[b]
                if not torch.is_tensor(mb):
                    mb = torch.as_tensor(mb, device=xb.device)
                mb = mb.bool().view(-1)
                if mb.numel() != T_enc:
                    if mb.numel() > T_enc:
                        mb = mb[:T_enc]
                    else:
                        pad = torch.zeros(T_enc - mb.numel(), dtype=torch.bool, device=mb.device)
                        mb = torch.cat([mb, pad], dim=0)

                idx = torch.where(mb)[0]
                if idx.numel() == 0:
                    idx = torch.arange(T_enc, device=xb.device)

                feat = xb.index_select(0, idx.to(xb.device)).detach().to("cpu").to(torch.float16).contiguous()

                ex_id = self._probe_exid_at(b)

                self._probe_saver.add_encoder({
                    "modality": name,
                    "layer": int(lid),
                    "audio": feat,
                    "meta": {
                        "example_id": ex_id,
                        "batch_index": int(b),
                        "T": int(T_enc),
                        "H": int(H_enc),
                        "num_audio_rows": int(idx.numel()),
                    },
                })

    def _probe_exid_at(self, b: int) -> str:
        """Preferred id source: per-batch pending ids, then recorded probe ids, then UUID."""
        if hasattr(self, "_pending_example_ids"):
            return self._pending_example_ids[min(b, len(self._pending_example_ids) - 1)]
        if hasattr(self, "_probe_ex_ids"):
            return self._probe_ex_ids[min(b, len(self._probe_ex_ids) - 1)]
        return uuid.uuid4().hex


# ----------------------------------------------------------------------------
# ProbeSaver
# ----------------------------------------------------------------------------


class ProbeSaver:
    """Sharded, append-only saver for probe tensors.

    Writes ``.pt`` shards containing lists of variable-length tensors with
    per-item metadata. Separate shards are kept for pre-LLM projector tokens,
    LLM hidden states, and encoder hidden states so downstream loaders can
    stream them independently.
    """

    def __init__(self, save_dir: str, run_id: str, rank: int = 0, shard_size: int = 128):
        self.save_dir = save_dir
        self.run_id = run_id
        self.rank = int(rank)
        self.shard_size = int(shard_size)
        self._buf: List[Dict[str, Any]] = []
        self._buf_llm: List[Dict[str, Any]] = []
        self._buf_enc: List[Dict[str, Any]] = []
        self._shard_idx = 0
        self._shard_idx_llm = 0
        self._shard_idx_enc = 0
        os.makedirs(self.save_dir, exist_ok=True)

    def add_pre_llm(self, item: Dict[str, Any]) -> None:
        """``item`` shape: ``{"pre_llm": Tensor[Na, H], "meta": {...}}``."""
        self._buf.append(item)
        if len(self._buf) >= self.shard_size:
            self._flush()

    def add_llm(self, item: Dict[str, Any]) -> None:
        """``item`` shape: ``{"layer": int, "audio": Tensor[Na_b, H], "meta": {...}}``."""
        self._buf_llm.append(item)
        if len(self._buf_llm) >= self.shard_size:
            self._flush_llm()

    def add_encoder(self, item: dict) -> None:
        """``item`` shape: ``{"modality": str, "layer": int, "audio": Tensor[Na_b, H_enc], "meta": {...}}``."""
        self._buf_enc.append(item)
        if len(self._buf_enc) >= self.shard_size:
            self._flush_enc()

    def finalize(self) -> None:
        if self._buf:
            self._flush()
        if self._buf_llm:
            self._flush_llm()
        if self._buf_enc:
            self._flush_enc()

    # ----- internal: write atomic shards -----------------------------------

    def _flush(self) -> None:
        print(f"[PROBING] flushing pre_llm -> {self.save_dir}")
        self._write_shard(
            buf=self._buf,
            shard_idx=self._shard_idx,
            kind="pre_llm",
            prefix="pre_llm",
        )
        self._buf.clear()
        self._shard_idx += 1

    def _flush_llm(self) -> None:
        print(f"[PROBING] flushing llm -> {self.save_dir}")
        self._write_shard(
            buf=self._buf_llm,
            shard_idx=self._shard_idx_llm,
            kind="llm",
            prefix="llm",
        )
        self._buf_llm.clear()
        self._shard_idx_llm += 1

    def _flush_enc(self) -> None:
        print(f"[PROBING] flushing enc -> {self.save_dir}")
        self._write_shard(
            buf=self._buf_enc,
            shard_idx=self._shard_idx_enc,
            kind="enc",
            prefix="enc",
        )
        self._buf_enc.clear()
        self._shard_idx_enc += 1

    def _write_shard(self, *, buf, shard_idx: int, kind: str, prefix: str) -> None:
        payload = {
            "items": buf,
            "kind": kind,
            "run_id": self.run_id,
            "rank": self.rank,
            "shard_idx": shard_idx,
            "timestamp": time.time(),
        }
        fname_tmp = os.path.join(
            self.save_dir,
            f"{prefix}_{self.run_id}_r{self.rank}_s{shard_idx:05d}.pt.tmp",
        )
        fname = fname_tmp[:-4]  # drop .tmp
        torch.save(payload, fname_tmp)
        os.replace(fname_tmp, fname)
