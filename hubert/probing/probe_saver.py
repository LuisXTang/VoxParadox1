"""
ProbeSaver: sharded, append-only writer for probe tensors.
Produces the same .pt shard format as AF3, so build_probe_cache.py / train_probe.py / plot_curves.py
can be reused without changes.

Shard naming:
  pre_llm_{run_id}_r{rank}_s{shard_idx:05d}.pt
  llm_{run_id}_r{rank}_s{shard_idx:05d}.pt
  enc_{run_id}_r{rank}_s{shard_idx:05d}.pt

Each shard is a dict:
  {"items": [...], "kind": str, "run_id": str, "rank": int, "shard_idx": int, "timestamp": float}
"""
import os
import time
from typing import Any, Dict, List

import torch


class ProbeSaver:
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
        self._buf.append(item)
        if len(self._buf) >= self.shard_size:
            self._flush()

    def add_llm(self, item: Dict[str, Any]) -> None:
        self._buf_llm.append(item)
        if len(self._buf_llm) >= self.shard_size:
            self._flush_llm()

    def add_encoder(self, item: Dict[str, Any]) -> None:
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

    def _flush(self) -> None:
        self._write(self._buf, "pre_llm", self._shard_idx)
        self._buf.clear()
        self._shard_idx += 1

    def _flush_llm(self) -> None:
        self._write(self._buf_llm, "llm", self._shard_idx_llm)
        self._buf_llm.clear()
        self._shard_idx_llm += 1

    def _flush_enc(self) -> None:
        self._write(self._buf_enc, "enc", self._shard_idx_enc)
        self._buf_enc.clear()
        self._shard_idx_enc += 1

    def _write(self, buf: List, kind: str, shard_idx: int) -> None:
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
            f"{kind}_{self.run_id}_r{self.rank}_s{shard_idx:05d}.pt.tmp",
        )
        fname = fname_tmp[:-4]
        torch.save(payload, fname_tmp)
        os.replace(fname_tmp, fname)
        print(f"[ProbeSaver] flushed {kind} shard {shard_idx} ({len(buf)} items) -> {fname}")
