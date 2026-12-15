#!/usr/bin/env python3
"""Export L2-normalized 384D all-MiniLM-L6-v2 embeddings from sentence-transformers/msmarco-bm25 to contiguous little-endian float32."""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384
MAX_SEQ_LEN = 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export real 384D embeddings for ChronoKV benchmarks.")
    parser.add_argument("--output", default="/tmp/chronokv_bench/minilm_120k.f32")
    parser.add_argument("--count", type=int, default=120200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--backend", choices=["auto", "openvino", "torch"], default="auto")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


class OpenVinoMiniLM:
    def __init__(self) -> None:
        import openvino as ov
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        xml_path = hf_hub_download(MODEL_ID, "openvino/openvino_model.xml")
        hf_hub_download(MODEL_ID, "openvino/openvino_model.bin")
        tok_path = hf_hub_download(MODEL_ID, "tokenizer.json")

        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.no_padding()

        core = ov.Core()
        devices = ["GPU", "CPU"] if "GPU" in core.available_devices else ["CPU"]
        self.compiled = None
        self.device = "CPU"
        self.static_shape: tuple[int, int] | None = None
        for dev in devices:
            try:
                model = core.read_model(xml_path)
                if dev == "GPU":
                    model.reshape({inp.any_name: [64, 128] for inp in model.inputs})
                self.compiled = core.compile_model(model, dev)
                self.device = dev
                if dev == "GPU":
                    self.static_shape = (64, 128)
                    self.tokenizer.enable_truncation(max_length=128)
                else:
                    self.tokenizer.enable_truncation(max_length=MAX_SEQ_LEN)
                break
            except Exception as exc:
                print(f"OpenVINO {dev} compile failed ({exc}); trying fallback...", flush=True)
        if self.compiled is None:
            raise RuntimeError("Failed to compile OpenVINO MiniLM model on any device")

        self.input_names = {inp.any_name for inp in self.compiled.inputs}
        print(f"Loaded OpenVINO {MODEL_ID} on {self.device} (static={self.static_shape})", flush=True)

    def _infer_batch(self, batch_texts: list[str]) -> np.ndarray:
        encs = self.tokenizer.encode_batch(batch_texts)
        bsz = len(encs)
        if self.static_shape is not None:
            alloc_bsz, pad_len = self.static_shape
        else:
            max_len = max((len(e.ids) for e in encs), default=1)
            pad_len = min(MAX_SEQ_LEN, max(32, ((max_len + 31) // 32) * 32))
            alloc_bsz = bsz

        input_ids = np.zeros((alloc_bsz, pad_len), dtype=np.int64)
        attention_mask = np.zeros((alloc_bsz, pad_len), dtype=np.int64)
        token_type_ids = np.zeros((alloc_bsz, pad_len), dtype=np.int64)
        for row, enc in enumerate(encs):
            L = min(len(enc.ids), pad_len)
            if L > 0:
                input_ids[row, :L] = enc.ids[:L]
                attention_mask[row, :L] = enc.attention_mask[:L]
                if enc.type_ids:
                    token_type_ids[row, :L] = enc.type_ids[:L]
        if bsz < alloc_bsz:
            attention_mask[bsz:, 0] = 1

        feed = {}
        if "input_ids" in self.input_names:
            feed["input_ids"] = input_ids
        if "attention_mask" in self.input_names:
            feed["attention_mask"] = attention_mask
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = token_type_ids

        hidden = self.compiled(feed)[0][:bsz].astype(np.float32, copy=False)
        mask = attention_mask[:bsz, :, None].astype(np.float32)
        pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.clip(norms, 1e-12, None)).astype("<f4", copy=False)

    def encode(self, texts: list[str], batch_size: int = 256, **_kwargs) -> np.ndarray:
        n = len(texts)
        if n == 0:
            return np.empty((0, DIM), dtype="<f4")

        out = np.empty((n, DIM), dtype="<f4")
        if self.static_shape is not None:
            step = self.static_shape[0]
            for start in range(0, n, step):
                end = min(n, start + step)
                out[start:end] = self._infer_batch(texts[start:end])
            return out

        order = sorted(range(n), key=lambda idx: len(texts[idx]))
        for start in range(0, n, batch_size):
            batch_indices = order[start : start + batch_size]
            embs = self._infer_batch([texts[i] for i in batch_indices])
            for row, orig_idx in enumerate(batch_indices):
                out[orig_idx] = embs[row]

        return out


def build_encoder(backend: str):
    if backend == "auto":
        try:
            import torch

            if torch.cuda.is_available():
                from sentence_transformers import SentenceTransformer

                print(f"Loading {MODEL_ID} via PyTorch CUDA...", flush=True)
                return SentenceTransformer(MODEL_ID, device="cuda"), "cuda"
        except ImportError:
            pass
        try:
            import openvino  # noqa: F401

            enc = OpenVinoMiniLM()
            return enc, f"openvino:{enc.device}"
        except ImportError:
            pass
        backend = "torch"

    if backend == "openvino":
        enc = OpenVinoMiniLM()
        return enc, f"openvino:{enc.device}"

    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_ID} via PyTorch on {device}...", flush=True)
    return SentenceTransformer(MODEL_ID, device=device), f"torch:{device}"


def encode_and_write(encoder, texts: list[str], batch_size: int, fh) -> tuple[float, float]:
    embs = encoder.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    arr = np.ascontiguousarray(embs, dtype="<f4")
    if arr.shape != (len(texts), DIM):
        raise RuntimeError(f"Unexpected embedding shape {arr.shape}, expected ({len(texts)}, {DIM})")
    if not np.isfinite(arr).all():
        raise RuntimeError("Non-finite embedding values encountered")
    fh.write(arr.tobytes())
    sample_norm = float(np.linalg.norm(arr[0]))
    sample_pair_cos = float(np.dot(arr[0], arr[1])) if len(arr) >= 2 else 0.0
    return sample_norm, sample_pair_cos


def main() -> None:
    args = parse_args()
    out_path = Path(args.output)
    expected_bytes = args.count * DIM * 4

    if not args.force and out_path.exists() and out_path.stat().st_size == expected_bytes:
        print(f"Cache hit: {out_path} ({expected_bytes} bytes)")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    encoder, device_label = build_encoder(args.backend)

    print(f"Streaming {args.count} passages from sentence-transformers/msmarco-bm25...", flush=True)
    ds = load_dataset("sentence-transformers/msmarco-bm25", "triplet", split="train", streaming=True)

    written = 0
    chunk: list[str] = []
    seen: set[bytes] = set()
    sample_norm = 0.0
    sample_pair_cos = 0.0
    t0 = time.monotonic()

    try:
        with open(tmp_path, "wb") as fh:
            for row in ds:
                for field in ("positive", "negative"):
                    text = (row.get(field) or "").strip()
                    if not text:
                        continue
                    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    chunk.append(text)
                    if len(chunk) >= args.chunk_size or written + len(chunk) >= args.count:
                        sample_norm, sample_pair_cos = encode_and_write(
                            encoder, chunk, args.batch_size, fh
                        )
                        written += len(chunk)
                        chunk.clear()
                        elapsed = max(time.monotonic() - t0, 1e-6)
                        print(
                            f"Encoded {written}/{args.count} "
                            f"({elapsed:.1f}s, {written / elapsed:.1f} passages/s)",
                            flush=True,
                        )
                        if written >= args.count:
                            break
                if written >= args.count:
                    break
            if chunk and written < args.count:
                take = min(len(chunk), args.count - written)
                sample_norm, sample_pair_cos = encode_and_write(
                    encoder, chunk[:take], args.batch_size, fh
                )
                written += take

            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    if written != args.count:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Stream ended early: got {written}, expected {args.count}")

    actual_bytes = tmp_path.stat().st_size
    if actual_bytes != expected_bytes:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Size mismatch: {actual_bytes} != {expected_bytes}")

    os.replace(tmp_path, out_path)
    elapsed = time.monotonic() - t0
    print(
        f"Done: {out_path} ({actual_bytes} bytes, backend={device_label}, "
        f"sample_l2_norm={sample_norm:.6f}, sample_pair_cos={sample_pair_cos:.6f}, "
        f"total={elapsed:.1f}s)"
    )


if __name__ == "__main__":
    main()
