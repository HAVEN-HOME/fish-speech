#!/usr/bin/env python3
"""
Micro-benchmark for the pre-first-token encoding pipeline.

Everything measured here runs BEFORE the first autoregressive token is
generated — it's the fixed overhead that sets a floor on TTFB regardless
of how fast the GPU generates tokens.

Benchmarks:
  1. tokenizer.encode()         — text to token IDs
  2. semantic ID → token ID     — vectorized tensor lookup vs dict loop
  3. ContentSequence.encode_for_inference() — full prompt encoding pipeline
  4. Resampler creation         — cached vs uncached torchaudio resampler

Usage (from fish-speech/):
    python tools/bench_encode.py
    python tools/bench_encode.py --checkpoint checkpoints/openaudio-s1-mini
"""

import argparse
import time
import sys
from pathlib import Path

import torch


def bench(fn, *, n=100, warmup=5, label=""):
    """Run fn() n times after warmup, return (median_ms, min_ms, max_ms)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    med = times[len(times) // 2]
    lo, hi = times[0], times[-1]
    print(f"  {label:<45} {med:>8.3f}ms median  [{lo:.3f} .. {hi:.3f}]  (n={n})")
    return med, lo, hi


def bench_tokenizer(tokenizer, texts):
    print("\n--- Tokenizer.encode() ---")
    for label, text in texts.items():
        bench(
            lambda t=text: tokenizer.encode(t),
            label=f"encode ({label}, {len(text)} chars)",
        )


def bench_semantic_lookup(tokenizer):
    print("\n--- Semantic ID → Token ID lookup ---")
    # Simulate a typical VQ code sequence (e.g. 150 tokens from one chunk)
    for seq_len in [50, 150, 500]:
        ids = torch.randint(0, 1024, (seq_len,), dtype=torch.long)
        mapping = tokenizer.semantic_id_to_token_id
        tensor_map = tokenizer.semantic_id_to_token_id_tensor

        # Vectorized (current optimized code)
        def vectorized():
            return tensor_map[ids]

        # Dict loop (original code path)
        def dict_loop():
            return torch.tensor([mapping[int(i.item())] for i in ids], dtype=torch.int)

        bench(vectorized, label=f"tensor index  (len={seq_len})")
        bench(dict_loop, label=f"dict loop     (len={seq_len})")


def bench_encode_for_inference(tokenizer, num_codebooks, texts, ref_codes=None):
    print("\n--- ContentSequence.encode_for_inference() ---")
    from fish_speech.content_sequence import ContentSequence, TextPart, VQPart

    for label, text in texts.items():

        def run(t=text):
            cs = ContentSequence(modality="interleave")
            if ref_codes is not None:
                cs.append(
                    [TextPart(text="Reference."), VQPart(codes=ref_codes)],
                    add_end=True,
                    speaker=0,
                )
            cs.append([TextPart(text=t)], add_end=False, speaker=0)
            return cs.encode_for_inference(tokenizer, num_codebooks=num_codebooks)

        bench(run, label=f"full pipeline ({label}, {len(text)} chars)")

    # Also measure just the encode step (no ContentSequence setup)
    if ref_codes is not None:
        print()
        cs = ContentSequence(modality="interleave")
        cs.append(
            [TextPart(text="Reference."), VQPart(codes=ref_codes)],
            add_end=True,
            speaker=0,
        )
        cs.append([TextPart(text=texts["medium"])], add_end=False, speaker=0)

        def encode_only():
            return cs.encode(tokenizer, add_shift=False)

        bench(encode_only, label="encode() only (medium, with ref)")


def bench_resampler():
    print("\n--- torchaudio Resampler creation ---")
    try:
        import torchaudio
    except ImportError:
        print("  (skipped — torchaudio not available)")
        return

    # Uncached — new object each time
    def create_new():
        return torchaudio.transforms.Resample(orig_freq=44100, new_freq=24000)

    bench(create_new, label="Resample() new object each call")

    # Cached — dict lookup
    cache = {}

    def create_cached():
        key = (44100, 24000)
        if key not in cache:
            cache[key] = torchaudio.transforms.Resample(
                orig_freq=key[0], new_freq=key[1]
            )
        return cache[key]

    # Prime cache
    create_cached()
    bench(create_cached, label="Resample() cached dict lookup")


def main():
    parser = argparse.ArgumentParser(description="Encoding pipeline micro-benchmarks")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/openaudio-s1-mini",
        help="Model checkpoint path (for tokenizer and config)",
    )
    parser.add_argument("-n", type=int, default=200, help="Iterations per benchmark")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        print(f"Checkpoint not found: {checkpoint}", file=sys.stderr)
        print("Run from the fish-speech/ directory.", file=sys.stderr)
        sys.exit(1)

    # Load tokenizer
    from fish_speech.tokenizer import FishTokenizer

    tokenizer = FishTokenizer.from_pretrained(str(checkpoint))
    print(f"Loaded tokenizer from {checkpoint}")

    # Load model config for num_codebooks
    from fish_speech.models.text2semantic.llama import DualARTransformer

    model = DualARTransformer.from_pretrained(str(checkpoint), load_weights=False)
    num_codebooks = model.config.num_codebooks
    print(f"num_codebooks: {num_codebooks}")

    texts = {
        "short": "Hello, how are you today?",
        "medium": (
            "The quick brown fox jumps over the lazy dog. "
            "Pack my box with five dozen liquor jugs."
        ),
        "long": (
            "In a hole in the ground there lived a hobbit. Not a nasty, dirty, wet "
            "hole, filled with the ends of worms and an oozy smell, nor yet a dry, "
            "bare, sandy hole with nothing in it to sit down on or to eat: it was a "
            "hobbit-hole, and that means comfort."
        ),
    }

    # Create fake reference codes to simulate voice cloning prompt
    ref_codes = torch.randint(0, 1024, (num_codebooks, 200), dtype=torch.int)

    bench_tokenizer(tokenizer, texts)
    bench_semantic_lookup(tokenizer)
    bench_encode_for_inference(tokenizer, num_codebooks, texts, ref_codes=ref_codes)
    bench_resampler()

    print("\nDone.")


if __name__ == "__main__":
    main()
