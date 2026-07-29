#!/usr/bin/env python3
"""
Direct model-level streaming TTFB benchmark for Fish Speech.

Compares batch vs streaming generation and tests chunk_size values
to find optimal time-to-first-audio (TTFA).

No server required — loads model directly.

Usage:
    python tools/bench_streaming.py --device cuda:2
    python tools/bench_streaming.py --device cuda:0 --chunk-sizes 1 2 4 8
    python tools/bench_streaming.py --compile  # with torch.compile
"""

import argparse
import io
import time
from pathlib import Path

import numpy as np
import pyrootutils

pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

import torch
import torchaudio
from loguru import logger

from fish_speech.content_sequence import ContentSequence, TextPart, VQPart
from fish_speech.models.dac.inference import load_model as load_decoder_model
from fish_speech.models.text2semantic.inference import (
    generate,
    generate_streaming,
    init_model,
)
from fish_speech.utils import autocast_exclude_mps
from fish_speech.utils.file import (
    AUDIO_EXTENSIONS,
    audio_to_bytes,
    list_files,
    read_ref_text,
)

PROMPTS = {
    "short": "How are you doing today?",
    "medium": (
        "The quick brown fox jumps over the lazy dog. "
        "Pack my box with five dozen liquor jugs."
    ),
    "long": (
        "In a hole in the ground there lived a hobbit. Not a nasty, dirty, "
        "wet hole, filled with the ends of worms and an oozy smell, nor yet "
        "a dry, bare, sandy hole with nothing in it to sit down on or to eat: "
        "it was a hobbit-hole, and that means comfort."
    ),
}


def load_references(ref_id, decoder_model):
    """Load and encode reference audio clips."""
    ref_folder = Path("references") / ref_id
    ref_audios = list_files(ref_folder, AUDIO_EXTENSIONS, recursive=True, sort=False)

    backends = torchaudio.list_audio_backends()
    backend = "ffmpeg" if "ffmpeg" in backends else "soundfile"

    if hasattr(decoder_model, "spec_transform"):
        sr = decoder_model.spec_transform.sample_rate
    else:
        sr = decoder_model.sample_rate

    prompt_tokens, prompt_texts = [], []
    for ref_audio in ref_audios:
        raw = audio_to_bytes(str(ref_audio))
        waveform, orig_sr = torchaudio.load(io.BytesIO(raw), backend=backend)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if orig_sr != sr:
            waveform = torchaudio.transforms.Resample(orig_sr, sr)(waveform)

        audio_t = waveform.squeeze().to(decoder_model.device)[None, None, :]
        audio_len = torch.tensor(
            [audio_t.shape[2]], device=decoder_model.device, dtype=torch.long
        )
        with torch.no_grad():
            tokens = decoder_model.encode(audio_t, audio_len)[0][0]
        prompt_tokens.append(tokens.cpu())  # Move to CPU to free GPU memory
        prompt_texts.append(read_ref_text(str(ref_audio.with_suffix(".lab"))))
        del audio_t, audio_len
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Move tokens back to LLM device when needed (caller handles this)
    return prompt_tokens, prompt_texts


def encode_input(model, text, prompt_tokens, prompt_texts, device):
    """Build content sequence and encode for inference."""
    seq = ContentSequence(modality="interleave")
    for t, c in zip(prompt_texts, prompt_tokens):
        seq.append([TextPart(text=t), VQPart(codes=c)], add_end=True, speaker=0)
    seq.append([TextPart(text=text)], add_end=False, speaker=0)

    encoded, audio_masks, audio_parts = seq.encode_for_inference(
        model.tokenizer, num_codebooks=model.config.num_codebooks
    )
    return encoded.to(device=device), audio_masks, audio_parts


def dac_decode(decoder_model, codes, precision):
    """Decode VQ codes to audio samples."""
    codes = codes.to(decoder_model.device)
    with autocast_exclude_mps(device_type=decoder_model.device.type, dtype=precision):
        fl = torch.tensor([codes.shape[1]], device=decoder_model.device)
        return decoder_model.decode(indices=codes[None], feature_lengths=fl)[
            0
        ].squeeze()


def bench_batch(
    model,
    decode_one_token,
    decoder_model,
    precision,
    encoded,
    audio_masks,
    audio_parts,
    save_path=None,
):
    """Time the batch (non-streaming) path: full generate then full DAC decode."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    y = generate(
        model=model,
        prompt=encoded,
        max_new_tokens=0,
        audio_masks=audio_masks,
        audio_parts=audio_parts,
        decode_one_token=decode_one_token,
        temperature=0.7,
        top_p=0.7,
        repetition_penalty=1.2,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_gen = time.perf_counter() - t0

    prompt_len = encoded.size(1)
    codes = y[1:, prompt_len:-1].clone()
    del y
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t_dac0 = time.perf_counter()
    audio = dac_decode(decoder_model, codes, precision)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_dac = time.perf_counter() - t_dac0

    if hasattr(decoder_model, "spec_transform"):
        sr = decoder_model.spec_transform.sample_rate
    else:
        sr = decoder_model.sample_rate
    audio_dur = audio.numel() / sr

    if save_path:
        import soundfile as sf

        sf.write(save_path, audio.float().detach().cpu().numpy(), sr)
        logger.info(f"Saved batch audio to {save_path}")

    return {
        "mode": "batch",
        "tokens": codes.size(1),
        "t_gen_ms": t_gen * 1000,
        "t_dac_ms": t_dac * 1000,
        "ttfa_ms": (t_gen + t_dac) * 1000,
        "t_total_ms": (t_gen + t_dac) * 1000,
        "audio_s": audio_dur,
        "rtf": (t_gen + t_dac) / audio_dur if audio_dur > 0 else float("inf"),
    }


def bench_stream(
    model,
    decode_one_token,
    decoder_model,
    precision,
    encoded,
    audio_masks,
    audio_parts,
    chunk_size,
    overlap=0,
    save_path=None,
):
    """Time the streaming path: yield chunks, DAC-decode each immediately.

    overlap: number of code frames from the previous chunk to prepend as
    context before DAC decode, then trim from the output.  Eliminates
    boundary artifacts caused by the decoder's convolutional receptive field.
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    t_first_codes = None
    t_first_audio = None
    total_tokens = 0
    total_samples = 0
    n_chunks = 0
    pcm_chunks = [] if save_path else None
    prev_codes = None  # rolling context buffer
    chunk_times = []  # wall-clock time each chunk becomes ready

    for codes_chunk in generate_streaming(
        model=model,
        prompt=encoded,
        max_new_tokens=0,
        audio_masks=audio_masks,
        audio_parts=audio_parts,
        decode_one_token=decode_one_token,
        chunk_size=chunk_size,
        temperature=0.7,
        top_p=0.7,
        repetition_penalty=1.2,
    ):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if t_first_codes is None:
            t_first_codes = time.perf_counter() - t0

        total_tokens += codes_chunk.size(1)
        n_chunks += 1

        # Overlap-add: prepend context from previous chunk
        if overlap > 0 and prev_codes is not None:
            ctx = prev_codes[:, -overlap:]
            ctx_frames = ctx.size(1)
            decode_input = torch.cat([ctx, codes_chunk], dim=1)
        else:
            ctx_frames = 0
            decode_input = codes_chunk

        pcm_full = dac_decode(decoder_model, decode_input, precision)

        # Trim the overlap region from the output
        if ctx_frames > 0:
            samples_per_frame = pcm_full.numel() // decode_input.size(1)
            trim = ctx_frames * samples_per_frame
            pcm = pcm_full[trim:]
        else:
            pcm = pcm_full

        # Accumulate context buffer (keep last `overlap` frames)
        if overlap > 0:
            if prev_codes is None:
                prev_codes = codes_chunk.clone()
            else:
                prev_codes = torch.cat([prev_codes, codes_chunk], dim=1)
                if prev_codes.size(1) > overlap:
                    prev_codes = prev_codes[:, -overlap:]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if t_first_audio is None:
            t_first_audio = time.perf_counter() - t0

        total_samples += pcm.numel()
        chunk_times.append(time.perf_counter() - t0)
        if pcm_chunks is not None:
            pcm_chunks.append(pcm.float().detach().cpu().numpy())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_total = time.perf_counter() - t0

    if hasattr(decoder_model, "spec_transform"):
        sr = decoder_model.spec_transform.sample_rate
    else:
        sr = decoder_model.sample_rate
    audio_dur = total_samples / sr if total_samples > 0 else 0

    if save_path and pcm_chunks:
        import soundfile as sf

        audio_out = np.concatenate(pcm_chunks)
        sf.write(save_path, audio_out, sr)
        logger.info(f"Saved stream(cs={chunk_size}) audio to {save_path}")

    # Compute inter-packet gaps
    gaps_ms = []
    for i in range(1, len(chunk_times)):
        gaps_ms.append((chunk_times[i] - chunk_times[i - 1]) * 1000)

    return {
        "mode": f"stream(cs={chunk_size}" + (f",ol={overlap}" if overlap else "") + ")",
        "tokens": total_tokens,
        "chunks": n_chunks,
        "t_first_codes_ms": (t_first_codes or 0) * 1000,
        "ttfa_ms": (t_first_audio or t_total) * 1000,
        "t_total_ms": t_total * 1000,
        "audio_s": audio_dur,
        "rtf": t_total / audio_dur if audio_dur > 0 else float("inf"),
        "gap_min_ms": min(gaps_ms) if gaps_ms else 0,
        "gap_median_ms": sorted(gaps_ms)[len(gaps_ms) // 2] if gaps_ms else 0,
        "gap_max_ms": max(gaps_ms) if gaps_ms else 0,
        "audio_per_chunk_ms": (audio_dur / n_chunks * 1000) if n_chunks > 0 else 0,
    }


def print_header():
    print(
        f"{'Prompt':<8} {'Mode':<20} {'Tok':>4} "
        f"{'TTFA':>8} {'Total':>8} {'RTF':>6} "
        f"{'Gap med':>8} {'Gap max':>8} {'Audio/ch':>9}"
    )
    print("-" * 95)


def print_row(label, r):
    ttfa = f"{r['ttfa_ms']:.0f}ms"
    total = f"{r['t_total_ms']:.0f}ms"
    rtf = f"{r['rtf']:.3f}"
    if "gap_median_ms" in r and r.get("chunks", 0) > 1:
        gap_med = f"{r['gap_median_ms']:.0f}ms"
        gap_max = f"{r['gap_max_ms']:.0f}ms"
        audio_ch = f"{r['audio_per_chunk_ms']:.0f}ms"
    else:
        gap_med = gap_max = audio_ch = "—"
    print(
        f"{label:<8} {r['mode']:<20} {r['tokens']:>4} "
        f"{ttfa:>8} {total:>8} {rtf:>6} "
        f"{gap_med:>8} {gap_max:>8} {audio_ch:>9}"
    )


def main():
    parser = argparse.ArgumentParser(description="Streaming TTFB benchmark")
    parser.add_argument("--device", default="cuda:2", help="Device for all models")
    parser.add_argument(
        "--checkpoint", default="checkpoints/openaudio-s1-mini", type=Path
    )
    parser.add_argument("--decoder-checkpoint", default=None, type=Path)
    parser.add_argument("--reference-id", default="scottish-felix-en-1clip")
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--chunk-sizes", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument(
        "--prompts",
        nargs="+",
        choices=list(PROMPTS.keys()),
        default=list(PROMPTS.keys()),
    )
    parser.add_argument("-n", "--iterations", type=int, default=3)
    parser.add_argument("-w", "--warmup", type=int, default=1)
    parser.add_argument(
        "--overlap",
        type=int,
        default=0,
        help="Overlap frames for DAC decode context (0=off, try 3-8 to fix artifacts)",
    )
    parser.add_argument(
        "--save-audio",
        type=str,
        default=None,
        help="Directory to save WAV files for listening (e.g. temp/bench_audio)",
    )
    args = parser.parse_args()

    precision = torch.half if args.half else torch.bfloat16

    decoder_ckpt = args.decoder_checkpoint or (args.checkpoint / "codec.pth")

    # ---- Load models ----
    logger.info(f"Loading LLM from {args.checkpoint} on {args.device}")
    model, decode_one_token = init_model(
        args.checkpoint, args.device, precision, compile=args.compile
    )
    # Set up KV cache with reduced seq_len to save memory
    # (8192 default eats ~7.5GB; 2048 is plenty for bench prompts)
    bench_max_seq = min(2048, model.config.max_seq_len)
    with torch.device(args.device):
        model.setup_caches(
            max_batch_size=1,
            max_seq_len=bench_max_seq,
            dtype=precision,
        )
    model._cache_setup_done = True
    # Temporarily override config so generate() respects our cache size
    original_max_seq = model.config.max_seq_len
    model.config.max_seq_len = bench_max_seq

    logger.info(f"Loading DAC decoder from {decoder_ckpt} on {args.device}")
    decoder_model = load_decoder_model(
        config_name="modded_dac_vq",
        checkpoint_path=str(decoder_ckpt),
        device=args.device,
    )

    if hasattr(decoder_model, "spec_transform"):
        sr = decoder_model.spec_transform.sample_rate
    else:
        sr = decoder_model.sample_rate
    logger.info(f"DAC sample rate: {sr}")

    # ---- Load references ----
    logger.info(f"Encoding reference: {args.reference_id}")
    prompt_tokens, prompt_texts = load_references(args.reference_id, decoder_model)
    logger.info(f"Reference clips: {len(prompt_tokens)}")

    # ---- Warmup ----
    logger.info(f"Warming up ({args.warmup} pass{'es' if args.warmup > 1 else ''})...")
    warmup_encoded, warmup_am, warmup_ap = encode_input(
        model, "Warmup sentence.", prompt_tokens, prompt_texts, args.device
    )
    for _ in range(args.warmup):
        # Warmup both paths
        _ = generate(
            model=model,
            prompt=warmup_encoded,
            max_new_tokens=0,
            audio_masks=warmup_am,
            audio_parts=warmup_ap,
            decode_one_token=decode_one_token,
            temperature=0.7,
            top_p=0.7,
            repetition_penalty=1.2,
        )
        for _ in generate_streaming(
            model=model,
            prompt=warmup_encoded,
            max_new_tokens=0,
            audio_masks=warmup_am,
            audio_parts=warmup_ap,
            decode_one_token=decode_one_token,
            chunk_size=4,
            temperature=0.7,
            top_p=0.7,
            repetition_penalty=1.2,
        ):
            pass
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    logger.info("Warmup complete.\n")

    # ---- Benchmark ----
    audio_dir = None
    if args.save_audio:
        audio_dir = Path(args.save_audio)
        audio_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {args.device} | Compile: {args.compile} | Precision: {precision}")
    print(f"Reference: {args.reference_id} | Iterations: {args.iterations}")
    if audio_dir:
        print(f"Saving audio to: {audio_dir}")
    print()

    for prompt_label in args.prompts:
        text = PROMPTS[prompt_label]
        encoded, am, ap = encode_input(
            model, text, prompt_tokens, prompt_texts, args.device
        )

        print(f"=== {prompt_label.upper()} ({len(text)} chars) ===")
        print(f'    "{text[:70]}{"..." if len(text) > 70 else ""}"')
        print()
        print_header()

        # --- Batch ---
        batch_results = []
        for i in range(args.iterations):
            try:
                save = (
                    str(audio_dir / f"{prompt_label}_batch.wav")
                    if audio_dir and i == args.iterations - 1
                    else None
                )
                batch_results.append(
                    bench_batch(
                        model,
                        decode_one_token,
                        decoder_model,
                        precision,
                        encoded,
                        am,
                        ap,
                        save_path=save,
                    )
                )
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" in str(e).lower():
                    if i == 0:
                        print_row(
                            prompt_label,
                            {
                                "mode": "batch",
                                "tokens": 0,
                                "ttfa_ms": float("nan"),
                                "t_total_ms": float("nan"),
                                "audio_s": 0,
                                "rtf": float("nan"),
                            },
                        )
                        logger.warning("Batch DAC decode OOM — skipping batch")
                    torch.cuda.empty_cache()
                    break
                raise
        if batch_results:
            batch_results.sort(key=lambda r: r["ttfa_ms"])
            mid = batch_results[len(batch_results) // 2]
            print_row(prompt_label, mid)

        # --- Streaming at each chunk_size ---
        for cs in args.chunk_sizes:
            stream_results = []
            for i in range(args.iterations):
                save = (
                    str(audio_dir / f"{prompt_label}_stream_cs{cs}.wav")
                    if audio_dir and i == args.iterations - 1
                    else None
                )
                stream_results.append(
                    bench_stream(
                        model,
                        decode_one_token,
                        decoder_model,
                        precision,
                        encoded,
                        am,
                        ap,
                        chunk_size=cs,
                        overlap=args.overlap,
                        save_path=save,
                    )
                )
            stream_results.sort(key=lambda r: r["ttfa_ms"])
            mid = stream_results[len(stream_results) // 2]
            print_row("", mid)

        print()


if __name__ == "__main__":
    main()
