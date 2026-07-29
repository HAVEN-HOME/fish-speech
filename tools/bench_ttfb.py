#!/usr/bin/env python3
"""
Streaming TTFB (Time-To-First-Byte) benchmark for Fish Speech API.

Measures steady-state latencies (post-initialization) for streaming playback:
  - TTFB:  time from request sent to first byte of HTTP response body
  - TTFA:  time from request sent to first audio *segment* (after WAV header)
  - Total: time from request sent to last byte received

Warmup/compilation time is excluded — the server must already be initialized
and the model compiled before running this benchmark. The first request per
prompt length is a warmup (discarded) to fill caches, then timed iterations
measure consistent steady-state performance.

Run against a live server:
    python tools/bench_ttfb.py --url http://127.0.0.1:8080/api/v1/haven/tts/synthesize

Compare before/after optimizations:
    # 1. Run with current (optimized) code
    python tools/bench_ttfb.py -o results_after.json

    # 2. Stash changes and restart server with original code
    git stash && <restart server>
    python tools/bench_ttfb.py -o results_before.json

    # 3. Compare
    python tools/bench_ttfb.py --compare results_before.json results_after.json
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import urllib.request
import urllib.error


# ---------------------------------------------------------------------------
# Test sentences — short / medium / long to show how TTFB scales with input
# ---------------------------------------------------------------------------
PROMPTS = {
    "short": "Hello, how are you today?",
    "medium": (
        "The quick brown fox jumps over the lazy dog. "
        "Pack my box with five dozen liquor jugs."
    ),
    "long": (
        "In a hole in the ground there lived a hobbit. Not a nasty, dirty, wet hole, "
        "filled with the ends of worms and an oozy smell, nor yet a dry, bare, sandy "
        "hole with nothing in it to sit down on or to eat: it was a hobbit-hole, and "
        "that means comfort. It had a perfectly round door like a porthole, painted "
        "green, with a shiny yellow brass knob in the exact middle."
    ),
}

DEFAULT_URL = "http://127.0.0.1:8080/api/v1/haven/tts/synthesize"
DEFAULT_REF_ID = "scottish-felix-en"


def make_request_body(text: str, reference_id: str) -> bytes:
    return json.dumps(
        {
            "text": text,
            "reference_id": reference_id,
            "format": "wav",
            "streaming": True,
            "chunk_length": 150,
            "use_memory_cache": "on",
        }
    ).encode()


def run_one(
    url: str, text: str, reference_id: str, save_path: str | None = None
) -> dict:
    """Fire a single streaming TTS request and return timing dict."""
    body = make_request_body(text, reference_id)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t_start = time.perf_counter()

    resp = urllib.request.urlopen(req, timeout=60)
    t_first_byte = time.perf_counter()

    # Read chunked response — first meaningful chunk after WAV header is audio
    total_bytes = 0
    chunk_count = 0
    t_first_audio = None
    audio_buf = [] if save_path else None

    while True:
        chunk = resp.read(4096)
        if not chunk:
            break
        total_bytes += len(chunk)
        chunk_count += 1
        if audio_buf is not None:
            audio_buf.append(chunk)
        # WAV header is 44 bytes; first chunk containing >44 bytes has audio
        if t_first_audio is None and total_bytes > 44:
            t_first_audio = time.perf_counter()

    t_end = time.perf_counter()

    if t_first_audio is None:
        t_first_audio = t_end

    if save_path and audio_buf:
        with open(save_path, "wb") as f:
            for b in audio_buf:
                f.write(b)

    return {
        "ttfb_ms": (t_first_byte - t_start) * 1000,
        "ttfa_ms": (t_first_audio - t_start) * 1000,
        "total_ms": (t_end - t_start) * 1000,
        "bytes": total_bytes,
        "chunks": chunk_count,
    }


def percentile(data: list[float], p: int) -> float:
    """Simple percentile (nearest-rank)."""
    if not data:
        return 0.0
    k = max(0, min(int(len(data) * p / 100 + 0.5) - 1, len(data) - 1))
    return sorted(data)[k]


def run_suite(
    url: str,
    reference_id: str,
    iterations: int,
    warmup: int,
    prompts: dict[str, str],
    save_audio_dir: str | None = None,
) -> dict:
    """Run the full benchmark suite and return structured results."""

    results = {}
    for label, text in prompts.items():
        # Warmup runs (not recorded)
        for _ in range(warmup):
            try:
                run_one(url, text, reference_id)
            except Exception as e:
                print(f"  warmup error ({label}): {e}", file=sys.stderr)

        timings = []
        for i in range(iterations):
            try:
                # Save audio from last iteration of each prompt
                save_path = None
                if save_audio_dir and i == iterations - 1:
                    save_path = f"{save_audio_dir}/{label}.wav"
                t = run_one(url, text, reference_id, save_path=save_path)
                timings.append(t)
                print(
                    f"  [{label}] iter {i + 1}/{iterations}  "
                    f"TTFB={t['ttfb_ms']:.0f}ms  "
                    f"TTFA={t['ttfa_ms']:.0f}ms  "
                    f"total={t['total_ms']:.0f}ms  "
                    f"({t['bytes'] / 1024:.0f} KiB)"
                )
            except Exception as e:
                print(
                    f"  [{label}] iter {i + 1}/{iterations}  ERROR: {e}",
                    file=sys.stderr,
                )

        if not timings:
            results[label] = {"error": "all iterations failed"}
            continue

        def summarize(key):
            vals = [t[key] for t in timings]
            return {
                "min": round(min(vals), 1),
                "median": round(statistics.median(vals), 1),
                "p90": round(percentile(vals, 90), 1),
                "max": round(max(vals), 1),
                "mean": round(statistics.mean(vals), 1),
                "stdev": round(statistics.stdev(vals), 1) if len(vals) > 1 else 0.0,
            }

        results[label] = {
            "text_len": len(text),
            "iterations": len(timings),
            "ttfb_ms": summarize("ttfb_ms"),
            "ttfa_ms": summarize("ttfa_ms"),
            "total_ms": summarize("total_ms"),
            "avg_bytes": round(statistics.mean([t["bytes"] for t in timings])),
        }

    return results


def print_results(results: dict):
    """Pretty-print results table."""
    print()
    print(
        f"{'Prompt':<8} {'Metric':<8} {'Min':>8} {'Median':>8} {'p90':>8} {'Max':>8} {'Mean±σ':>14}"
    )
    print("-" * 70)
    for label, data in results.items():
        if "error" in data:
            print(f"{label:<8} ERROR: {data['error']}")
            continue
        for metric in ["ttfb_ms", "ttfa_ms", "total_ms"]:
            s = data[metric]
            name = metric.replace("_ms", "").upper()
            mean_std = f"{s['mean']:.0f}±{s['stdev']:.0f}"
            print(
                f"{label:<8} {name:<8} {s['min']:>7.0f}  {s['median']:>7.0f}  "
                f"{s['p90']:>7.0f}  {s['max']:>7.0f}  {mean_std:>14}"
            )
        print(f"{'':8} {'bytes':<8} {data['avg_bytes']:>7} avg")
        print()


def compare_results(before_path: str, after_path: str):
    """Load two result files and print a comparison."""
    with open(before_path) as f:
        before = json.load(f)
    with open(after_path) as f:
        after = json.load(f)

    print()
    print(
        f"{'Prompt':<8} {'Metric':<8} {'Before':>10} {'After':>10} {'Δ':>10} {'Change':>10}"
    )
    print("-" * 62)
    for label in before:
        if label not in after:
            continue
        b, a = before[label], after[label]
        if "error" in b or "error" in a:
            continue
        for metric in ["ttfb_ms", "ttfa_ms", "total_ms"]:
            bm = b[metric]["median"]
            am = a[metric]["median"]
            delta = am - bm
            pct = (delta / bm * 100) if bm else 0
            name = metric.replace("_ms", "").upper()
            arrow = "faster" if delta < 0 else "slower"
            print(
                f"{label:<8} {name:<8} {bm:>9.0f}  {am:>9.0f}  "
                f"{delta:>+9.0f}  {abs(pct):>5.1f}% {arrow}"
            )
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Streaming TTFB benchmark for Fish Speech",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="TTS endpoint URL")
    parser.add_argument("--reference-id", default=DEFAULT_REF_ID)
    parser.add_argument(
        "-n",
        "--iterations",
        type=int,
        default=5,
        help="Timed iterations per prompt length (default: 5)",
    )
    parser.add_argument(
        "-w",
        "--warmup",
        type=int,
        default=1,
        help="Warmup iterations per prompt length (default: 1)",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        choices=list(PROMPTS.keys()),
        default=list(PROMPTS.keys()),
        help="Which prompt lengths to test (default: all)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Save results to JSON file for later --compare",
    )
    parser.add_argument(
        "--save-audio",
        type=str,
        default=None,
        help="Directory to save last WAV per prompt length (for listening)",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BEFORE", "AFTER"),
        help="Compare two saved result files instead of running",
    )

    args = parser.parse_args()

    if args.compare:
        compare_results(*args.compare)
        return

    # Quick health check
    try:
        health_url = args.url.rsplit("/", 1)[0] + "/health"
        resp = urllib.request.urlopen(health_url, timeout=15)
        data = json.loads(resp.read())
        if data.get("status") != "ok":
            print(f"Server health check returned: {data}", file=sys.stderr)
            sys.exit(1)
    except Exception as e:
        print(f"Cannot reach server at {args.url}: {e}", file=sys.stderr)
        print("Start the server first (see docs/INTEGRATION.md)", file=sys.stderr)
        sys.exit(1)

    if args.save_audio:
        Path(args.save_audio).mkdir(parents=True, exist_ok=True)

    selected = {k: PROMPTS[k] for k in args.prompts}
    print(f"Benchmarking {args.url}")
    print(f"  reference_id: {args.reference_id}")
    print(f"  iterations: {args.iterations} (+ {args.warmup} warmup)")
    print(f"  prompts: {', '.join(selected.keys())}")
    print()

    results = run_suite(
        url=args.url,
        reference_id=args.reference_id,
        iterations=args.iterations,
        warmup=args.warmup,
        prompts=selected,
        save_audio_dir=args.save_audio,
    )

    print_results(results)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
