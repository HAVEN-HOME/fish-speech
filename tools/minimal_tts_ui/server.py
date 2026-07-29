#!/usr/bin/env python3
"""Serve the minimal TTS UI and proxy low-latency streaming requests."""

from __future__ import annotations

import argparse
import json
import struct
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

UI_DIR = Path(__file__).resolve().parent


def _wav_header(
    sample_rate: int = 44100, channels: int = 1, bits_per_sample: int = 16
) -> bytes:
    # Streaming uses unknown total length up-front; browsers accept a large placeholder.
    block_align = channels * (bits_per_sample // 8)
    byte_rate = sample_rate * block_align
    chunk_size = 0x7FFFFFFF
    data_size = 0x7FFFFFFF
    return b"".join(
        [
            b"RIFF",
            struct.pack("<I", chunk_size),
            b"WAVE",
            b"fmt ",
            struct.pack("<I", 16),  # PCM fmt chunk size
            struct.pack("<H", 1),  # PCM
            struct.pack("<H", channels),
            struct.pack("<I", sample_rate),
            struct.pack("<I", byte_rate),
            struct.pack("<H", block_align),
            struct.pack("<H", bits_per_sample),
            b"data",
            struct.pack("<I", data_size),
        ]
    )


def _one(
    params: dict[str, list[str]], key: str, default: str | None = None
) -> str | None:
    values = params.get(key, [])
    if not values:
        return default
    value = values[0].strip()
    return value if value else default


def _to_int(value: str | None, default: int, *, min_value: int, max_value: int) -> int:
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return max(min_value, min(max_value, parsed))


def _to_float(
    value: str | None, default: float, *, min_value: float, max_value: float
) -> float:
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError:
        return default
    return max(min_value, min(max_value, parsed))


class UIHandler(SimpleHTTPRequestHandler):
    default_api_url = "http://127.0.0.1:8080/api/v1/haven/tts/synthesize"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(UI_DIR), **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/stream-tts":
            self._stream_tts(parsed.query)
            return
        super().do_GET()

    def _stream_tts(self, query: str):
        params = parse_qs(query, keep_blank_values=False)
        text = _one(params, "text")
        if not text:
            self.send_error(
                HTTPStatus.BAD_REQUEST, "Missing required 'text' query parameter."
            )
            return

        payload: dict[str, object] = {
            "text": text,
            "format": "wav",
            "streaming": True,
            "chunk_length": _to_int(
                _one(params, "chunk_length"), default=200, min_value=100, max_value=300
            ),
            "max_new_tokens": _to_int(
                _one(params, "max_new_tokens"),
                default=1024,
                min_value=16,
                max_value=4096,
            ),
            "top_p": _to_float(
                _one(params, "top_p"), default=0.8, min_value=0.1, max_value=1.0
            ),
            "repetition_penalty": _to_float(
                _one(params, "repetition_penalty"),
                default=1.1,
                min_value=0.9,
                max_value=2.0,
            ),
            "temperature": _to_float(
                _one(params, "temperature"), default=0.8, min_value=0.1, max_value=1.0
            ),
            "normalize": (_one(params, "normalize", "true") or "true").lower()
            != "false",
            "use_memory_cache": _one(params, "use_memory_cache", "on"),
        }

        reference_id = _one(params, "reference_id")
        if reference_id:
            payload["reference_id"] = reference_id

        seed_value = _one(params, "seed")
        if seed_value is not None:
            try:
                payload["seed"] = int(seed_value)
            except ValueError:
                pass

        api_url = _one(params, "api_url", self.default_api_url) or self.default_api_url
        headers = {"Content-Type": "application/json"}
        api_key = _one(params, "api_key")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        body = json.dumps(payload).encode("utf-8")
        request = Request(api_url, data=body, headers=headers, method="POST")

        try:
            request_start = time.perf_counter()
            with urlopen(request, timeout=600) as response:
                first_chunk = response.read(8192)
                upstream_ttfb_ms = int((time.perf_counter() - request_start) * 1000)

                self.send_response(response.status)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Upstream-TTFB-Ms", str(upstream_ttfb_ms))
                self.end_headers()

                self.wfile.write(_wav_header())
                if first_chunk:
                    self.wfile.write(first_chunk)
                    self.wfile.flush()

                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            self.send_response(error.code)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(detail.encode("utf-8", errors="replace"))
        except URLError as error:
            message = f"Failed to reach upstream API: {error.reason}"
            self.send_response(HTTPStatus.BAD_GATEWAY)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(message.encode("utf-8"))
        except BrokenPipeError:
            # Browser disconnected during playback; nothing else to do.
            return


def main():
    parser = argparse.ArgumentParser(
        description="Run minimal TTS UI with stream proxy."
    )
    parser.add_argument(
        "--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port", type=int, default=8787, help="Bind port (default: 8787)"
    )
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8080/api/v1/haven/tts/synthesize",
        help="Default upstream TTS API URL",
    )
    args = parser.parse_args()

    UIHandler.default_api_url = args.api_url
    server = ThreadingHTTPServer((args.host, args.port), UIHandler)
    print(
        f"Serving minimal TTS UI on http://{args.host}:{args.port} "
        f"(default API: {args.api_url})"
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
