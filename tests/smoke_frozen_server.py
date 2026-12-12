#!/usr/bin/env python3
"""Exercise a frozen server with a real checkpoint and two sung notes."""
import argparse
import json
import math
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

UST = (
    "[#SETTING]\nTempo=120\n"
    "[#0]\nLyric=あ\nNoteNum=60\nLength=480\n"
    "[#1]\nLyric=い\nNoteNum=62\nLength=480\n"
    "[#TRACKEND]\n"
)


def ephemeral_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def request(url, payload=None, timeout=5):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=timeout) as response:
        return json.load(response)


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "directml"], default="cpu")
    args = parser.parse_args()
    port = ephemeral_port()
    base_url = f"http://127.0.0.1:{port}"
    failed = True

    with tempfile.TemporaryDirectory(prefix="gliss-smoke-") as temp_dir:
        log_path = Path(temp_dir) / "server.log"
        with log_path.open("w+", encoding="utf-8") as log:
            process = subprocess.Popen(
                [
                    str(args.server.resolve()), "--ckpt", str(args.ckpt.resolve()),
                    "--device", args.device, "--host", "127.0.0.1", "--port", str(port),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                deadline = time.monotonic() + 180
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f"Server exited during startup with code {process.returncode}")
                    try:
                        health = request(f"{base_url}/health")
                        if health.get("status") == "ok" and health.get("version") == 1:
                            break
                    except (OSError, ValueError):
                        pass
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Server did not become healthy within 180 seconds")
                    time.sleep(1)

                result = request(
                    f"{base_url}/infer",
                    {
                        "version": 1, "lang": "ja", "preset": "ratio2", "steps": 4,
                        "seed": 42, "tension": None, "cfg": None,
                        "regularize": "10ms_clean", "ust": UST,
                    },
                    timeout=240,
                )
                notes = result.get("notes", [])
                assert len(notes) == 2, f"Expected two notes, got {len(notes)}"
                for index, note in enumerate(notes):
                    contour = note.get("pitch_contour_64")
                    grid = note.get("grid_tau_ms")
                    assert isinstance(contour, list) and len(contour) == 64, f"Bad contour for note {index}"
                    assert isinstance(grid, list) and len(grid) == 64, f"Bad grid for note {index}"
                    assert all(isinstance(value, (int, float)) and math.isfinite(value) for value in contour + grid)
                failed = False
                print("Frozen-server smoke test passed: health plus two 64-point inference contours.")
            finally:
                stop(process)
                log.flush()
                if failed:
                    print("\n--- Gliss server log ---")
                    print(log_path.read_text(encoding="utf-8", errors="replace"))


if __name__ == "__main__":
    main()
