#!/usr/bin/env python3
"""Local HTTP inference server for the Gliss OpenUtau "Compute pitch" plugin.

The plugin sends selected notes as a Mode2 UST; this server reuses Gliss's own
UST -> PBIR conversion and inference, then returns one 64-point pitch contour
per note (cents are computed on the plugin side).

Start:
    python server/gliss_server.py --ckpt gliss_v0.1.0_alpha1_v53.pt --device cpu
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
for path in (SRC_DIR, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch

import gliss_infer
from gliss_infer import JA_PRESETS, ZH_PRESETS, _detect_lang_from_pbir, load_gliss_v5_checkpoint
from infer_gliss_v5 import predict_song_with_gliss_v5
from pbir import build_note_evaluation_grid_ms, ust_to_pbir_doc

VERSION = 1
MAX_BODY = 8 * 1024 * 1024
LANGS = ("auto", "zh", "ja")
REGULARIZE_MODES = ("10ms_clean", "none")

# Resident model (kept as infer_pbir's keyword-only fallback) plus the
# multi-worker pool. Tests replace infer_pbir with a stub and reconfigure
# MODELS / _sem / WORKERS themselves.
_model = None
_device: Optional[torch.device] = None
_ckpt_path: Optional[Path] = None
WORKERS = 1
MODELS: list = []          # loaded model instances, index == worker slot
_ACTIVE = set()            # worker slots currently in the round-robin
_sem = threading.Semaphore(WORKERS)
_lock = threading.Lock()
_model_idx = 0


def _pick_model():
    """Round-robin pick of an active loaded model instance."""
    global _model_idx
    with _lock:
        # Skip retired slots until we land on an active one.
        attempts = 0
        while _model_idx not in _ACTIVE and attempts < len(MODELS):
            _model_idx = (_model_idx + 1) % len(MODELS)
            attempts += 1
        if not MODELS or _model_idx not in _ACTIVE:
            raise RuntimeError("No active inference workers available")
        model = MODELS[_model_idx]
        _model_idx = (_model_idx + 1) % len(MODELS)
    return model


def _load_worker(device: torch.device, ckpt_path: Path) -> Any:
    """Load one model instance into the pool."""
    model, meta = load_gliss_v5_checkpoint(ckpt_path, device=device, strict=True)
    model.eval()
    return model


def _adjust_workers(target: int) -> int:
    """Grow or shrink the active worker pool to `target`. Returns the new count."""
    global WORKERS, _sem
    if target < 1:
        raise RequestError("bad_request", "workers must be >= 1")
    if _ckpt_path is None or _device is None:
        raise RequestError("server_error", "Server not fully initialized")
    with _lock:
        # Grow: load new models and activate them.
        while len(_ACTIVE) < target:
            model = _load_worker(_device, _ckpt_path)
            slot = len(MODELS)
            MODELS.append(model)
            _ACTIVE.add(slot)
            _sem.release()  # one more permit for the new worker
        # Shrink: retire excess active slots (models stay loaded to avoid CUDA
        # teardown races, they just leave the round-robin).
        while len(_ACTIVE) > target:
            retire = max(_ACTIVE)
            _ACTIVE.discard(retire)
        # NOTE: We cannot take semaphore permits back, so shrinking only
        # prevents new work from being assigned to retired slots; in-flight
        # calls may briefly exceed the new target until they release.
        WORKERS = len(_ACTIVE)
        return WORKERS


class RequestError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def resolve_device(name: str) -> torch.device:
    if name == "directml":
        try:
            import torch_directml
        except ImportError as exc:
            raise RuntimeError("--device directml requires torch-directml on Windows x64; use the DirectML package or install torch-directml==0.2.5.dev240914.") from exc
        return torch_directml.device()
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available in this PyTorch environment.")
    dev_str = "cuda" if (name == "auto" and torch.cuda.is_available()) or name == "cuda" else "cpu"
    return torch.device(dev_str)


def infer_pbir(
    base_doc: Dict[str, Any],
    *,
    lang: str,
    preset: str,
    steps: int,
    seed: int,
    tension: Optional[float],
    cfg: Optional[float],
    regularize: str,
    device: Optional[torch.device] = None,
    model: Optional[Any] = None,
) -> Dict[str, Any]:
    """Module-level wrapper around Gliss inference, so it can be monkeypatched."""
    model = model or _model
    if model is None:
        raise RuntimeError("Model is not loaded")
    if lang == "zh":
        preset_name = preset or "balanced"
        if preset_name not in ZH_PRESETS:
            raise ValueError(f"Unknown ZH preset '{preset_name}'. Choose from {list(ZH_PRESETS)}")
        ten_v, temp_v, cfg_s, st_temp, c_weights = ZH_PRESETS[preset_name]
    else:
        preset_name = preset or "ratio2"
        if preset_name not in JA_PRESETS:
            raise ValueError(f"Unknown JA preset '{preset_name}'. Choose from {list(JA_PRESETS)}")
        ten_v, temp_v, cfg_s, st_temp, c_weights = JA_PRESETS[preset_name]
    if tension is not None:
        ten_v = float(tension)
    if cfg is not None:
        cfg_s = float(cfg)
    return predict_song_with_gliss_v5(
        model=model,
        pbir_doc=base_doc,
        lang=lang,
        neume_doc=None,
        n_steps=int(steps),
        cfg_scale=cfg_s,
        temperature=temp_v,
        tension=ten_v,
        style_temp=st_temp,
        t0_bridge=0.0,
        vib_boost=0.0,
        zh_ornament_boost=0.0,
        use_score_prosody=False,
        regularize_mode=regularize,
        corpus_weights=c_weights,
        seed=int(seed),
        device=device or _device,
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _as_finite_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("must be a number or null")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError("must be finite")
    return out


def validate_request(payload: Any) -> Dict[str, Any]:
    """Validate all curated args. Raises RequestError('bad_request', ...)."""
    if not isinstance(payload, dict):
        raise RequestError("bad_request", "Request body must be a JSON object")
    if "version" in payload and payload["version"] != VERSION:
        raise RequestError("bad_request", f"Unsupported version: {payload['version']}")

    lang = payload.get("lang", "auto")
    if lang not in LANGS:
        raise RequestError("bad_request", f"lang must be one of {list(LANGS)}")

    preset = payload.get("preset", "")
    if preset is None:
        preset = ""
    if not isinstance(preset, str):
        raise RequestError("bad_request", "preset must be a string")

    steps = payload.get("steps", 16)
    if not _is_int(steps) or not (4 <= steps <= 128):
        raise RequestError("bad_request", "steps must be an integer in [4, 128]")

    seed = payload.get("seed", 42)
    if not _is_int(seed):
        raise RequestError("bad_request", "seed must be an integer")

    regularize = payload.get("regularize", "10ms_clean")
    if regularize not in REGULARIZE_MODES:
        raise RequestError("bad_request", f"regularize must be one of {list(REGULARIZE_MODES)}")

    try:
        tension = _as_finite_float(payload.get("tension"))
        cfg = _as_finite_float(payload.get("cfg"))
    except (ValueError, TypeError) as exc:
        raise RequestError("bad_request", f"Invalid numeric argument: {exc}") from exc
    if tension is not None and not (0.4 <= tension <= 1.8):
        raise RequestError("bad_request", "tension must be in [0.4, 1.8] or null")
    if cfg is not None and not (0.5 <= cfg <= 4.0):
        raise RequestError("bad_request", "cfg must be in [0.5, 4.0] or null")

    ust = payload.get("ust")
    if not isinstance(ust, str) or not ust.strip():
        raise RequestError("bad_request", "ust must be a non-empty string")

    return {
        "lang": lang,
        "preset": preset,
        "steps": steps,
        "seed": seed,
        "tension": tension,
        "cfg": cfg,
        "regularize": regularize,
        "ust": ust,
    }


def _is_silence(note: Dict[str, Any]) -> bool:
    return str(note.get("cat", "")) in ("rest", "breath_exit") or str(note.get("lyric", "")).strip().upper() == "R"


def _write_ust(text: str, lang: str) -> Path:
    prefix = f"gliss_{lang.upper()}_"
    with tempfile.NamedTemporaryFile(
        mode="w", prefix=prefix, suffix=".ust", delete=False, encoding="utf-8", newline="\n"
    ) as handle:
        path = Path(handle.name)
        try:
            handle.write(text)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return path


def run_inference(req: Dict[str, Any]) -> Dict[str, Any]:
    """Probe language, convert UST, run inference and build the JSON response."""
    probe_lang = "ja" if req["lang"] == "ja" else "zh"
    probe_path = _write_ust(req["ust"], probe_lang)
    try:
        probe_doc = ust_to_pbir_doc(probe_path, lang=probe_lang)
    finally:
        probe_path.unlink(missing_ok=True)

    lang = _detect_lang_from_pbir(probe_doc) if req["lang"] == "auto" else req["lang"]
    valid_presets = ZH_PRESETS if lang == "zh" else JA_PRESETS
    preset = req["preset"]
    if preset and preset not in valid_presets:
        raise RequestError(
            "bad_request",
            f"Preset '{preset}' is not valid for {lang}. Choose from {list(valid_presets)}",
        )
    ust_path = _write_ust(req["ust"], lang)
    try:
        base_doc = ust_to_pbir_doc(ust_path, lang=lang)
        if not any(not _is_silence(n) for n in base_doc.get("notes", [])):
            raise RequestError("bad_request", "Input UST contains 0 voiced singing notes")
        model = _pick_model()
        pred_doc = infer_pbir(
            base_doc,
            lang=lang,
            preset=req["preset"],
            steps=req["steps"],
            seed=req["seed"],
            tension=req["tension"],
            cfg=req["cfg"],
            regularize=req["regularize"],
            model=model,
        )
    finally:
        ust_path.unlink(missing_ok=True)

    notes = []
    for index, note in enumerate(pred_doc.get("notes", [])):
        contour = note.get("pitch_contour_64")
        grid = build_note_evaluation_grid_ms(int(note["dur_ms"]), 64).tolist() if contour is not None else None
        notes.append(
            {
                "index": index,
                "dur_ms": int(note["dur_ms"]),
                "length_ticks": int(note["length_ticks"]),
                "pitch_contour_64": [float(v) for v in contour] if contour is not None else None,
                "grid_tau_ms": [float(v) for v in grid] if grid is not None else None,
            }
        )
    return {"version": VERSION, "lang": lang, "preset": req["preset"] or ("balanced" if lang == "zh" else "ratio2"), "notes": notes}


class GlissHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, status: int, obj: Dict[str, Any]) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, code: str, message: str) -> None:
        self._send_json(status, {"error": {"code": code, "message": message}})

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "version": VERSION, "workers": WORKERS})
        elif self.path == "/workers":
            self._send_json(200, {"workers": WORKERS})
        else:
            self._error(404, "not_found", "Unknown path")

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/workers":
            try:
                length = int(self.headers.get("Content-Length", ""))
            except (TypeError, ValueError):
                self.close_connection = True
                self._error(400, "bad_request", "Missing or invalid Content-Length")
                return
            if length <= 0 or length > MAX_BODY:
                self.close_connection = True
                self._error(400, "bad_request", f"Body length must be in (0, {MAX_BODY}]")
                return
            old_timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(5.0)
                try:
                    raw_body = self.rfile.read(length)
                except socket.timeout:
                    self.close_connection = True
                    self._error(400, "bad_request", "Timed out reading request body")
                    return
            finally:
                self.connection.settimeout(old_timeout)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._error(400, "bad_request", "Malformed JSON body")
                return
            workers = payload.get("workers")
            if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
                self._error(400, "bad_request", "workers must be an integer >= 1")
                return
            try:
                new_count = _adjust_workers(workers)
            except RequestError as exc:
                self._error(400, exc.code, exc.message)
                return
            except Exception as exc:  # model load failure etc.
                traceback.print_exc(file=sys.stderr)
                self._error(500, "infer_failed", str(exc))
                return
            self._send_json(200, {"workers": new_count, "message": f"Worker pool set to {new_count}"})
            return
        if self.path != "/infer":
            self.close_connection = True
            self._error(404, "not_found", "Unknown path")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except (TypeError, ValueError):
            self.close_connection = True
            self._error(400, "bad_request", "Missing or invalid Content-Length")
            return
        if length <= 0 or length > MAX_BODY:
            self.close_connection = True
            self._error(400, "bad_request", f"Body length must be in (0, {MAX_BODY}]")
            return
        old_timeout = self.connection.gettimeout()
        try:
            self.connection.settimeout(5.0)
            try:
                raw_body = self.rfile.read(length)
            except socket.timeout:
                self.close_connection = True
                self._error(400, "bad_request", "Timed out reading request body")
                return
        finally:
            self.connection.settimeout(old_timeout)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._error(400, "bad_request", "Malformed JSON body")
            return
        try:
            req = validate_request(payload)
        except RequestError as exc:
            self._error(400, exc.code, exc.message)
            return

        if not _sem.acquire(timeout=1.0):
            self._error(409, "server_busy", "All workers are busy; try again shortly")
            return
        try:
            result = run_inference(req)
            self._send_json(200, result)
        except RequestError as exc:
            self._error(400, exc.code, exc.message)
        except Exception as exc:  # inference / IO failures
            traceback.print_exc(file=sys.stderr)
            self._error(500, "infer_failed", str(exc))
        finally:
            _sem.release()

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("[Gliss HTTP] " + (fmt % args) + "\n")


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Gliss inference HTTP server for OpenUtau")
    parser.add_argument("--ckpt", type=Path, required=True, help="Gliss v5 checkpoint (.pt)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "directml"], default="auto")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel model workers (default 1; min 1)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    if not args.ckpt.is_file():
        parser.error(f"Checkpoint not found: {args.ckpt}")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    try:
        import pypinyin  # noqa: F401
    except ImportError:
        print("[Gliss] Missing dependency 'pypinyin'. Install with: pip install pypinyin", file=sys.stderr)
        sys.exit(2)

    global _model, _device, _ckpt_path, WORKERS, MODELS, _ACTIVE, _sem, _model_idx
    _device = resolve_device(args.device)
    _ckpt_path = args.ckpt
    WORKERS = args.workers
    _ACTIVE = set(range(WORKERS))
    _sem = threading.Semaphore(WORKERS)
    _model_idx = 0
    print(f"[Gliss] Loading checkpoint {args.ckpt.name} on {_device} (workers={WORKERS})...", flush=True)
    MODELS = []
    meta = None
    for i in range(WORKERS):
        model, meta = load_gliss_v5_checkpoint(args.ckpt, device=_device, strict=True)
        model.eval()
        MODELS.append(model)
        print(f"[Gliss] Loaded worker {i + 1}/{WORKERS}", flush=True)
    if WORKERS == 1:
        torch.set_num_threads(1)
    print(f"[Gliss] Loaded arch={meta.get('arch_version')} (epoch={meta.get('epoch')})", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), GlissHandler)
    print(f"[Gliss] Serving at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
