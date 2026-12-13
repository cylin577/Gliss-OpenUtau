"""Fast HTTP-level tests for gliss_server (no checkpoint load, no GPU)."""
from __future__ import annotations

import http.client
import json
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
import gliss_server  # noqa: E402

UST = (
    "[#SETTING]\nTempo=120\n"
    "[#0]\nLyric=あ\nNoteNum=60\nLength=480\n"
    "[#1]\nLyric=R\nNoteNum=0\nLength=240\n"
    "[#TRACKEND]\n"
)
UST_JA = (
    "[#SETTING]\nTempo=120\n"
    "[#0]\nLyric=あ\nNoteNum=60\nLength=480\n"
    "[#1]\nLyric=い\nNoteNum=62\nLength=480\n"
    "[#2]\nLyric=う\nNoteNum=64\nLength=480\n"
    "[#TRACKEND]\n"
)
PAYLOAD = {
    "version": 1,
    "lang": "auto",
    "preset": "balanced",
    "steps": 16,
    "seed": 42,
    "tension": None,
    "cfg": None,
    "regularize": "10ms_clean",
    "ust": UST,
}


def _stub_infer(base_doc, **kwargs):
    contour = [0.0] * 64
    contour[20] = 3.5
    return {
        "notes": [
            {"dur_ms": 1000, "length_ticks": 480, "pitch_contour_64": contour},
            {"dur_ms": 500, "length_ticks": 240, "pitch_contour_64": None},
        ]
    }


def _slow_stub_infer(base_doc, **kwargs):
    time.sleep(0.05)  # ~50 ms of inference work
    contour = [0.0] * 64
    contour[20] = 3.5
    return {
        "notes": [
            {"dur_ms": 1000, "length_ticks": 480, "pitch_contour_64": contour},
        ]
    }


class GlissServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_infer = gliss_server.infer_pbir
        cls._orig_model = gliss_server._model
        cls._orig_device = gliss_server._device
        cls._orig_ckpt_path = gliss_server._ckpt_path
        cls._orig_workers = gliss_server.WORKERS
        cls._orig_models = gliss_server.MODELS
        cls._orig_active = gliss_server._ACTIVE
        cls._orig_sem = gliss_server._sem
        cls._orig_model_idx = gliss_server._model_idx
        gliss_server.infer_pbir = _stub_infer
        gliss_server._model = None
        gliss_server._device = None
        gliss_server._ckpt_path = None
        gliss_server.WORKERS = 1
        gliss_server.MODELS = [None]
        gliss_server._ACTIVE = {0}
        gliss_server._sem = threading.Semaphore(1)
        gliss_server._lock = threading.Lock()
        gliss_server._model_idx = 0
        cls.httpd = gliss_server.ThreadingHTTPServer(("127.0.0.1", 0), gliss_server.GlissHandler)
        cls.host, cls.port = cls.httpd.server_address[:2]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        gliss_server.infer_pbir = cls._orig_infer
        gliss_server._model = cls._orig_model
        gliss_server._device = cls._orig_device
        gliss_server._ckpt_path = cls._orig_ckpt_path
        gliss_server.WORKERS = cls._orig_workers
        gliss_server.MODELS = cls._orig_models
        gliss_server._ACTIVE = cls._orig_active
        gliss_server._sem = cls._orig_sem
        gliss_server._model_idx = cls._orig_model_idx
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)

    def request(self, method, path, payload=None, raw=None):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=5)
        body = raw if raw is not None else (json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None)
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        data = resp.read().decode("utf-8")
        conn.close()
        return resp.status, json.loads(data)

    def test_health(self):
        status, body = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body, {"status": "ok", "version": 1, "workers": 1})

    def test_directml_missing_module(self):
        with mock.patch.dict(sys.modules, {"torch_directml": None}):
            with self.assertRaisesRegex(RuntimeError, "torch-directml==0.2.5.dev240914"):
                gliss_server.resolve_device("directml")

    def test_directml_device(self):
        fake_directml = mock.Mock()
        fake_directml.device.return_value = "fake-directml-device"
        with mock.patch.dict(sys.modules, {"torch_directml": fake_directml}):
            self.assertEqual(gliss_server.resolve_device("directml"), "fake-directml-device")
        fake_directml.device.assert_called_once_with()

    def test_infer_one_to_one(self):
        status, body = self.request(
            "POST",
            "/infer",
            {
                "version": 1,
                "lang": "auto",
                "preset": "balanced",
                "steps": 16,
                "seed": 42,
                "tension": None,
                "cfg": None,
                "regularize": "10ms_clean",
                "ust": UST,
            },
        )
        self.assertEqual(status, 200, body)
        self.assertEqual(len(body["notes"]), 2)
        self.assertEqual([n["index"] for n in body["notes"]], [0, 1])
        self.assertEqual(len(body["notes"][0]["pitch_contour_64"]), 64)
        self.assertEqual(body["notes"][0]["pitch_contour_64"][20], 3.5)
        self.assertEqual(len(body["notes"][0]["grid_tau_ms"]), 64)
        self.assertLess(body["notes"][0]["grid_tau_ms"][0], 0.0)
        self.assertIsNone(body["notes"][1]["pitch_contour_64"])
        self.assertIsNone(body["notes"][1]["grid_tau_ms"])
        self.assertEqual(body["notes"][1]["length_ticks"], 240)

    def test_auto_detects_ja_and_returns_preset(self):
        status, body = self.request("POST", "/infer", dict(PAYLOAD, ust=UST_JA, preset=""))
        self.assertEqual(status, 200, body)
        self.assertEqual(body["lang"], "ja")
        self.assertEqual(body["preset"], "ratio2")
        status, body = self.request("POST", "/infer", dict(PAYLOAD, ust=UST_JA, preset="ratio3"))
        self.assertEqual(status, 200, body)
        self.assertEqual(body["preset"], "ratio3")

    def test_server_busy(self):
        started = threading.Event()
        release = threading.Event()
        original = gliss_server.infer_pbir

        def delayed(base_doc, **kwargs):
            started.set()
            release.wait(timeout=2)
            return _stub_infer(base_doc, **kwargs)

        gliss_server.infer_pbir = delayed
        outcome = {}

        def first():
            outcome["result"] = self.request("POST", "/infer", dict(PAYLOAD))

        worker = threading.Thread(target=first)
        try:
            worker.start()
            self.assertTrue(started.wait(timeout=2))
            status, body = self.request("POST", "/infer", dict(PAYLOAD))
            self.assertEqual(status, 409)
            self.assertEqual(body["error"]["code"], "server_busy")
        finally:
            release.set()
            worker.join(timeout=3)
            gliss_server.infer_pbir = original
        self.assertEqual(outcome["result"][0], 200)

    def test_preset_invalid_for_detected_language(self):
        status, body = self.request("POST", "/infer", dict(PAYLOAD, ust=UST_JA, preset="balanced"))
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"], "bad_request")
        self.assertIn("balanced", body["error"]["message"])
        self.assertIn("ja", body["error"]["message"])

    def test_invalid_steps(self):
        status, body = self.request("POST", "/infer", {"ust": UST, "steps": 2})
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"], "bad_request")

    def test_bad_json_and_wrong_path(self):
        status, body = self.request("POST", "/infer", raw=b"{not json")
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"], "bad_request")
        status, body = self.request("GET", "/nope")
        self.assertEqual(status, 404)
        self.assertEqual(body["error"]["code"], "not_found")

    def test_wrong_post_path_returns_only_404_and_closes(self):
        body = b'{"not":"a request"}'
        headers = (
            "POST /nope HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: keep-alive\r\n\r\n"
        ).encode("ascii")
        with socket.create_connection((self.host, self.port), timeout=5) as sock:
            sock.settimeout(5)
            sock.sendall(headers + body)
            response = http.client.HTTPResponse(sock, method="POST")
            response.begin()
            self.assertEqual(response.status, 404)
            payload = json.loads(response.read().decode("utf-8"))
            self.assertEqual(payload["error"]["code"], "not_found")
            response.close()
            self.assertEqual(sock.recv(1), b"")


class GlissServerWorkersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._saved = {
            "infer_pbir": gliss_server.infer_pbir,
            "_model": gliss_server._model,
            "_device": gliss_server._device,
            "_ckpt_path": gliss_server._ckpt_path,
            "WORKERS": gliss_server.WORKERS,
            "MODELS": gliss_server.MODELS,
            "_ACTIVE": gliss_server._ACTIVE,
            "_sem": gliss_server._sem,
            "_lock": gliss_server._lock,
            "_model_idx": gliss_server._model_idx,
        }
        gliss_server.WORKERS = 2
        gliss_server.MODELS = [None, None]
        gliss_server._ACTIVE = {0, 1}
        gliss_server._sem = threading.Semaphore(2)
        gliss_server._lock = threading.Lock()
        gliss_server._model_idx = 0
        gliss_server._model = None
        gliss_server._device = "cpu"
        gliss_server._ckpt_path = Path("/fake/checkpoint.pt")
        gliss_server.infer_pbir = _slow_stub_infer
        cls.httpd = gliss_server.ThreadingHTTPServer(("127.0.0.1", 0), gliss_server.GlissHandler)
        cls.host, cls.port = cls.httpd.server_address[:2]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        saved = cls._saved
        gliss_server.infer_pbir = saved["infer_pbir"]
        gliss_server._model = saved["_model"]
        gliss_server._device = saved["_device"]
        gliss_server._ckpt_path = saved["_ckpt_path"]
        gliss_server.WORKERS = saved["WORKERS"]
        gliss_server.MODELS = saved["MODELS"]
        gliss_server._ACTIVE = saved["_ACTIVE"]
        gliss_server._sem = saved["_sem"]
        gliss_server._lock = saved["_lock"]
        gliss_server._model_idx = saved["_model_idx"]
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)

    def request(self, method, path, payload=None, raw=None):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=5)
        body = raw if raw is not None else (json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None)
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        data = resp.read().decode("utf-8")
        conn.close()
        return resp.status, json.loads(data)

    def test_health_reports_workers(self):
        status, body = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body, {"status": "ok", "version": 1, "workers": 2})

    def test_two_concurrent_infers_both_succeed(self):
        outcomes = {}

        def infer(name):
            outcomes[name] = self.request("POST", "/infer", dict(PAYLOAD))

        t1 = threading.Thread(target=infer, args=("a",))
        t2 = threading.Thread(target=infer, args=("b",))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
        self.assertFalse(t1.is_alive(), "worker a did not finish")
        self.assertFalse(t2.is_alive(), "worker b did not finish")
        self.assertEqual(outcomes["a"][0], 200, outcomes["a"])
        self.assertEqual(outcomes["b"][0], 200, outcomes["b"])

    def test_workers_one_409s_on_contention(self):
        saved = {
            "WORKERS": gliss_server.WORKERS,
            "MODELS": gliss_server.MODELS,
            "_sem": gliss_server._sem,
            "infer_pbir": gliss_server.infer_pbir,
        }
        started = threading.Event()
        release = threading.Event()

        def delayed(base_doc, **kwargs):
            started.set()
            release.wait(timeout=2)
            return _stub_infer(base_doc, **kwargs)

        gliss_server.WORKERS = 1
        gliss_server.MODELS = [None]
        gliss_server._sem = threading.Semaphore(1)
        gliss_server._model_idx = 0
        gliss_server.infer_pbir = delayed
        outcome = {}

        def first():
            outcome["result"] = self.request("POST", "/infer", dict(PAYLOAD))

        try:
            worker = threading.Thread(target=first)
            worker.start()
            self.assertTrue(started.wait(timeout=2))
            status, body = self.request("POST", "/infer", dict(PAYLOAD))
            self.assertEqual(status, 409, body)
            self.assertEqual(body["error"]["code"], "server_busy")
        finally:
            release.set()
            worker.join(timeout=3)
            gliss_server.WORKERS = saved["WORKERS"]
            gliss_server.MODELS = saved["MODELS"]
            gliss_server._sem = saved["_sem"]
            gliss_server.infer_pbir = saved["infer_pbir"]
        self.assertEqual(outcome["result"][0], 200)

    def test_get_workers(self):
        status, body = self.request("GET", "/workers")
        self.assertEqual(status, 200, body)
        self.assertEqual(body["workers"], 2)

    def test_post_workers_grow(self):
        fake = object()
        with mock.patch.object(gliss_server, "_load_worker", return_value=fake):
            status, body = self.request("POST", "/workers", {"workers": 4})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["workers"], 4)
        # Health should agree
        status, body = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["workers"], 4)

    def test_post_workers_shrink(self):
        status, body = self.request("POST", "/workers", {"workers": 1})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["workers"], 1)
        status, body = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["workers"], 1)

    def test_post_workers_invalid(self):
        for bad in ({"workers": 0}, {"workers": -1}, {"workers": "two"}, {"workers": 1.5}, {"workers": True}, {}):
            status, body = self.request("POST", "/workers", bad)
            self.assertEqual(status, 400, body)
            self.assertEqual(body["error"]["code"], "bad_request")


if __name__ == "__main__":
    unittest.main()
