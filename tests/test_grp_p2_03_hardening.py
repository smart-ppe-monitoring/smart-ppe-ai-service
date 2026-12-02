"""Regression tests for GRP-P2-03 AI Service Hardening."""

import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import auth as app_auth
from app import live_engine
from app.live_sync import _extract_roi_polygons_from_config


def _load_test_ui_server():
    server_path = Path(__file__).resolve().parent.parent / "test-ui" / "server.py"
    spec = importlib.util.spec_from_file_location("test_ui_server_p2", server_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_auth_blocks_temp_type_tokens(monkeypatch):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding, rsa
    import base64

    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setattr(app_auth, "_get_candidate_rsa_keys", lambda kid, force_jwks=False: [priv.public_key()])

    def _b64u(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")

    def _mint(claims: dict) -> str:
        header = _b64u(json.dumps({"alg": "RS256", "typ": "JWT"}).encode("utf-8"))
        body = _b64u(json.dumps(claims).encode("utf-8"))
        signing_input = f"{header}.{body}".encode("ascii")
        sig = _b64u(priv.sign(signing_input, padding.PKCS1v15(), hashes.SHA256()))
        return f"{header}.{body}.{sig}"

    now = int(time.time())
    temp_tok = _mint({"sub": "u1", "type": "TEMP", "exp": now + 300})
    with pytest.raises(HTTPException) as exc:
        app_auth.verify_jwt_token(temp_tok)
    assert exc.value.status_code == 401

    twofa_tok = _mint({"sub": "u1", "type": "2FA_VERIFICATION", "exp": now + 300})
    with pytest.raises(HTTPException) as exc2:
        app_auth.verify_jwt_token(twofa_tok)
    assert exc2.value.status_code == 401

    ok_tok = _mint({"sub": "u1", "purpose": "ACCESS", "exp": now + 300})
    payload = app_auth.verify_jwt_token(ok_tok)
    assert payload["sub"] == "u1"


def test_update_config_clamps_ai_fps_when_target_fps_lowered():
    sess = live_engine.LiveStreamSession(
        camera_id="CAM-CLAMP",
        source="0",
        target_fps=25.0,
        ai_fps=18.0,
    )
    try:
        sess.update_config(target_fps=10.0)
        assert sess.target_fps == 10.0
        assert sess.ai_fps == 10.0
        assert sess.metrics["ai_fps"] == 10.0
    finally:
        sess._shutdown_evidence_executor()


def test_detector_pool_evicts_lru_idle_model(monkeypatch):
    monkeypatch.setattr(live_engine, "_DETECTOR_POOL_CAP", 2)
    with live_engine._DETECTOR_POOL_LOCK:
        live_engine._DETECTOR_POOL.clear()

    class FakeDetector:
        def __init__(self, model_path, conf, device, imgsz):
            self.model_path = model_path
            self.conf = conf
            self.imgsz = imgsz

        def load(self):
            return self

        def reset_tracker(self):
            pass

    monkeypatch.setattr(live_engine, "Detector", FakeDetector)
    try:
        _, l1 = live_engine._acquire_detector("models/a.pt", 0.5, "cpu", 640)
        assert l1 is not None
        l1.release()
        _, l2 = live_engine._acquire_detector("models/b.pt", 0.5, "cpu", 640)
        assert l2 is not None
        l2.release()

        # Touch a.pt so b.pt becomes LRU
        _, l1_again = live_engine._acquire_detector("models/a.pt", 0.5, "cpu", 640)
        assert l1_again is not None
        l1_again.release()

        # Adding c.pt should evict b.pt (LRU) and retain a.pt + c.pt
        _, l3 = live_engine._acquire_detector("models/c.pt", 0.5, "cpu", 640)
        assert l3 is not None
        l3.release()

        with live_engine._DETECTOR_POOL_LOCK:
            pooled_names = [Path(k).name for k, _d, _lk in live_engine._DETECTOR_POOL]
        assert pooled_names == ["a.pt", "c.pt"]
    finally:
        with live_engine._DETECTOR_POOL_LOCK:
            live_engine._DETECTOR_POOL.clear()


def test_extract_roi_polygons_includes_restricted_areas():
    cfg = {
        "roiPolygon": [{"x": 0.1, "y": 0.1}, {"x": 0.4, "y": 0.1}, {"x": 0.4, "y": 0.4}],
        "restrictedAreas": [
            {"enabled": True, "polygon": [{"x": 0.5, "y": 0.5}, {"x": 0.9, "y": 0.5}, {"x": 0.9, "y": 0.9}]},
            {"enabled": False, "polygon": [{"x": 0.0, "y": 0.0}, {"x": 0.2, "y": 0.0}, {"x": 0.2, "y": 0.2}]},
        ],
    }
    polygons = _extract_roi_polygons_from_config(cfg)
    assert polygons is not None
    assert len(polygons) == 2


def test_test_ui_opt_in_auth_and_artifact_cleanup(monkeypatch, tmp_path):
    mod = _load_test_ui_server()

    result_dir = tmp_path / "results"
    upload_dir = tmp_path / "uploads"
    result_dir.mkdir()
    upload_dir.mkdir()

    old_dir = result_dir / "job-old"
    old_dir.mkdir()
    new_dir = result_dir / "job-new"
    new_dir.mkdir()
    proc_dir = result_dir / "job-proc"
    proc_dir.mkdir()
    orphan_upload = upload_dir / "job-old.mp4"
    orphan_upload.write_bytes(b"old")
    old_ts = time.time() - 7200
    os.utime(old_dir, (old_ts, old_ts))
    os.utime(orphan_upload, (old_ts, old_ts))

    monkeypatch.setattr(mod, "RESULT_DIR", result_dir)
    monkeypatch.setattr(mod, "UPLOAD_DIR", upload_dir)
    with mod.JOBS_LOCK:
        mod.JOBS["job-proc"] = {"status": "processing"}

    try:
        summary = mod._cleanup_old_artifacts(max_age_hours=1.0, max_jobs=10)
        assert summary["removed_results"] == 1
        assert summary["removed_uploads"] == 1
        assert not old_dir.exists()
        assert new_dir.exists()
        assert proc_dir.exists()
    finally:
        with mod.JOBS_LOCK:
            mod.JOBS.pop("job-proc", None)

    monkeypatch.setenv("TEST_UI_ENFORCE_AUTH", "true")
    monkeypatch.setenv("TEST_UI_AUTH_TOKEN", "top-secret-test-ui-token")
    client = TestClient(mod.app)
    r_unauth = client.get("/api/jobs")
    assert r_unauth.status_code == 401
    r_ok = client.get(
        "/api/jobs",
        headers={"Authorization": "Bearer top-secret-test-ui-token"},
    )
    assert r_ok.status_code != 401
