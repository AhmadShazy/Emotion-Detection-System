"""Guard data leakage, ambiguous labels, and portable checkpoint correctness."""
import csv
import io
import json
import ast
import base64
import hashlib
import os
import subprocess
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from training.crema import actor_splits, build_rows, parse_votes, LABELS


@pytest.fixture
def download_server():
    """Serve real HTTP bodies, including a connection closed before completion."""
    replies, requested = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requested.append(self.path)
            status, body, announced_size = replies.pop(0)
            self.send_response(status)
            self.send_header("Content-Length", str(announced_size))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            self.close_connection = True

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/clip.wav", replies, requested
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("failure", ["interrupted_body", "wrong_size", "wrong_checksum"])
def test_download_recovers_and_reuses_verified_file(tmp_path, monkeypatch, download_server, failure):
    from training import crema
    url, replies, requested = download_server
    data = b"a" * (1024 * 1024) + b"verified ending"
    expected_sha = hashlib.sha256(data).hexdigest()
    broken = data[:-5] if failure != "wrong_checksum" else b"b" * len(data)
    # A short HTTP body triggers requests.ChunkedEncodingError. The other
    # responses complete normally but fail the official size/hash checks.
    announced_size = len(data) if failure == "interrupted_body" else len(broken)
    replies.extend([(200, broken, announced_size), (200, data, len(data))])
    delays = []
    monkeypatch.setattr(crema, "time", SimpleNamespace(sleep=delays.append))
    path = tmp_path / "clip.wav"
    path.with_suffix(".wav.part").write_bytes(b"left over from the previous run")
    crema.download(url, path, expected_sha, len(data))
    assert path.read_bytes() == data
    assert len(requested) == 2
    assert delays == [2]
    assert not path.with_suffix(".wav.part").exists()
    # A second stage run must not contact the server for a verified cached file.
    crema.download(url, path, expected_sha, len(data))
    assert len(requested) == 2


def test_download_failure_is_bounded_and_never_promotes_partial_file(tmp_path, monkeypatch, download_server):
    import requests
    from training import crema
    url, replies, requested = download_server
    replies.extend([(200, b"partial", 100)] * 3)
    delays = []
    monkeypatch.setattr(crema, "time", SimpleNamespace(sleep=delays.append))
    path = tmp_path / "clip.wav"
    with pytest.raises(RuntimeError, match="clip.wav after 3 attempts") as failure:
        crema.download(url, path, expected_size=100, attempts=3)
    assert isinstance(failure.value.__cause__, requests.exceptions.ChunkedEncodingError)
    assert len(requested) == 3
    assert delays == [2, 4]
    assert not path.exists()
    assert not path.with_suffix(".wav.part").exists()


def test_download_does_not_retry_permanent_http_error(tmp_path, monkeypatch, download_server):
    import requests
    from training import crema
    url, replies, requested = download_server
    replies.append((404, b"missing", 7))
    delays = []
    monkeypatch.setattr(crema, "time", SimpleNamespace(sleep=delays.append))
    with pytest.raises(requests.exceptions.HTTPError):
        crema.download(url, tmp_path / "clip.wav")
    assert len(requested) == 1
    assert delays == []
    assert not (tmp_path / "clip.wav").exists()


def test_actor_partitions_are_disjoint_stable_and_complete():
    actors = [str(i) for i in range(1001, 1092)]
    mapping = actor_splits(actors)
    assert mapping == actor_splits(reversed(actors))
    groups = [{actor for actor, group in mapping.items() if group == name}
              for name in ["train", "fusion_train", "validation", "test"]]
    assert [len(group) for group in groups] == [49, 12, 15, 15]
    assert sum(map(len, groups)) == len(set.union(*groups)) == 91


def test_ambiguous_perception_votes_are_retained():
    assert parse_votes("A:F") == ["angry", "fear"]
    assert parse_votes("N") == ["neutral"]
    with pytest.raises(ValueError):
        parse_votes("X")


def test_wrong_metadata_rejected():
    with pytest.raises(ValueError, match="7,442"):
        build_rows('FileName,VoiceVote,FaceVote,MultiModalVote\n1001_IEO_HAP_LO,N,H,H\n')


def test_metrics_count_ties_and_abstentions_without_neutral_fallback():
    pytest.importorskip("sklearn")
    from training.fit import metrics
    result = metrics([["angry", "fear"], ["sad"], ["neutral"]], ["fear", "abstain", "neutral"])
    assert result["top1_in_gold_set"] == pytest.approx(2 / 3)
    assert result["unique_majority_examples"] == 2
    assert result["accuracy_unique"] == 0.5
    assert result["abstentions"] == 1
    assert result["confusion_matrix_unique"][5][-1] == 1


def test_exported_head_matches_sklearn():
    pytest.importorskip("sklearn")
    from training.fit import fit_head, export_head, predict_exported
    rng = np.random.default_rng(31)
    x = rng.normal(size=(120, 12))
    y = np.tile(LABELS, 20)
    model, selection = fit_head(x[:90], y[:90], x[90:], y[90:])
    restored = json.loads(json.dumps(export_head(model)))
    np.testing.assert_allclose(predict_exported(restored, x), model.predict_proba(x), atol=1e-7)
    assert selection["selected_C"] in [0.01, 0.1, 1.0, 10.0]


def test_pilot_manifest_has_no_leakage_and_real_perception_differences():
    path = Path("data/crema_pilot/manifest.json")
    if not path.exists():
        pytest.skip("Public metadata not downloaded in this checkout")
    rows = json.loads(path.read_text())["rows"]
    assert len(rows) == 1092
    actors = {}
    for row in rows:
        assert actors.setdefault(row["actor"], row["split"]) == row["split"]
    assert any(row["voice_gold"] != row["face_gold"] for row in rows)
    assert all(len(row["audio"]["sha256"]) == 64 for row in rows)


def test_notebook_bundle_imports_in_isolation(tmp_path):
    notebook_path = Path("notebooks/Emotion_Accuracy_Colab.ipynb")
    if not notebook_path.exists():
        pytest.skip("Notebook packaging check runs in the source checkout")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for source in code:
        compile(source, "notebook-cell", "exec")
    tree = ast.parse(code[0])
    archive_text = next(ast.literal_eval(node.value) for node in tree.body
                        if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == "SOURCE_ARCHIVE" for target in node.targets))
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(archive_text))) as archive:
        assert "src/core/console.py" in archive.namelist()
        assert not any(Path(name).name.startswith(".env") for name in archive.namelist())
        archive.extractall(tmp_path)
    env = dict(os.environ, PYTHONPATH="", PYTHONIOENCODING="utf-8")
    process = subprocess.run([sys.executable, "-c",
        "from src.faceexpression.mediapipe_analyzer import classify_frame; "
        "from src.streaming.unified_pipeline import build_voice_state; "
        "from training.features import face_features; "
        "assert classify_frame({}) == 'Neutral'"],
        cwd=tmp_path, env=env, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr


def test_word_error_rate_handles_insertions_deletions_and_empty_output():
    from training.asr import word_errors
    assert word_errors("i am happy", "i am happy") == (0, 3)
    assert word_errors("i am happy", "i am very happy") == (1, 3)
    assert word_errors("i am happy", "i happy") == (1, 3)
    assert word_errors("i am happy", "") == (3, 3)
    assert word_errors("hi", "hi hi hi") == (2, 1)


@pytest.mark.parametrize("name", ["../outside.json", "features/../../outside.npz", "features\\bad.npz", "unexpected.py"])
def test_result_import_rejects_unsafe_or_executable_members(name):
    from training.audit import checked_members
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        archive.writestr(name, "not accepted")
    with zipfile.ZipFile(content) as archive, pytest.raises(ValueError):
        checked_members(archive)


def test_result_import_rejects_invalid_classifier_scaling():
    from training.audit import verify_head
    head = {"format": "standard_scaler_multinomial_logistic_v1", "classes": LABELS,
            "mean": [0.0] * 2, "scale": [1.0, 0.0],
            "coefficients": [[0.0] * 2 for _ in LABELS], "intercept": [0.0] * 6}
    with pytest.raises(ValueError, match="positive"):
        verify_head(head, 2)


def test_actor_bootstrap_preserves_prediction_pairing():
    from training.audit import paired_actor_intervals
    records = [{"actor": str(actor), "gold": {"voice": [label]},
                "predicted": {"voice_baseline": label, "voice_candidate": label}}
               for actor in range(15) for label in LABELS]
    result = paired_actor_intervals(records, "voice_baseline", "voice_candidate", repeats=100)
    assert result["accuracy_delta_interval95"] == [0.0, 0.0]
    assert result["macro_f1_delta_interval95"] == [0.0, 0.0]
