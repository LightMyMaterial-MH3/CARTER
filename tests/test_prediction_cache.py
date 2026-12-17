from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tipmonitor.config import SubmissionConfig
from tipmonitor.evaluation import predict
from tipmonitor.evaluation.scoring import load_prediction
from tipmonitor.evaluation.storage import bind_checkpoints, prediction_path


def _record(origin):
    return SimpleNamespace(origin=origin, scan_id="scan_extra_000001")


def _dataset(records):
    return [
        {
            "index": i,
            "trace": torch.ones(128) * (1 if record.origin == "sim:first" else -1),
            "retrace": 0,
            "pixel_size": 1,
            "offsets": 0,
            "sigma": 0,
        }
        for i, record in enumerate(records)
    ]


class _Model(torch.nn.Module):
    def forward(self, trace, *_):
        return {"logit": trace, "cls": trace[:, :5], "tok_rlog": trace[:, ::4]}


def test_colliding_scan_ids_survive_resume_and_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(predict, "ClassifierScans", _dataset)
    a, b = _record("sim:first"), _record("sim:second")
    models = [_Model()]
    predict.predict_scans([a], models, models, tmp_path, workers=0)
    with pytest.raises(FileNotFoundError):
        load_prediction(tmp_path, b)
    predict.predict_scans([a, b], models, models, tmp_path, workers=0)
    predict.predict_scans([a, b], [], [], tmp_path, workers=0)  # No inference on resume.
    for r, sign in [(a, 1), (b, -1)]:
        p, cls = load_prediction(tmp_path, r)
        assert np.all(p[:103] == 0)
        assert (p[-1] - 0.5) * sign > 0
        assert np.all(cls == sign)
        with np.load(prediction_path(tmp_path, r)) as z:
            assert np.all(z["tok_rlog"] == sign)
    with pytest.raises(ValueError, match="Duplicate"):
        predict.predict_scans([a, a], models, models, tmp_path)


def test_interrupted_write_can_be_retried(tmp_path, monkeypatch):
    def interrupt(path, **_):
        path.write_bytes(b"partial")
        raise OSError("interrupted")

    r = _record("sim:first")
    models = [_Model()]
    monkeypatch.setattr(predict, "ClassifierScans", _dataset)
    with monkeypatch.context() as patch:
        patch.setattr(np, "savez", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            predict.predict_scans([r], models, models, tmp_path, workers=0)
    assert not prediction_path(tmp_path, r).exists()
    predict.predict_scans([r], models, models, tmp_path, workers=0)
    assert load_prediction(tmp_path, r)[0][-1] > 0.5


def test_old_flat_predictions_are_read_only(tmp_path):
    r = _record("public:val")
    np.savez(tmp_path / f"{r.scan_id}.npz", p_deg=[0.25], cls_logits=[1, 0, 0, 0, 0])
    assert load_prediction(tmp_path, r)[0].item() == 0.25
    with pytest.raises(ValueError, match="legacy"):
        predict.predict_scans([r], [], [], tmp_path)
    assert load_prediction(tmp_path, r)[0].item() == 0.25


def test_replacing_checkpoint_at_same_path_requires_new_output(tmp_path):
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"original")
    config = SubmissionConfig((weights,), (weights,), "0.5")
    bind_checkpoints(tmp_path, config)
    bind_checkpoints(tmp_path, config)
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="different checkpoints"):
        bind_checkpoints(tmp_path, config)
