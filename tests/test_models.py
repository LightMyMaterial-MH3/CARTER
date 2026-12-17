import numpy as np
import pytest
import torch

from carter.models.classifier import ScanClassifier
from carter.models.stream import StreamModel, StreamRunner

LINES, WIDTH = 160, 64


def random_scan(seed=0, lines=LINES):
    rng = np.random.default_rng(seed)
    trace = rng.normal(0, 1, (lines, WIDTH)).astype(np.float32)
    retrace = (trace + rng.normal(0, 0.1, (lines, WIDTH))).astype(np.float32)
    offsets = np.cumsum(rng.normal(0, 0.05, (lines, 2)), 0).astype(np.float32)
    sigma = np.full(lines, 0.08, np.float32)
    return trace, retrace, offsets, sigma


def small_stream_model():
    torch.manual_seed(0)
    return StreamModel(d=32, h=24, gap=16, history=64).eval()


def whole_scan_logits(model, trace, retrace, offsets, sigma):
    with torch.no_grad():
        out = model(
            torch.from_numpy(trace)[None],
            torch.from_numpy(retrace)[None],
            torch.tensor([2.0]),
            torch.from_numpy(offsets)[None],
            torch.from_numpy(sigma)[None],
        )
    return out["logit"][0].numpy()


def test_streaming_equals_whole_scan():
    model = small_stream_model()
    trace, retrace, offsets, sigma = random_scan()
    runner = StreamRunner(model, 2.0)
    streamed = [
        runner.step(trace[y], retrace[y], offsets[y], sigma[y])["logit"] for y in range(LINES)
    ]
    whole = whole_scan_logits(model, trace, retrace, offsets, sigma)
    assert np.allclose(streamed, whole, atol=1e-4)


def test_stream_model_is_causal():
    model = small_stream_model()
    trace, retrace, offsets, sigma = random_scan()
    before = whole_scan_logits(model, trace, retrace, offsets, sigma)
    cut = 100
    trace[cut:] += 5.0
    retrace[cut:] -= 5.0
    after = whole_scan_logits(model, trace, retrace, offsets, sigma)
    assert np.array_equal(before[:cut], after[:cut])
    assert not np.allclose(before[cut:], after[cut:])


def test_classifier_output_shapes():
    torch.manual_seed(0)
    model = ScanClassifier(d=32, h=16).eval()
    trace, retrace, offsets, sigma = random_scan(lines=128)
    with torch.no_grad():
        out = model(
            torch.from_numpy(trace)[None].repeat(2, 1, 1),
            torch.from_numpy(retrace)[None].repeat(2, 1, 1),
            torch.tensor([1.0, 5.0]),
            torch.from_numpy(offsets)[None].repeat(2, 1, 1),
            torch.from_numpy(sigma)[None].repeat(2, 1),
        )
    assert out["cls"].shape == (2, 5)
    assert out["tok_det"].shape == (2, 128 // 4)
    assert out["tok_rlog"].shape == (2, 128 // 4)


def test_unsupported_hackathon_checkpoint_is_refused(tmp_path):
    model = small_stream_model()
    path = tmp_path / "rowcnn.pt"
    config = {"front": "rowcnn", "temporal": "gru", "d": 32, "h": 24, "gap": 16, "history": 64}
    torch.save({"model_cfg": config, "state_dict": model.state_dict()}, path)
    with pytest.raises(ValueError, match="patch2d"):
        StreamModel.from_checkpoint(path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_whole_scan_path_runs_on_gpu():
    model = small_stream_model()
    trace, retrace, offsets, sigma = random_scan()
    on_cpu = whole_scan_logits(model, trace, retrace, offsets, sigma)
    model = model.cuda()
    with torch.no_grad():
        out = model(
            torch.from_numpy(trace)[None].cuda(),
            torch.from_numpy(retrace)[None].cuda(),
            torch.tensor([2.0]).cuda(),
            torch.from_numpy(offsets)[None].cuda(),
            torch.from_numpy(sigma)[None].cuda(),
        )
    assert np.allclose(out["logit"][0].cpu().numpy(), on_cpu, atol=1e-3)


def test_mix_weights_give_each_group_its_share():
    from carter.training.common import mix_weights

    weights = mix_weights([3, 1], [0.75, 0.25])
    assert weights == [0.25, 0.25, 0.25, 0.25]
    assert sum(weights[:3]) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        mix_weights([0], [1.0])
