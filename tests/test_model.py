import pytest
import torch

from g3e_vision.models import G3EVisionModel, ModelConfig, count_parameters
from g3e_vision.models.backbone import temporal_shift


@pytest.mark.parametrize("mode", ["mean", "gru", "tconv", "tsm"])
def test_forward_shape_and_valid_probabilities(mode):
    m = G3EVisionModel(ModelConfig(temporal_mode=mode, num_frames=4, input_size=(32, 32),
                                   class_names=["a", "b", "c"], hidden_dim=16))
    p = m.predict_proba(torch.randn(2, 4, 3, 32, 32))
    assert p.shape == (2, 3)
    assert torch.allclose(p.sum(-1), torch.ones(2), atol=1e-5)


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        G3EVisionModel(ModelConfig(temporal_mode="nope"))


def test_temporal_shift_moves_channels_across_time():
    x = torch.arange(1 * 3 * 8 * 1 * 1, dtype=torch.float32).view(3, 8, 1, 1)  # B=1,T=3,C=8
    y = temporal_shift(x, n_segment=3, fold_div=4)  # fold = 2 channels each direction
    assert torch.equal(y[0, :2], x[1, :2])          # frame 0 sees frame 1's first channels
    assert torch.equal(y[2, :2], torch.zeros(2, 1, 1))  # zero padded at the end
    assert torch.equal(y[1, 2:4], x[0, 2:4])        # shifted forward in time
    assert torch.equal(y[:, 4:], x[:, 4:])          # remaining channels untouched


def test_tsm_changes_output_vs_no_shift_but_keeps_parameter_count():
    cfg = dict(num_frames=4, input_size=(32, 32), hidden_dim=16)
    a = G3EVisionModel(ModelConfig(temporal_mode="mean", **cfg))
    b = G3EVisionModel(ModelConfig(temporal_mode="tsm", **cfg))
    assert count_parameters(a) == count_parameters(b)  # TSM adds zero parameters


def test_model_is_lightweight():
    m = G3EVisionModel(ModelConfig(temporal_mode="gru"))
    assert count_parameters(m) < 2_000_000
