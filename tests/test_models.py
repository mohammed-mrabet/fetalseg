import torch

from fetalseg.losses import BCEDiceLoss
from fetalseg.models import build_model


def test_unet_shapes_train_and_eval():
    m = build_model("unet", base=8, depth=4)
    x = torch.randn(2, 3, 176, 256)
    m.train()
    out, aux = m(x)
    assert out.shape == (2, 1, 176, 256) and len(aux) == 3
    assert all(a.shape == out.shape for a in aux)
    m.eval()
    assert m(x).shape == (2, 1, 176, 256)


def test_unet_handles_sizes_not_divisible_by_16():
    m = build_model("unet", base=8, depth=4).eval()
    assert m(torch.randn(1, 3, 350, 518)).shape == (1, 1, 350, 518)


def test_loss_decreases_on_one_batch():
    torch.manual_seed(0)
    m = build_model("unet", base=8, depth=3)
    x = torch.randn(2, 3, 64, 96)
    y = torch.zeros(2, 1, 64, 96)
    y[:, :, 16:48, 24:72] = 1
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    loss_fn = BCEDiceLoss()
    first = None
    for _ in range(30):
        opt.zero_grad()
        loss = loss_fn(m(x), y)
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.5 * first


def test_unknown_model():
    import pytest

    with pytest.raises(ValueError):
        build_model("resnet9000")


def _has_transformers():
    try:
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


import pytest  # noqa: E402


@pytest.mark.skipif(not _has_transformers(), reason="transformers non installé")
def test_segformer_output_matches_input_size():
    m = build_model("segformer", pretrained=False).eval()
    with torch.no_grad():
        assert m(torch.randn(1, 3, 176, 256)).shape == (1, 1, 176, 256)


@pytest.mark.skipif(not _has_transformers(), reason="transformers non installé")
def test_dinov2_frozen_trains_only_the_decoder():
    from fetalseg.models import count_parameters, param_groups

    m = build_model("dinov2_frozen", pretrained=False)
    total, trainable = count_parameters(m)
    assert trainable < 0.2 * total
    m.train()
    out = m(torch.randn(1, 3, 182, 266))  # tailles non multiples de 14 : redimensionnées en interne
    assert out.shape == (1, 1, 182, 266)
    out.mean().backward()
    assert all(p.grad is None for p in m.backbone.parameters())
    assert len(param_groups(m, 1e-3)) == 1


@pytest.mark.skipif(not _has_transformers(), reason="transformers non installé")
def test_dinov2_finetune_uses_smaller_lr_for_backbone():
    from fetalseg.models import param_groups

    m = build_model("dinov2_finetune", pretrained=False)
    groups = param_groups(m, 1e-3)
    assert [g["lr"] for g in groups] == [1e-3, 1e-4]
