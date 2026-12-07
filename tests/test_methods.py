import torch

from maevit.methods import FineTune, LinearProbe, MAEPretrainer, MuP
from maevit.models import ViTEncoder


def tiny_encoder(width: int = 64) -> ViTEncoder:
    return ViTEncoder(image_size=32, patch_size=4, embed_dim=width, depth=2, num_heads=width // 16)


def lr_scale_by_name(model) -> dict[str, float]:
    names = {id(p): n for n, p in model.named_parameters()}
    return {names[id(p)]: g["lr_scale"] for g in model.param_groups() for p in g["params"]}


def test_linear_probe_trains_only_head_and_keeps_backbone_in_eval():
    probe = LinearProbe(tiny_encoder(), num_classes=10).train()
    trainable = {n for n, p in probe.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith("head.") for n in trainable)
    assert not probe.backbone.training and probe.head.training
    grouped = [p for group in probe.param_groups() for p in group["params"]]
    assert len(grouped) == len(trainable)


def test_finetune_layer_decay_scales():
    scales = lr_scale_by_name(FineTune(tiny_encoder(), num_classes=10, layer_decay=0.5))
    assert scales["head.weight"] == 1.0
    assert scales["backbone.blocks.layers.1.linear1.weight"] == 0.5
    assert scales["backbone.blocks.layers.0.linear1.weight"] == 0.25
    assert scales["backbone.cls_token"] == 0.125


def test_no_weight_decay_on_bias_norm_and_tokens():
    model = MAEPretrainer(tiny_encoder(), decoder_dim=32, decoder_depth=1, decoder_heads=4)
    names = {id(p): n for n, p in model.named_parameters()}
    skipped = {names[id(p)] for g in model.param_groups() if g["weight_decay"] == 0.0 for p in g["params"]}
    assert {"encoder.cls_token", "decoder.mask_token", "decoder.head.bias", "encoder.blocks.norm.weight"} <= skipped
    assert "encoder.blocks.layers.0.linear1.weight" not in skipped


def test_standard_parametrization_is_width_independent():
    scales = lr_scale_by_name(MAEPretrainer(tiny_encoder(128), decoder_dim=64, decoder_depth=1, decoder_heads=4))
    assert set(scales.values()) == {1.0}


def test_mup_rules():
    model = MAEPretrainer(tiny_encoder(128), decoder_dim=64, decoder_depth=1, decoder_heads=4, parametrization=MuP(32))
    scales = lr_scale_by_name(model)
    # hidden matrices: lr / width_mult
    for name in ["encoder.blocks.layers.0.linear1.weight", "encoder.blocks.layers.0.self_attn.in_proj_weight",
                 "decoder.embed.weight", "decoder.blocks.layers.0.linear2.weight"]:
        assert scales[name] == 0.25, name
    # input layer, vectors and readout: unscaled
    for name in ["encoder.patch_embed.weight", "encoder.cls_token", "encoder.blocks.layers.0.linear1.bias",
                 "decoder.mask_token", "decoder.head.weight"]:
        assert scales[name] == 1.0, name
    assert model.decoder.head.multiplier == 0.25


def test_mup_readout_multiplier_on_classifier():
    model = FineTune(tiny_encoder(128), num_classes=10, parametrization=MuP(64))
    assert model.head.multiplier == 0.5


def test_reconstruct_keeps_visible_patches():
    model = MAEPretrainer(tiny_encoder(), decoder_dim=32, decoder_depth=1, decoder_heads=4).eval()
    images = torch.randn(2, 3, 32, 32)
    masked, reconstruction = model.reconstruct(images)
    assert masked.shape == reconstruction.shape == images.shape
    visible = masked != 0
    assert torch.allclose(reconstruction[visible], images[visible])
