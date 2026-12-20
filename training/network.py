"""The two v3 FOMO networks, with fixed-shift MAX78000 quantization in PyTorch."""

import hashlib
import io
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ADI = HERE / "adi/ai87-imagenet-effnet2-q.pth.tar"
ADI_SHA256 = "8035e956025f4f746ca7f84ef075bfcb904ce7a50be3ddf4ab38813e824bed46"
RELEASE = HERE / "checkpoints/efficientnet_large_v3.pt"
DEEP = "efficientnet_deep"
LARGE = "efficientnet_large"
WIDTHS = {
    DEEP: dict(expansion_channels=64, head_channels=64, deep=True),
    LARGE: dict(
        expansion_channels=64,
        head_channels=64,
        deep=True,
        refinement_layers=7,
        stem_channels=16,
    ),
}


class Round8(torch.autograd.Function):
    """Round ties upwards with straight-through gradients during training."""

    @staticmethod
    def forward(ctx, value):
        return (value * 128 + 0.5).floor() / 128

    @staticmethod
    def backward(ctx, gradient):
        return gradient


def quantize(value):
    return Round8.apply(value).clamp(-1, 127 / 128)


class Layer(nn.Module):
    """Only the 8-bit convolution and max pooling modes used in this model."""

    def __init__(self, inputs, outputs, kernel, pool=False, relu=True):
        super().__init__()
        self.op = nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2)
        self.pool = pool
        self.relu = relu
        # Preserve the original checkpoint's AI8X metadata for CFS synthesis.
        for key, value in {
            "output_shift": [0.0],
            "activation_threshold": 0.0,
            "final_scale": 0.0,
            "weight_bits": [8],
            "bias_bits": [8],
            "quantize_activation": [True],
            "clamp_activation": [True],
            "adjust_output_shift": [False],
            "shift_quantile": [1.0],
        }.items():
            self.register_buffer(key, torch.tensor(value))

    def forward(self, x, simulate):
        if self.pool:
            x = F.max_pool2d(x, 2)
        weight, bias = self.op.weight, self.op.bias
        if not simulate:
            weight, bias = quantize(weight), quantize(bias)
        x = F.conv2d(x, weight, bias, padding=self.op.padding) * (
            2.0**self.output_shift
        )
        if self.relu:
            x = F.relu(x)
        if simulate:
            # The integer accumulator has seven more fractional bits than the output.
            return ((x.floor() + 64) / 128).floor().clamp(-128, 127)
        return quantize(x)


class PresenceNet(nn.Module):
    def __init__(self, family, simulate=False):
        super().__init__()
        self.simulate = simulate
        self.widths = WIDTHS[family]
        stem = self.widths.get("stem_channels", 32)
        self.layers = nn.ModuleList(
            [Layer(3, stem, 3, pool=True), Layer(stem, 16, 1, relu=False)]
        )
        self.skip = {}
        for inputs, outputs, down in (
            (16, 32, True),
            (32, 32, False),
            (32, 48, True),
            (48, 48, False),
            (48, 48, False),
        ):
            start = len(self.layers)
            self.layers.append(Layer(inputs, 64, 3, pool=down))
            self.layers.append(Layer(64, outputs, 1, relu=False))
            if inputs == outputs:
                self.skip[start + 1] = start
        self.layers.append(Layer(48, 64, 3))
        for _ in range(self.widths.get("refinement_layers", 2)):
            self.layers.append(Layer(64, 64, 3))
        self.layers.append(Layer(64, 1, 1, relu=False))
        self.add = nn.Module()
        self.add.register_buffer("activation_threshold", torch.tensor(0.0))

    def forward(self, image):
        saved = {}
        for number, layer in enumerate(self.layers):
            if number in self.skip.values():
                saved[number] = image
            image = layer(image, self.simulate)
            if number in self.skip:
                image = image + saved.pop(self.skip[number])
                image = (
                    image.clamp(-128, 127)
                    if self.simulate
                    else image.clamp(-1, 127 / 128)
                )
        return image * (1 / 16 if self.simulate else 8)

    @torch.no_grad()
    def initialize_from_adi(self):
        """Transfer the 12 shared convolutions and leave the detection head trainable."""
        raw = ADI.read_bytes()
        # The original zoo artifact contains an Adam class alongside its tensors.
        # Only deserialize this exact, bundled upstream file with the legacy loader.
        if hashlib.sha256(raw).hexdigest() != ADI_SHA256:
            raise ValueError(f"Unexpected ADI checkpoint. Restore {ADI.name} from Git.")
        state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)[
            "state_dict"
        ]
        keys = ["conv_stem", "mb_conv1.project_conv"]
        for stage in range(2, 7):
            keys.extend([f"mb_conv{stage}.expand_conv", f"mb_conv{stage}.project_conv"])
        for layer, key in zip(self.layers, keys):
            out_ch, in_ch = layer.op.weight.shape[:2]
            layer.op.weight.copy_(state[key + ".op.weight"][:out_ch, :in_ch] / 128)
            layer.op.bias.copy_(state[key + ".op.bias"][:out_ch] / 16384)
            layer.output_shift.copy_(state[key + ".output_shift"])

    @torch.no_grad()
    def initialize_from_deep(self, checkpoint):
        """Narrow the stem of the newly trained deep network and insert refinements."""
        source = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if source["family"] != DEEP or source["widths"] != WIDTHS[DEEP]:
            raise ValueError("Expected the deep v3 checkpoint from stage one")
        weights = source["state_dict"]
        old_head = max(int(k.split(".")[1]) for k in weights if k.endswith("op.weight"))
        # Retain the stem features with the strongest outgoing connections.
        # Keep their original order in both the stem and its projection.
        importance = weights["layers.1.op.weight"].abs().sum(dim=(0, 2, 3))
        keep = importance.topk(self.layers[0].op.out_channels).indices.sort().values
        for i, layer in enumerate(self.layers):
            if old_head <= i < len(self.layers) - 1:
                # A center tap of 0.5 followed by a left shift of one is an
                # exact identity on the previous layer's nonnegative output.
                nn.init.dirac_(layer.op.weight)
                layer.op.weight.mul_(0.5)
                layer.op.bias.zero_()
                layer.output_shift.fill_(1)
                continue
            old_index = old_head if i == len(self.layers) - 1 else i
            key = f"layers.{old_index}."
            weight, bias = weights[key + "op.weight"], weights[key + "op.bias"]
            if i == 0:
                weight, bias = weight[keep], bias[keep]
            elif i == 1:
                weight = weight[:, keep]
            layer.op.weight.copy_(weight / 128)
            layer.op.bias.copy_(bias / 16384)
            layer.output_shift.copy_(weights[key + "output_shift"])

    @torch.no_grad()
    def integer_state(self):
        state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        for key, value in state.items():
            if key.endswith(("op.weight", "op.bias")):
                value.mul_(128).add_(0.5).floor_().clamp_(-128, 127)
                if key.endswith("op.bias"):
                    value.mul_(128)
        return state


def load_integer_model(checkpoint, device):
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
    family = artifact["family"]
    if artifact["widths"] != WIDTHS[family] or artifact["input_size"] != [96, 72]:
        raise ValueError("Expected a 96x72 v3 detector checkpoint")
    model = PresenceNet(family, simulate=True)
    model.load_state_dict(artifact["state_dict"])
    return model.to(device).eval(), artifact
