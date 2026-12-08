"""Export LiteMatte to TF.js graph models (``model.json`` + ``weights.bin``) for the web runtime.

Each network becomes one graph that accepts any 16-aligned input size: internal resize targets are
read from tensor shapes at run time. Conv, bias and activation are emitted as single fused ops.
"""

import base64
import json
from pathlib import Path

import numpy as np
import torch

from .models import MM_CHANNELS, ConvAct, InvertedResidual, LiteMatte, MappingNet, SegmentationNet

SIGMOID_C4 = 0.14300000667572021
SIGMOID_C2 = 0.5550000071525574
_TYPES = {np.float32: "DT_FLOAT", np.int32: "DT_INT32"}


def _b64(text):
    return base64.b64encode(text.encode()).decode()


def _shape(dims):
    return {"dim": [{"size": str(d)} for d in dims]}


class GraphBuilder:
    """Builds a TF.js graph-model topology and its weights, in NHWC layout."""

    def __init__(self):
        self.nodes, self.weights, self._names = [], [], set()

    def _name(self, base):
        name, i = base, 1
        while name in self._names:
            name, i = f"{base}_{i}", i + 1
        self._names.add(name)
        return name

    def _node(self, name, op, inputs=(), **attr):
        self.nodes.append({"name": name, "op": op, "input": list(inputs), "attr": attr})
        return name

    def placeholder(self, name, channels):
        return self._node(
            name, "Placeholder", dtype={"type": "DT_FLOAT"}, shape={"shape": _shape([1, -1, -1, channels])}
        )

    def const(self, name, value, dtype=np.float32):
        value = np.ascontiguousarray(np.asarray(value, dtype=dtype))
        name = self._name(name)
        self.weights.append((name, value))
        tensor = {"dtype": _TYPES[dtype], "tensorShape": _shape(value.shape)}
        return self._node(name, "Const", dtype={"type": _TYPES[dtype]}, value={"tensor": tensor})

    def op(self, name, op, inputs, **attr):
        return self._node(self._name(name), op, inputs, T={"type": "DT_FLOAT"}, **attr)

    def identity(self, name, x):
        return self._node(name, "Identity", [x], T={"type": "DT_FLOAT"})

    def spatial_size(self, name, x):
        """[height, width] of an NHWC tensor, as an int32 tensor."""
        shape = self._node(
            self._name(f"{name}/shape"), "Shape", [x], T={"type": "DT_FLOAT"}, out_type={"type": "DT_INT32"}
        )
        begin, end, strides = (
            self.const(f"{name}/{k}", [v], np.int32) for k, v in (("begin", 1), ("end", 3), ("strides", 1))
        )
        masks = {
            k: {"i": "0"} for k in ("begin_mask", "end_mask", "ellipsis_mask", "new_axis_mask", "shrink_axis_mask")
        }
        return self._node(
            self._name(f"{name}/size"),
            "StridedSlice",
            [shape, begin, end, strides],
            T={"type": "DT_INT32"},
            Index={"type": "DT_INT32"},
            **masks,
        )

    def conv(self, name, x, layer: ConvAct):
        if layer.bn is not None:
            raise ValueError("fold BatchNorm before export")
        weight = layer.conv.weight.detach().cpu().numpy()
        depthwise = layer.conv.groups > 1
        kernel = weight.transpose(2, 3, 0, 1) if depthwise else weight.transpose(2, 3, 1, 0)  # HW1C / HWIO
        kernel_node = self.const(f"{name}/kernel", kernel)
        bias_node = self.const(f"{name}/bias", layer.conv.bias.detach().cpu().numpy())
        fused = ["BiasAdd"] + ({"relu6": ["Relu6"], "relu": ["Relu"]}.get(layer.act, []))
        stride = str(layer.stride)
        return self.op(
            name,
            "FusedDepthwiseConv2dNative" if depthwise else "_FusedConv2D",
            [x, kernel_node, bias_node],
            strides={"list": {"i": ["1", stride, stride, "1"]}},
            padding={"s": _b64("VALID" if layer.kernel == 1 else "SAME")},
            data_format={"s": _b64("NHWC")},
            dilations={"list": {"i": ["1", "1", "1", "1"]}},
            fused_ops={"list": {"s": [_b64(op) for op in fused]}},
            num_args={"i": "1"},
        )

    def layers(self, name, x, modules):
        for i, module in enumerate(modules):
            prefix = f"{name}/{i}"
            if isinstance(module, ConvAct):
                x = self.conv(prefix, x, module)
            elif isinstance(module, InvertedResidual):
                y = self.conv(f"{prefix}/expand", x, module.expand)
                y = self.conv(f"{prefix}/depthwise", y, module.depthwise)
                y = self.conv(f"{prefix}/project", y, module.project)
                x = self.op(f"{prefix}/add", "AddV2", [x, y])
            else:
                raise TypeError(f"cannot export {type(module).__name__}")
        return x

    def resize(self, name, op, x, like):
        flags = {"align_corners": {"b": False}, "half_pixel_centers": {"b": False}}
        return self.op(name, op, [x, self.spatial_size(name, like)], **flags)

    def model_json(self, inputs, outputs):
        signature = {
            "inputs": {n: {"name": f"{n}:0", "dtype": "DT_FLOAT"} for n in inputs},
            "outputs": {n: {"name": f"{n}:0", "dtype": "DT_FLOAT"} for n in outputs},
        }
        manifest = [
            {
                "paths": ["weights.bin"],
                "weights": [{"name": n, "shape": list(v.shape), "dtype": str(v.dtype)} for n, v in self.weights],
            }
        ]
        return {
            "format": "graph-model",
            "generatedBy": "litematte",
            "convertedBy": "litematte.export",
            "signature": signature,
            "modelTopology": {"node": self.nodes, "versions": {"producer": 26}},
            "weightsManifest": manifest,
        }

    def save(self, directory, inputs, outputs):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "model.json").write_text(json.dumps(self.model_json(inputs, outputs), separators=(",", ":")))
        (directory / "weights.bin").write_bytes(b"".join(v.tobytes() for _, v in self.weights))


def build_mapping(net: MappingNet) -> GraphBuilder:
    """mm_bgr (1, H, W, 3) -> mm_w (1, 1, 1, 208)."""
    g = GraphBuilder()
    x = g.placeholder("mm_bgr", 3)
    for stage in ("stem", "stage1", "stage2", "head"):
        x = g.layers(stage, x, getattr(net, stage))
    axes = g.const("mean/axes", [1, 2], np.int32)
    x = g._node("mean", "Mean", [x, axes], T={"type": "DT_FLOAT"}, Tidx={"type": "DT_INT32"}, keep_dims={"b": True})
    g.identity("mm_w", x)
    return g


def build_segmentation(net: SegmentationNet) -> GraphBuilder:
    """(bgrm (1, h, w, 4), mm_w (1, 1, 1, 208)) -> mask (1, h, w, 1) in [0, 1]."""
    g = GraphBuilder()
    bgrm = g.placeholder("bgrm", 4)
    mm_w = g.placeholder("mm_w", MM_CHANNELS)
    x = g.layers("enc1", bgrm, net.enc1)
    s1 = g.conv("skip1", x, net.skip1)
    x = g.layers("enc2", g.layers("enc2_down", x, net.enc2_down), net.enc2)
    s2 = g.conv("skip2", x, net.skip2)
    x = g.layers("enc3", g.layers("enc3_down", x, net.enc3_down), net.enc3)
    s3 = g.conv("skip3", x, net.skip3)
    x = g.op("modulate", "Mul", [g.layers("enc4_down", x, net.enc4_down), mm_w])
    x = g.layers("enc4", x, net.enc4)
    for level, skip in ((3, s3), (2, s2), (1, s1)):
        up = g.conv(
            f"up{level}", g.resize(f"up{level}/resize", "ResizeNearestNeighbor", x, skip), getattr(net, f"up{level}")
        )
        axis = g.const(f"concat{level}/axis", 3, np.int32)
        x = g._node(
            g._name(f"concat{level}"),
            "ConcatV2",
            [up, skip, axis],
            T={"type": "DT_FLOAT"},
            Tidx={"type": "DT_INT32"},
            N={"i": "2"},
        )
        x = g.layers(f"dec{level}", x, getattr(net, f"dec{level}"))
    logits = g.conv("out", g.resize("out/resize", "ResizeBilinear", x, bgrm), net.out)

    # approx_sigmoid: 1 / (1 + select(x <= 0, e, 1 / e)), e = (0.143 x^2 + 0.555) x^2 + |x| + 1
    one, zero = g.const("sigmoid/one", 1.0), g.const("sigmoid/zero", 0.0)
    square = g.op("sigmoid/square", "Square", [logits])
    poly = g.op("sigmoid/poly4", "Mul", [square, g.const("sigmoid/c4", SIGMOID_C4)])
    poly = g.op("sigmoid/poly2", "AddV2", [poly, g.const("sigmoid/c2", SIGMOID_C2)])
    poly = g.op("sigmoid/poly", "Mul", [poly, square])
    poly = g.op("sigmoid/linear", "AddV2", [poly, g.op("sigmoid/abs", "Abs", [logits])])
    exp = g.op("sigmoid/exp", "AddV2", [poly, one])
    negative = g.op("sigmoid/negative", "LessEqual", [logits, zero])
    chosen = g.op("sigmoid/select", "SelectV2", [negative, exp, g.op("sigmoid/reciprocal", "RealDiv", [one, exp])])
    mask = g.op("sigmoid/result", "RealDiv", [one, g.op("sigmoid/denominator", "AddV2", [one, chosen])])
    g.identity("mask", mask)
    return g


@torch.no_grad()
def export_web(net: LiteMatte, out_dir):
    """Write ``out_dir/mapping`` and ``out_dir/segmentation`` TF.js graph models."""
    out_dir = Path(out_dir)
    build_mapping(net.mapping).save(out_dir / "mapping", ["mm_bgr"], ["mm_w"])
    build_segmentation(net.segmentation).save(out_dir / "segmentation", ["bgrm", "mm_w"], ["mask"])
    return out_dir
