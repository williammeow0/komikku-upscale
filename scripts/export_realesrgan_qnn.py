#!/usr/bin/env python3
"""
Reproducible exporter for Real-ESRGAN Anime 2x -> Qualcomm Hexagon HTP QNN ONNX (W8A16 QDQ & FP16).

Reads exact weights from NCNN `x2.param` + `x2.bin`, folds the trailing 4x DepthToSpace + 0.5x downscale
into a native 12-channel 2x convolution + DepthToSpace(blocksize=2, CRD), and exports:
  1. W8A16 QDQ ONNX (QUInt16 activations + symmetric per-channel QInt8 weights) for peak Hexagon HTP throughput.
  2. Native FP16 ONNX (optional fallback / reference).

Requirements:
  pip install numpy onnx onnxruntime pillow
"""

import argparse
import os
import struct
import tempfile
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantType,
    quantize,
)
from onnxruntime.quantization.execution_providers.qnn import (
    get_qnn_qdq_config,
    qnn_preprocess_model,
)
from PIL import Image

TILE_IN = 272  # 256 core + 2 * 8 prepadding (multiple of 16 for Hexagon HMX)


def read_ncnn_weights(param_path: str, bin_path: str):
    layers = []
    with open(param_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    if lines[0] != "7767517":
        raise ValueError(f"Unsupported NCNN param magic: {lines[0]}")

    for line in lines[2:]:
        parts = line.split()
        ltype, lname = parts[0], parts[1]
        in_cnt, out_cnt = int(parts[2]), int(parts[3])
        kv = {}
        for tok in parts[4 + in_cnt + out_cnt :]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[int(k)] = v
        layers.append((ltype, lname, kv))

    with open(bin_path, "rb") as f:
        data = f.read()
    pos = 0
    weights = {}

    for ltype, lname, kv in layers:
        if ltype == "Convolution":
            num_out = int(kv[0])
            ksize = int(kv[1])
            bias_term = int(kv.get(5, 0))
            w_size = int(kv[6])
            in_ch = w_size // (num_out * ksize * ksize)

            flag = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            if flag == 0x01306B47:  # FP16
                w = np.frombuffer(data, dtype=np.float16, count=w_size, offset=pos).astype(np.float32)
                pos += w_size * 2
            elif flag == 0x00000000:  # FP32
                w = np.frombuffer(data, dtype=np.float32, count=w_size, offset=pos).copy()
                pos += w_size * 4
            else:
                raise ValueError(f"Unknown NCNN weight flag 0x{flag:08x} at {lname}")
            w = w.reshape(num_out, in_ch, ksize, ksize)

            b = None
            if bias_term:
                b = np.frombuffer(data, dtype=np.float32, count=num_out, offset=pos).copy()
                pos += num_out * 4
            weights[lname] = (w, b)
        elif ltype == "PReLU":
            num_slope = int(kv[0])
            s = np.frombuffer(data, dtype=np.float32, count=num_slope, offset=pos).copy()
            pos += num_slope * 4
            weights[lname] = s

    if pos != len(data):
        raise ValueError(f"Did not consume all bytes of {bin_path}: {pos} != {len(data)}")
    return layers, weights


def fold_4x_to_2x(w48: np.ndarray, b48: np.ndarray):
    w_grid = w48.reshape(3, 2, 2, 2, 2, w48.shape[1], 3, 3)
    w12 = w_grid.mean(axis=(2, 4)).reshape(12, w48.shape[1], 3, 3).astype(np.float32)
    b_grid = b48.reshape(3, 2, 2, 2, 2)
    b12 = b_grid.mean(axis=(2, 4)).reshape(12).astype(np.float32)
    return w12, b12


def build_fp32_onnx(layers, weights, out_path: str):
    nodes = []
    initializers = []

    def add_init(name, arr):
        initializers.append(numpy_helper.from_array(arr.astype(np.float32), name=name))

    curr = "input"
    for ltype, lname, _kv in layers:
        if ltype == "Convolution":
            w, b = weights[lname]
            if lname == "Conv_34":
                w, b = fold_4x_to_2x(w, b)
            add_init(f"{lname}_W", w)
            add_init(f"{lname}_B", b)
            out_name = f"{lname}_out"
            nodes.append(
                helper.make_node(
                    "Conv",
                    inputs=[curr, f"{lname}_W", f"{lname}_B"],
                    outputs=[out_name],
                    name=lname,
                    kernel_shape=[3, 3],
                    pads=[1, 1, 1, 1],
                    strides=[1, 1],
                )
            )
            curr = out_name
        elif ltype == "PReLU":
            s = weights[lname].reshape(-1, 1, 1)
            add_init(f"{lname}_S", s)
            out_name = f"{lname}_out"
            nodes.append(
                helper.make_node(
                    "PRelu",
                    inputs=[curr, f"{lname}_S"],
                    outputs=[out_name],
                    name=lname,
                )
            )
            curr = out_name

    nodes.append(
        helper.make_node(
            "DepthToSpace",
            inputs=[curr],
            outputs=["d2s_out"],
            name="DepthToSpace_2x",
            blocksize=2,
            mode="CRD",
        )
    )

    initializers.append(numpy_helper.from_array(np.array([], dtype=np.float32), name="resize_roi"))
    initializers.append(numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), name="resize_scales"))
    nodes.append(
        helper.make_node(
            "Resize",
            inputs=["input", "resize_roi", "resize_scales"],
            outputs=["base_2x"],
            name="Resize_2x",
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        )
    )

    nodes.append(helper.make_node("Add", inputs=["d2s_out", "base_2x"], outputs=["raw_out"], name="Residual_Add"))
    initializers.append(numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="clip_min"))
    initializers.append(numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="clip_max"))
    nodes.append(helper.make_node("Clip", inputs=["raw_out", "clip_min", "clip_max"], outputs=["output"], name="Clip_01"))

    graph = helper.make_graph(
        nodes,
        "RealESRGAN_Anime_v3_2x_HTP",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, TILE_IN, TILE_IN])],
        outputs=[helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, TILE_IN * 2, TILE_IN * 2])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, out_path)


def export_fp16(fp32_path: str, fp16_path: str):
    model = onnx.load(fp32_path)
    graph = model.graph
    keep_fp32_inits = {"resize_roi", "resize_scales"}
    new_inits = []
    for init in graph.initializer:
        if init.name in keep_fp32_inits:
            new_inits.append(init)
        elif init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init).astype(np.float16)
            new_inits.append(numpy_helper.from_array(arr, name=init.name))
        else:
            new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)

    for n in graph.node:
        for i, inp in enumerate(n.input):
            if inp == "input":
                n.input[i] = "input_fp16"
        for i, out in enumerate(n.output):
            if out == "output":
                n.output[i] = "output_fp16"

    cast_in = helper.make_node("Cast", inputs=["input"], outputs=["input_fp16"], name="Cast_In_FP16", to=TensorProto.FLOAT16)
    cast_out = helper.make_node("Cast", inputs=["output_fp16"], outputs=["output"], name="Cast_Out_FP32", to=TensorProto.FLOAT)
    nodes_list = [cast_in] + list(graph.node) + [cast_out]
    del graph.node[:]
    graph.node.extend(nodes_list)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    onnx.save(model, fp16_path)


class TileCalibrationReader(CalibrationDataReader):
    def __init__(self, samples):
        self._iter = iter({"input": s} for s in samples)

    def get_next(self):
        return next(self._iter, None)


def build_calibration_tiles(calib_dir: str | None):
    samples = []
    if calib_dir and os.path.isdir(calib_dir):
        for name in sorted(os.listdir(calib_dir)):
            if not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                continue
            im = Image.open(os.path.join(calib_dir, name)).convert("RGB")
            w, h = im.size
            if w < TILE_IN or h < TILE_IN:
                im = im.resize((max(w, TILE_IN), max(h, TILE_IN)), Image.BICUBIC)
                w, h = im.size
            for x, y in [(0, 0), (w // 3, h // 3), (w - TILE_IN, h - TILE_IN)]:
                crop = im.crop((x, y, x + TILE_IN, y + TILE_IN))
                arr = np.asarray(crop, dtype=np.float32) / 255.0
                samples.append(np.transpose(arr, (2, 0, 1))[None, ...])

    rng = np.random.default_rng(42)
    samples.append(np.zeros((1, 3, TILE_IN, TILE_IN), dtype=np.float32))
    samples.append(np.ones((1, 3, TILE_IN, TILE_IN), dtype=np.float32))
    checker = (np.indices((TILE_IN, TILE_IN)).sum(axis=0) % 2).astype(np.float32)
    samples.append(np.broadcast_to(checker, (1, 3, TILE_IN, TILE_IN)).copy())
    grad = np.zeros((1, 3, TILE_IN, TILE_IN), dtype=np.float32)
    lin = np.linspace(0.0, 1.0, TILE_IN, dtype=np.float32)
    grad[0, 0, :, :] = lin[None, :]
    grad[0, 1, :, :] = lin[:, None]
    grad[0, 2, :, :] = 1.0 - lin[None, :]
    samples.append(grad)
    samples.append(rng.uniform(0.0, 1.0, (1, 3, TILE_IN, TILE_IN)).astype(np.float32))
    return samples


def main():
    parser = argparse.ArgumentParser(description="Export Real-ESRGAN Anime 2x to QNN HTP W8A16 & FP16 ONNX")
    parser.add_argument("--param", default="app/src/main/assets/upscale/realesrgan/x2.param")
    parser.add_argument("--bin", default="app/src/main/assets/upscale/realesrgan/x2.bin")
    parser.add_argument("--out-dir", default="app/src/main/assets/upscale/realesrgan")
    parser.add_argument("--calib-dir", default=None, help="Optional directory of manga calibration images")
    args = parser.parse_args()

    layers, weights = read_ncnn_weights(args.param, args.bin)
    os.makedirs(args.out_dir, exist_ok=True)
    w8a16_path = os.path.join(args.out_dir, "realesrgan_anime_2x_272_w8a16.onnx")
    fp16_path = os.path.join(args.out_dir, "realesrgan_anime_2x_272_fp16.onnx")

    with tempfile.TemporaryDirectory() as tmp:
        fp32_path = os.path.join(tmp, "realesrgan_fp32.onnx")
        pre_path = os.path.join(tmp, "realesrgan_pre.onnx")
        build_fp32_onnx(layers, weights, fp32_path)

        export_fp16(fp32_path, fp16_path)
        print(f"Exported FP16 ONNX: {fp16_path} ({os.path.getsize(fp16_path) / 1024:.1f} KB)")

        samples = build_calibration_tiles(args.calib_dir)
        changed = qnn_preprocess_model(fp32_path, pre_path)
        src_model = pre_path if changed and os.path.exists(pre_path) else fp32_path
        qnn_config = get_qnn_qdq_config(
            src_model,
            TileCalibrationReader(samples),
            calibrate_method=CalibrationMethod.MinMax,
            activation_type=QuantType.QUInt16,
            weight_type=QuantType.QInt8,
            per_channel=True,
            weight_symmetric=True,
        )
        quantize(src_model, w8a16_path, qnn_config)
        print(f"Exported W8A16 ONNX: {w8a16_path} ({os.path.getsize(w8a16_path) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
