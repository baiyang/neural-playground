"""Compile the browser engine and embed a trained checkpoint in one offline HTML."""
import argparse
import base64
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from model import XiangqiNet

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"


def export_weights(model):
    arrays = []

    def add(*tensors):
        arrays.extend(t.detach().numpy().astype("<f4", copy=False).ravel() for t in tensors)

    def conv(layer, bn=None):
        kernel = layer.weight
        bias = layer.bias if layer.bias is not None else torch.zeros(kernel.shape[0])
        if bn is not None:
            scale = bn.weight / (bn.running_var + bn.eps).sqrt()
            kernel = kernel * scale.reshape(-1, 1, 1, 1)
            bias = (bias - bn.running_mean) * scale + bn.bias
        add(kernel.permute(2, 3, 1, 0), bias)

    conv(model.stem[0], model.stem[1])
    for block in model.blocks:
        conv(block.first[0], block.first[1])
        conv(block.second[0], block.second[1])
    conv(model.policy)
    conv(model.value_conv[0], model.value_conv[1])
    for layer in (model.value_dense[0], model.value_dense[2]):
        add(layer.weight.t(), layer.bias)
    result = np.concatenate(arrays)
    if result.size > 600000:
        raise ValueError("WASM 权重缓冲区容量不足")
    return result.tobytes()


def compile_wasm(clang):
    output = WEB / "engine.wasm"
    # All symbols consumed by the UI use C linkage. The WASM target needs no C++ runtime.
    exports = ("legal_moves", "in_check", "action_offsets", "weight_buffer", "policy_buffer",
               "board_buffer", "frame_buffer", "move_buffer", "offset_buffer", "predict")
    subprocess.run([
        clang, "--target=wasm32", "-std=c++17", "-O3", "-msimd128", "-ffreestanding",
        "-nostdlib", "-Wl,--no-entry", *(f"-Wl,--export={name}" for name in exports),
        str(ROOT / "rules.cpp"), str(WEB / "inference.cpp"), "-o", str(output),
    ], check=True)
    return output.read_bytes()


def embed(template, marker, value):
    if template.count(marker) != 1:
        raise ValueError(f"网页缺少唯一模板标记 {marker}")
    return template.replace(marker, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=WEB / "xiangqi-offline.html")
    parser.add_argument("--clang", default="clang++")
    args = parser.parse_args()

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = XiangqiNet().eval()
    model.load_state_dict(saved["model"])
    summaries = saved["progress"]["rounds"]
    metadata = dict(round=saved["round"], games=sum(row["games"] for row in summaries),
                    steps=saved["progress"]["steps"], seed=saved["progress"]["config"]["seed"])

    html = (WEB / "game.html").read_text(encoding="utf8")
    for marker, content in {
        "__WEIGHTS__": base64.b64encode(export_weights(model)).decode("ascii"),
        "__WASM__": base64.b64encode(compile_wasm(args.clang)).decode("ascii"),
        "__MODEL_INFO__": json.dumps(metadata),
        "__ENGINE_SOURCE__": (WEB / "engine.js").read_text(encoding="utf8"),
        "__APP_SOURCE__": (WEB / "game.js").read_text(encoding="utf8"),
    }.items():
        html = embed(html, marker, content)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(html, encoding="utf8")
    temporary.replace(args.out)
    print(f"{args.out} · 第 {metadata['round']} 轮 · {args.out.stat().st_size:,} 字节")


if __name__ == "__main__":
    main()
