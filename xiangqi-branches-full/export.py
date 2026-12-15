"""Publish the new model's offline graph, metadata and browser runtime."""

import argparse
import base64
import gzip
import hashlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

from model import ARCHITECTURE, HISTORY, WINDOW, BranchTransformer, OfflineModel

HERE = Path(__file__).resolve().parent
if (HERE / ".export-deps").exists():
    sys.path.append(str(HERE / ".export-deps"))


def pack(data):
    return base64.b64encode(gzip.compress(data, mtime=0)).decode("ascii")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data if isinstance(data, bytes) else data.encode())
            f.flush()
            os.chmod(tmp, 0o644)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def publish(weights, page, standalone=False):
    raw = weights.read_bytes()
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if saved.get("architecture") != ARCHITECTURE:
        raise ValueError("需要分支 Transformer 权重")
    model = BranchTransformer(**saved["config"]).eval()
    model.load_state_dict(saved["model"])
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    inputs = (
        torch.zeros((1, 90), dtype=torch.int32),
        torch.zeros((1, 90), dtype=torch.int32),
        torch.full((1, WINDOW), 8100, dtype=torch.int32),
    )
    inputs += (
        torch.zeros((1, HISTORY)),
        torch.zeros((1, 7)),
        torch.zeros((1, 4), dtype=torch.int32),
    )
    input_names = ["root", "board", "prefix", "history", "state", "legal"]
    graph = io.BytesIO()
    torch.onnx.export(
        OfflineModel(model).eval(),
        inputs,
        graph,
        dynamic_axes={"legal": {1: "moves"}, "policy": {1: "moves"}},
        input_names=input_names,
        output_names=["policy", "score"],
        opset_version=17,
        dynamo=False,
    )
    binary = graph.getvalue()
    info = {
        "round": saved["round"],
        "sha256": hashlib.sha256(raw).hexdigest(),
        "graphSha256": hashlib.sha256(binary).hexdigest(),
        "graph": pack(binary),
    }
    payload = json.dumps(info, separators=(",", ":"))
    dist = HERE / "node_modules/onnxruntime-web/dist"
    template = (HERE / "web/board.html.in").read_text()
    parts = {
        "/*ORT*/": (dist / "ort.wasm.min.js").read_text().split("//# sourceMappingURL=")[0],
        "{{GLUE}}": pack((dist / "ort-wasm-simd-threaded.mjs").read_bytes()),
        "{{WASM}}": pack((dist / "ort-wasm-simd-threaded.wasm").read_bytes()),
        "{{RULES_WASM}}": base64.b64encode((HERE / "rules.wasm").read_bytes()).decode(),
        "/*RULES*/": (HERE / "rules.js").read_text(),
        "/*BRANCH*/": (HERE / "branch.js").read_text(),
        "/*GAME*/": (HERE / "web/game.js").read_text(),
        "{{EMBEDDED}}": payload if standalone else "null",
        "{{LICENSE}}": pack(
            b"\n\n".join(p.read_bytes() for p in sorted((HERE / "licenses").glob("*.txt")))
        ),
    }
    for key, v in parts.items():
        assert template.count(key) == 1, key
        template = template.replace(key, v)
    write(page, template)
    if not standalone:
        write(page.with_name("weights.js"), "globalThis.branchXiangqiWeights=" + payload + ";\n")
        write(page.with_name("weights.pt"), raw)
    print("已发布分支模型", saved["round"], info["sha256"][:16], page, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--standalone", action="store_true")
    a = p.parse_args()
    publish(a.weights, a.output, a.standalone)
