"""Read-only GigaChat4 preparation audit. Never executes model code or loads a GPU."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from gufo.gguf import GGML_TYPE_BLOCK, parse_gguf, tensor_bytes


def config_report(config: dict) -> dict:
    if config.get("model_type") != "gigachat4":
        raise ValueError("Expected a GigaChat4 config")
    layers = config["num_hidden_layers"]
    full = config["full_attention_layers"]
    linear = layers - len(full)
    if len(set(full)) != len(full) or any(i < 0 or i >= layers for i in full):
        raise ValueError("Invalid attention layer indices")
    kh, vh = config["linear_num_key_heads"], config["linear_num_value_heads"]
    kd, vd = config["linear_key_head_dim"], config["linear_value_head_dim"]
    # Estimates describe named storage layouts, not actual engine allocations.
    recurrent = linear * vh * kd * vd * 4
    conv = linear * (2 * kh * kd + vh * vd) * config["linear_conv_kernel_dim"] * 4
    compact_per_token = len(full) * (
        config["kv_lora_rank"] + config["qk_rope_head_dim"] + config["index_head_dim"]
    ) * 2
    expanded_per_token = len(full) * (
        config["num_attention_heads"] * (config["qk_head_dim"] + config["v_head_dim"])
        + config["index_head_dim"]
    ) * 2
    return {
        "status": "configuration_only_not_inference_validation",
        "layers": layers,
        "linear_layers": linear,
        "mla_dsa_layer_indices_zero_based": full,
        "hidden_size": config["hidden_size"],
        "vocabulary": config["vocab_size"],
        "mtp_layers": config["num_nextn_predict_layers"],
        "dsa_top_k": config["index_topk"],
        "recurrent_fp32_bytes": recurrent,
        "conv_state_fp32_four_slots_bytes": conv,
        "hypothetical_fp16_cache_bytes_per_token": {
            "absorbed_mla_latent_rope_and_index": compact_per_token,
            "expanded_mha_k_v_and_index": expanded_per_token,
        },
        "cache_estimates_gib": [
            {"context": n, "compact": n * compact_per_token / 2**30,
             "expanded": n * expanded_per_token / 2**30}
            for n in (32768, 65536, 102400, 153600, 1048576)
        ],
        "excluded": ["weights", "MTP and DFlash2 state", "workspace", "snapshots",
                     "alignment", "driver allocations", "Windows commit accounting"],
    }


def inspect_gguf(path: Path) -> dict:
    # Existing repository reader uses read-only mmap, skips vocabulary arrays,
    # and never dereferences tensor payloads. File-backed mapping is not a copy.
    state = parse_gguf(path)
    if state["version"] not in (2, 3):
        raise ValueError("Unsupported GGUF version")
    if state["metadata"].get("general.architecture") != "gigachat4":
        raise ValueError("GGUF architecture is not gigachat4")
    seen, spans, inventory = set(), [], []
    for tensor in state["tensors"]:
        name = tensor["name"]
        if name in seen:
            raise ValueError(f"Duplicate tensor: {name}")
        seen.add(name)
        shape = tensor["shape"]
        if not shape or any(d <= 0 for d in shape):
            raise ValueError(f"Invalid shape: {name}")
        block = GGML_TYPE_BLOCK.get(tensor["type"])
        if block is None:
            raise ValueError(f"Unrecognized tensor encoding: {name}")
        if shape[-1] % block[0]:
            raise ValueError(f"Row is not quantization-block aligned: {name}")
        size = tensor_bytes(state, tensor)
        begin = state["data_offset"] + tensor["offset"]
        end = begin + size
        if begin < state["data_offset"] or end > state["file_size"]:
            raise ValueError(f"Incomplete/out-of-range tensor: {name}")
        spans.append((begin, end, name))
        inventory.append({**tensor, "bytes": size})
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("Overlapping tensor byte ranges")
    h = hashlib.sha256()
    with path.open("rb") as source:
        remaining = state["data_offset"]
        while remaining:
            chunk = source.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise ValueError("Truncated GGUF header")
            h.update(chunk)
            remaining -= len(chunk)
    return {
        "status": "header_and_ranges_only_not_payload_or_inference_validation",
        "path": str(path.resolve()), "file_bytes": state["file_size"],
        "header_sha256": h.hexdigest(), "metadata": state["metadata"],
        "architecture_metadata": state["user_kv"],
        "tensor_types": dict(Counter(t["type_name"] for t in inventory)),
        "mtp_named_tensors": [n for n in sorted(seen) if "nextn" in n.lower()],
        "tensors": inventory,
        "limitations": "No payload checksum, numerical validation or complete required-tensor schema check. Sparse incomplete downloads can pass size checks.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.config and not args.gguf:
        parser.error("Provide --config and/or --gguf")
    if args.output and any(p and p.resolve() == args.output.resolve()
                           for p in (args.config, args.gguf)):
        parser.error("Output must not overwrite an input")
    result = {}
    if args.config:
        result["configuration"] = config_report(json.loads(args.config.read_text(encoding="utf-8")))
    if args.gguf:
        result["gguf"] = inspect_gguf(args.gguf)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
