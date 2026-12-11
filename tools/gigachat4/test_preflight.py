"""Synthetic GGUF fixtures: no model weights or GPU required."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from preflight import ROOT, config_report, inspect_gguf


def string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def fixture(arch="gigachat4", truncate=False, overlap=False):
    names = ["blk.32.nextn.eh_proj.weight", "test.weight"] if overlap else ["test.weight"]
    result = b"GGUF" + struct.pack("<IQQ", 3, len(names), 1)
    result += string("general.architecture") + struct.pack("<I", 8) + string(arch)
    for name in names:
        result += string(name) + struct.pack("<IQQIQ", 2, 4, 2, 0, 0)
    result += b"\x00" * (-len(result) % 32)
    result += b"\x00" * (31 if truncate else 32)
    return result


class PreflightTest(unittest.TestCase):
    def inspect(self, **kwargs):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.gguf"
            path.write_bytes(fixture(**kwargs))
            return inspect_gguf(path)

    def test_inventory(self):
        result = self.inspect()
        self.assertEqual(result["tensor_types"], {"F32": 1})
        self.assertEqual(result["tensors"][0]["shape"], [2, 4])
        self.assertEqual(result["tensors"][0]["bytes"], 32)
        self.assertIn("not_payload", result["status"])

    def test_wrong_model_rejected(self):
        with self.assertRaisesRegex(ValueError, "architecture"):
            self.inspect(arch="qwen")

    def test_incomplete_rejected(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.inspect(truncate=True)

    def test_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            self.inspect(overlap=True)

    def test_config_and_memory_units(self):
        path = ROOT / "docs/internal/models/gigachat4/references/GigaChat4-37B-A4B__config.json"
        config = json.loads(path.read_text())
        result = config_report(config)
        self.assertEqual(result["linear_layers"], 24)
        self.assertEqual(result["recurrent_fp32_bytes"], 48 * 1024**2)
        self.assertEqual(result["conv_state_fp32_four_slots_bytes"], 3 * 1024**2)
        config["full_attention_layers"].append(3)
        with self.assertRaisesRegex(ValueError, "indices"):
            config_report(config)


if __name__ == "__main__":
    unittest.main()
