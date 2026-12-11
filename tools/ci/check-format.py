#!/usr/bin/env python3
"""Run the same C++ formatting check locally and in CI."""

import argparse
import contextlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fix", action="store_true", help="format files in place")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    # BEGIN GENERATED VENDORED PATHS
    excluded = (
        "src/families/qwen/qwen4exp_mmq/",
        "src/models/deepseek41flash/kernels/rocm/backend.hip.cpp",
        "src/models/deepseek41flash/kernels/rocm/mmq/",
        "src/models/deepseek41flash/kernels/rocm/resident_api.h",
        "src/models/deepseek41flash/runtime/model.h",
        "src/models/deepseek41flash/runtime/model_data.cpp",
        "src/models/deepseek41flash/runtime/model_data_internal.h",
        "src/models/deepseek41flash/runtime/native_internal.h",
        "src/models/deepseek41flash/runtime/sampling.cpp",
        "src/models/deepseek41flash/runtime/tensor_types.h",
        "src/models/deepseek41flash/runtime/tokenizer.cpp",
    )
    # END GENERATED VENDORED PATHS
    files = sorted(
        str(path.relative_to(root))
        for directory in ("include", "src", "tests")
        for path in (root / directory).rglob("*")
        if path.is_file()
        and path.suffix in {".cpp", ".h", ".hpp"}
        and not {"fixtures", "vendor"}.intersection(path.relative_to(root).parts)
        and not path.relative_to(root).as_posix().startswith(excluded)
    )
    flags = ["-i"] if args.fix else ["--dry-run", "--Werror"]
    # Windows checkouts commonly use CRLF. clang-format can treat raw strings
    # differently with CRLF than with the identical LF input used in Linux CI.
    # Format a canonical text mirror; do not rewrite the checkout just to check.
    mirror = tempfile.TemporaryDirectory() if os.name == "nt" else contextlib.nullcontext(None)
    with mirror as temporary:
        work = Path(temporary) if temporary else root
        if temporary:
            configs = {root / ".clang-format"}
            for name in files:
                path = root / name
                target = work / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
                configs.update(parent / ".clang-format" for parent in path.parents
                               if parent == root or root in parent.parents)
            for config in configs:
                if config.is_file():
                    destination = work / config.relative_to(root)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(config, destination)
        # Keep below Windows' command-line limit as the source tree grows.
        status = 0
        for offset in range(0, len(files), 64):
            result = subprocess.run(["clang-format", *flags, *files[offset:offset + 64]], cwd=work)
            status = status or result.returncode
        if temporary and args.fix and status == 0:
            for name in files:
                path = root / name
                before, after = path.read_bytes(), (work / name).read_bytes()
                if b"\r\n" in before:
                    after = after.replace(b"\n", b"\r\n")
                if before != after:
                    path.write_bytes(after)
    if status == 0:
        print(f"PASS: {'Formatted' if args.fix else 'Checked'} {len(files)} C++ files")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
