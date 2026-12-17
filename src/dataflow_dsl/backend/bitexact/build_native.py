"""Build the optional packed DOT and VPU kernels for the running CPython."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory


def build(output: Path, *, cxx: str | None = None) -> Path:
    """Place a single importable module in output. Never run at package import."""
    if sys.implementation.name != "cpython" or sys.platform == "win32":
        raise RuntimeError("native W4 currently targets CPython on Linux or macOS")
    command = shlex.split(cxx or os.environ.get("CXX") or "c++")
    if not command or not shutil.which(command[0]):
        raise RuntimeError("a C++ compiler is needed for the optional W4 extension")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / ("_dataflow_dsl_w4" + sysconfig.get_config_var("EXT_SUFFIX"))
    sources = [Path(__file__).with_name(name) for name in ("w4.cpp", "vpu.cpp")]
    flags = ["-std=c++17", "-O3", "-fPIC", "-shared"]
    if sys.platform == "darwin":
        flags += ["-undefined", "dynamic_lookup"]
    with TemporaryDirectory(dir=output) as tmp:
        library = Path(tmp) / target.name
        subprocess.run([*command, *flags, "-I", sysconfig.get_path("include"), *sources, "-o", library],
                       check=True, env=dict(os.environ, TMPDIR=tmp))
        library.replace(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/native"))
    parser.add_argument("--cxx")
    args = parser.parse_args()
    path = build(args.output, cxx=args.cxx)
    print(path)
    print(f"export PYTHONPATH={shlex.quote(str(path.parent))}:$PYTHONPATH")


if __name__ == "__main__":
    main()
