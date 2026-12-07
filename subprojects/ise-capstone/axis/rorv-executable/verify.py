#!/usr/bin/env python3
"""Regenerate and execute the RORV functional model and LLVM semantics."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
FORMAL = HERE.parent / "bundles" / "rorv"
TARGETS = {
    "smt2": "semantics.smt2",
    "encode-c": "axis_encode.h",
    "lift-c": "axis_lift.h",
    "semantics-c": "axis_semantics.h",
    "exec-c": "axis_exec.h",
    "sim-c": "axis_sim.h",
    "llvm-ir": "axis_semantics.ll",
    "llvm-patterns": "axis_patterns.td",
}


def generate(axis: str, source: Path, destination: Path) -> None:
    subprocess.run([axis, "check", str(source)], check=True)
    for target, filename in TARGETS.items():
        subprocess.run(
            [axis, f"emit-{target}", str(source), "-o", str(destination / filename)],
            check=True,
        )


def verify_generated(generated: Path, clang: str) -> dict[str, str | int]:
    original = FORMAL / "semantics.smt2"
    if (generated / TARGETS["smt2"]).read_bytes() != original.read_bytes():
        raise ValueError("The executable revision changed the proven SMT-LIB")

    with TemporaryDirectory(prefix="rorv-build-") as workdir:
        executable = str(Path(workdir) / "check")
        subprocess.run(
            [
                clang,
                "-std=c11",
                "-O2",
                "-Wno-override-module",
                f"-I{generated}",
                str(HERE / "check.c"),
                str(generated / TARGETS["llvm-ir"]),
                "-o",
                executable,
            ],
            check=True,
        )
        run = subprocess.run([executable], check=True, capture_output=True, text=True)

    patterns = (generated / TARGETS["llvm-patterns"]).read_text(encoding="utf-8")
    return {
        "execution": run.stdout.strip(),
        "selectiondag_patterns_emitted": sum(
            line.lstrip().startswith("def : Pat") for line in patterns.splitlines()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", default="axis")
    parser.add_argument("--clang", default="clang")
    parser.add_argument("--generated-dir", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="rorv-generated-") as temporary:
        generated = args.generated_dir or Path(temporary)
        if args.generated_dir is None:
            generate(args.axis, HERE / "rorv.axisl", generated)
        result = verify_generated(generated, args.clang)
    print(result["execution"])
    print(f"SelectionDAG patterns emitted: {result['selectiondag_patterns_emitted']}")


if __name__ == "__main__":
    main()
