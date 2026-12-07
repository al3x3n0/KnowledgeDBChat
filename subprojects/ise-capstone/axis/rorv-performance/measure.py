#!/usr/bin/env python3
"""Compare correctness-checked stock rotate and RORV in the AXIS cycle model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
CANDIDATE = HERE.parent / "rorv-executable" / "rorv.axisl"
TARGETS = {
    "pack-abi-c": "axis_pack.h",
    "encode-c": "axis_encode.h",
    "lift-c": "axis_lift.h",
    "semantics-c": "axis_semantics.h",
    "exec-c": "axis_exec.h",
    "sim-c": "axis_sim.h",
    "pack-sim-c": "axis_pack_sim.c",
}


def timing_model(candidate: Path) -> str:
    original = candidate.read_text(encoding="utf-8")
    module, _, tail = original.rstrip().rpartition(")")
    if not module or tail:
        raise ValueError("Expected the executable AXIS module to end in )")
    forms = [
        """
  ; Stock operation timing is deliberately optimistic: unit issue interval 1,
  ; one-cycle latency, no predicate construction or destructive-operand copies.
  (defformat STOCK (bits 32)
    (fields (hi 31 15) (zm 14 10) (zn 9 5) (zd 4 0)))
"""
    ]
    for fixed, (name, operator) in enumerate(
        (("lsr", "lshr"), ("lsl", "shl"), ("orr", "or")), 16
    ):
        forms.append(
            f"""
  (definstruction stock_{name}
    (mnemonic STOCK_{name.upper()}) (isa sve1) (category simd) (format STOCK)
    (encoding (hi {fixed}))
    (operands (zd vreg i32 out) (zn vreg i32 in) (zm vreg i32 in))
    (asm "stock_{name} $zd, $zn, $zm")
    (semantics "Stock SVE {name.upper()} data operation with prepared inputs")
    (formal (vmap vni32 ((a zn) (b zm)) ({operator} i32 a b)))
    (latency 1) (throughput 1.0)
    (rationale "The stock sequence already has the counts and zeroed inactive lanes."))
"""
        )
    for latency, pipelined in itertools.product(range(1, 5), ("serial", "pipelined")):
        forms.append(
            f"""
  (defcore rotate_l{latency}_{pipelined}
    (kind rvmt) (implements sve1) (issue-width 4)
    (window (rob 32) (issue-queue 32) (commit-width 4))
    (front-end (fetch-width 4) (depth 2))
    (engine execute)
    (units (vec (count 2) (pipelined {str(pipelined == "pipelined").lower()}) (lanes 2)))
    (timing (latency (RORV {latency})) (unit (RORV vec) (STOCK_ vec))))
"""
        )
    return module + "".join(forms) + ")\n"


def benchmark(
    axis: str, clang: str, directory: Path, model_text: str
) -> tuple[str, str]:
    model = directory / "model.axisl"
    model.write_text(model_text, encoding="utf-8")
    subprocess.run([axis, "check", str(model)], check=True)
    for target, filename in TARGETS.items():
        subprocess.run(
            [axis, f"emit-{target}", str(model), "-o", str(directory / filename)],
            check=True,
        )
    executable = directory / "measure"
    subprocess.run(
        [
            clang,
            "-std=gnu11",
            "-O2",
            "-DAXIS_LIFT_OMIT_SEMANTICS",
            f"-I{directory}",
            str(HERE / "measure.c"),
            str(directory / TARGETS["pack-sim-c"]),
            "-o",
            str(executable),
        ],
        check=True,
    )
    raw = subprocess.run(
        [str(executable)], check=True, stdout=subprocess.PIPE, text=True
    ).stdout
    stock_assembly = subprocess.run(
        [
            clang,
            "--target=aarch64-linux-gnu",
            "-march=armv8.2-a+sve",
            "-ffreestanding",
            "-O3",
            "-S",
            "stock_rotate.c",
            "-o",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=HERE,
    ).stdout
    return raw, stock_assembly


def cycles_per_rotate(points: list[tuple[int, int]], streams: int) -> float:
    points = sorted(points)
    if [repetitions for repetitions, _ in points] != [31, 65, 127]:
        raise ValueError(f"Unexpected repetition counts in {points}")
    slopes = [
        (next_cycles - cycles) / ((next_reps - reps) * streams)
        for ((reps, cycles), (next_reps, next_cycles)) in zip(points, points[1:])
    ]
    if min(slopes) <= 0 or abs(slopes[0] - slopes[1]) / max(slopes) > 0.05:
        raise ValueError(f"Unstable cycles per rotate for {points}: {slopes}")
    return (points[-1][1] - points[0][1]) / ((points[-1][0] - points[0][0]) * streams)


def aggregate(output: str, minimum_gain: float) -> dict:
    runs = {}
    for row in csv.DictReader(io.StringIO(output)):
        key = (row["core"], row["arm"], int(row["input"]), int(row["streams"]))
        runs.setdefault(key, []).append((int(row["repetitions"]), int(row["cycles"])))
    checked_runs = sum(map(len, runs.values()))
    comparisons = []
    for latency, unit, streams in itertools.product(
        range(1, 5), ("pipelined", "serial"), (1, 8)
    ):
        core = f"rotate_l{latency}_{unit}"
        inputs = []
        for input_number in (0, 1):
            stock = cycles_per_rotate(
                runs.pop((core, "stock", input_number, streams)), streams
            )
            rorv = cycles_per_rotate(
                runs.pop((core, "rorv", input_number, streams)), streams
            )
            inputs.append(
                {
                    "stock_cycles_per_rotate": stock,
                    "rorv_cycles_per_rotate": rorv,
                    "speedup": stock / rorv,
                    "cycle_reduction": (stock - rorv) / stock,
                }
            )
        reductions = [row["cycle_reduction"] for row in inputs]
        if min(reductions) >= minimum_gain:
            outcome = "speedup"
        elif max(reductions) <= -minimum_gain:
            outcome = "regression"
        elif max(map(abs, reductions)) < minimum_gain:
            outcome = "within_threshold"
        else:
            outcome = "mixed"
        comparisons.append(
            {
                "core": core,
                "rorv_latency_cycles": latency,
                "rorv_pipelined": unit == "pipelined",
                "independent_streams": streams,
                "outcome": outcome,
                "input_0": inputs[0],
                "input_1": inputs[1],
            }
        )
    if runs:
        raise ValueError(f"Unexpected measurements: {list(runs)}")
    return {
        "measurement": "AXIS model cycles for register-resident 128-bit rotations",
        "minimum_relative_cycle_change": minimum_gain,
        "correctness_checked_runs": checked_runs,
        "assumptions": {
            "issue_width": 4,
            "vector_units": 2,
            "bits_per_unit_per_cycle": 128,
            "stock_instruction_latency_cycles": 1,
            "stock_inputs": "pre-normalized counts and inactive data zeroed once",
            "rorv_configurations": "one to four cycles, pipelined or non-pipelined",
            "end_to_end_timing": False,
        },
        "comparisons": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", default="axis")
    parser.add_argument("--clang", default="clang")
    parser.add_argument("--candidate", default=CANDIDATE, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--min-gain", default=0.05, type=float)
    args = parser.parse_args()
    if not 0 < args.min_gain < 1:
        parser.error("--min-gain must be between zero and one")
    model_text = timing_model(args.candidate)
    with TemporaryDirectory(prefix="axis-rorv-timing-") as scratch:
        raw, stock_assembly = benchmark(
            args.axis, args.clang, Path(scratch), model_text
        )
    result = aggregate(raw, args.min_gain)
    result["axis_description_sha256"] = hashlib.sha256(model_text.encode()).hexdigest()
    axis_version = subprocess.check_output([args.axis, "--version"], text=True).strip()
    axis_revision = Path("/etc/axis-build-rev")
    if axis_version.endswith("(unknown)") and axis_revision.is_file():
        axis_version = (
            axis_version.removesuffix("(unknown)")
            + f"({axis_revision.read_text().strip()})"
        )
    result["axis"] = axis_version
    result["clang"] = subprocess.check_output(
        [args.clang, "--version"], text=True
    ).splitlines()[0]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "model.axisl").write_text(model_text, encoding="utf-8")
    (args.out / "stock_rotate.s").write_text(stock_assembly, encoding="utf-8")
    (args.out / "cycles.csv").write_text(raw, encoding="utf-8")
    (args.out / "result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    for comparison in result["comparisons"]:
        row = comparison["input_1"]
        print(
            f"{comparison['core']:<22} {comparison['independent_streams']} streams "
            f"{row['stock_cycles_per_rotate']:.3f} → "
            f"{row['rorv_cycles_per_rotate']:.3f} cycles/vector "
            f"({row['speedup']:.2f}×, {comparison['outcome']})"
        )


if __name__ == "__main__":
    main()
