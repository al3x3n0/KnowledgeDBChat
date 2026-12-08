"""Trusted Lua fixture driver, executed only in the offline worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import tempfile
import time


ROOT = Path.cwd()
SYMBOL = "luaS_hashlongstr"
OBJECT = "lstring.o"
# Member order from the upstream Lua 5.4.6 Linux build.
LIB_ORDER = "lapi lcode lctype ldebug ldo ldump lfunc lgc llex lmem lobject lopcodes lparser lstate lstring ltable ltm lundump lvm lzio lauxlib lbaselib lcorolib ldblib liolib lmathlib loadlib loslib lstrlib ltablib lutf8lib linit".split()
ARM = ("orig", "cand", "control")
SMOKE = [
    ("string_table", 221, 2),
    ("short_keys", 189, 1),
    ("numeric_table", 147, 2),
    ("parse", 223, 2),
]
SEARCH = [("string_table", 24000, None)]
# Freeze the rounds from the first host-calibrated holdout so a replay uses
# the same workload even when the machine load changes.
HOLDOUT = [
    ("string_table", 32531, 16),
    ("short_keys", 65017, 16),
    ("numeric_table", 93023, 32),
    ("parse", 5003, 32),
]


def shell_free(*args):
    run = subprocess.run(args, text=True, capture_output=True, timeout=40)
    if run.returncode:
        raise ValueError(f"{args[0]} exited {run.returncode}: {run.stderr[-1200:]}")
    return run.stdout


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def link(objects, destination, replacement):
    by_name = {path.stem: path for path in objects}
    members = [by_name[name] for name in LIB_ORDER]
    (main,) = (path for path in objects if path.stem not in LIB_ORDER)
    archive = f"{destination}-lib.a"
    if replacement is None:
        shell_free("llvm-ar", "rcs", archive, *members)
        shell_free("clang", "-o", destination, main, archive, "-lm", "-Wl,-E", "-ldl")
        return
    shell_free("clang", "-c", replacement, "-o", "replacement.o")
    nm = shell_free("llvm-nm", "--defined-only", "--extern-only", "replacement.o")
    if [line.split()[-1] for line in nm.splitlines()] != [SYMBOL]:
        raise ValueError(f"The replacement must define exactly one global, {SYMBOL}")
    (original,) = (path for path in objects if path.name == OBJECT)
    weakened = Path("weakened") / OBJECT
    weakened.parent.mkdir(exist_ok=True)
    shell_free("llvm-objcopy", "--weaken-symbol", SYMBOL, original, weakened)
    shell_free(
        "llvm-ar",
        "rcs",
        archive,
        *(weakened if path == original else path for path in members),
    )
    shell_free(
        "clang",
        "-o",
        destination,
        main,
        archive,
        "replacement.o",
        "-lm",
        "-Wl,-E",
        "-ldl",
    )


def suite(name):
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        tests = Path(scratch) / "tests"
        shutil.copytree("tests", tests)
        run = subprocess.run(
            [ROOT / name, "-e", "_U=true", "all.lua"],
            cwd=tests,
            text=True,
            capture_output=True,
            timeout=90,
        )
        (ROOT / f"tests-{name}.log").write_text(run.stdout + run.stderr)
        if run.returncode or "final OK" not in run.stdout:
            raise ValueError(
                f"{name} failed Lua's basic suite (exit {run.returncode}): {run.stderr[-800:]}"
            )


def cpu_time():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def execute(name, mode, n, rounds, *, check=True):
    before_cpu = cpu_time()
    before_wall = time.monotonic()
    run = subprocess.run(
        [ROOT / name, "workload.lua", mode, str(n), str(rounds)],
        text=True,
        capture_output=True,
        timeout=45,
    )
    cpu_us = round((cpu_time() - before_cpu) * 1_000_000)
    wall_us = round((time.monotonic() - before_wall) * 1_000_000)
    if check and run.returncode:
        raise ValueError(f"{name}/{mode} exited {run.returncode}: {run.stderr[-600:]}")
    return run, cpu_us, wall_us


def calibrate(mode, n):
    for rounds in (1, 2, 4, 8, 16, 32, 64):
        _, cpu_us, _ = execute("orig", mode, n, rounds)
        if cpu_us >= 190_000:
            return rounds
    raise ValueError(f"Unable to calibrate {mode} above the timing floor")


def measure(mode, n, fixed_rounds, count):
    rounds = fixed_rounds or calibrate(mode, n)
    expected = execute("orig", mode, n, rounds)[0].stdout
    for name in ("cand", "control"):
        if execute(name, mode, n, rounds)[0].stdout != expected:
            raise ValueError(f"{name} differs from baseline on {mode}")
    trials = []
    for i in range(count):
        for name in ARM[i % len(ARM) :] + ARM[: i % len(ARM)]:
            run, cpu_us, wall_us = execute(name, mode, n, rounds)
            if run.stdout != expected:
                raise ValueError(
                    f"{name} differs from baseline on timed {mode} trial {i}"
                )
            trials.append(
                {"pair": i, "arm": name, "cpu_us": cpu_us, "wall_us": wall_us}
            )
    return {
        "mode": mode,
        "n": n,
        "rounds": rounds,
        "stdout": expected,
        "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--trials", type=int, choices=(7, 15), default=7)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    objects = sorted(Path("objects").glob("*.o"))
    if len(objects) != 33 or not any(path.name == "lua.o" for path in objects):
        raise ValueError(
            "Expected the 33 interpreter objects from the pinned Lua build"
        )
    baseline_inputs = {path.name: sha(path) for path in objects}
    link(objects, "orig", None)
    link(objects, "cand", "candidate.s")
    shutil.copy2("orig", "control")
    trap = Path("trap.s")
    trap.write_text(
        f".text\n.globl {SYMBOL}\n.type {SYMBOL}, %function\n{SYMBOL}:\n brk #0\n ret\n"
    )
    link(objects, "trap", trap)
    trapped = execute("trap", "string_table", 200, 1, check=False)[0]
    if trapped.returncode != -5:
        raise ValueError(
            f"Reachability control did not receive SIGTRAP: {trapped.returncode}"
        )
    suite("orig")
    suite("cand")
    shell_free(
        "clang", "-O2", "-Iheaders", "-c", "hash_oracle.c", "-o", "hash_oracle.o"
    )
    oracle_objects = [path for path in objects if path.name != "lua.o"] + [
        Path("hash_oracle.o")
    ]
    link(oracle_objects, "oracle-orig", None)
    link(oracle_objects, "oracle-cand", "candidate.s")
    oracle = shell_free("./oracle-orig")
    if shell_free("./oracle-cand") != oracle:
        raise ValueError("The replacement disagrees with the independent hash oracle")
    for mode, n, rounds in SMOKE:
        if (
            execute("orig", mode, n, rounds)[0].stdout
            != execute("cand", mode, n, rounds)[0].stdout
        ):
            raise ValueError(f"Smoke check differs for {mode}")
    cases = HOLDOUT if args.holdout else SEARCH
    measurements = [measure(mode, n, rounds, args.trials) for mode, n, rounds in cases]
    assert baseline_inputs == {path.name: sha(path) for path in objects}
    payload = {
        "symbol": SYMBOL,
        "original_object_sha256": baseline_inputs[OBJECT],
        "object_hashes": baseline_inputs,
        "candidate_assembly_sha256": sha(Path("candidate.s")),
        "original_elf_sha256": sha(Path("orig")),
        "candidate_elf_sha256": sha(Path("cand")),
        "basic_tests_passed": True,
        "oracle": oracle.strip(),
        "smoke_checks": len(SMOKE),
        "reachability_control": "SIGTRAP",
        "load_average": os.getloadavg()[0],
        "cpu_count": os.cpu_count(),
        "measurements": measurements,
    }
    Path("result.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
