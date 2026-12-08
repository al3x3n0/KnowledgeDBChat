"""Pilot uarch_lab tool for a bound, built repository fixture."""
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

IMAGE = "ghcr.io/al3x3n0/kdbc-compiler-research:latest"
NAME = "evaluate_repository_rewrite"


def tool_spec():
    from app.agent_core.tool_specs.spec import ToolSpec

    return ToolSpec(
        name=NAME,
        description="Relink the prepared Lua 5.4.6 interpreter, replacing luaS_hashlongstr with your AArch64 assembly. The tool checks actual execution of the replaced symbol, exact hash output and object state, the upstream basic suite, and paired application timing. The original interpreter objects, benchmark, and environment are fixed by the study.",
        parameters={
            "type": "object",
            "properties": {
                "replacement_asm": {
                    "type": "string",
                    "description": "GNU AArch64 assembly exporting only luaS_hashlongstr.",
                },
                "label": {
                    "type": "string",
                    "description": "Short description of your rewrite.",
                },
            },
            "required": ["replacement_asm"],
        },
        effects="write",
        cost_tier="high",
        produces=("repository_rewrite_result",),
        typical_seconds=90,
        consumes="replacement AArch64 assembly and a predeclared repository build; yields correctness and paired interpreter timing",
    )


def fixture():
    return Path(os.environ["KDBC_REPOSITORY_FIXTURE"])


async def evaluate(assembly, label, *, holdout=False):
    from app.services import agent_sandbox_runtime
    from kdbc_uarch_lab.agent_restructure import judge_speed

    if not 0 < len(assembly) <= 24_000:
        return {
            "success": False,
            "error": "Supply 1–24000 characters of replacement assembly",
        }
    if (
        not agent_sandbox_runtime.execution_enabled()
        or IMAGE not in agent_sandbox_runtime.allowed_images()
    ):
        return {
            "success": False,
            "error": "The allowlisted repository sandbox is unavailable",
        }
    if not os.environ.get("KDBC_REPOSITORY_FIXTURE"):
        return {
            "success": False,
            "error": "Configure KDBC_REPOSITORY_FIXTURE on the research worker",
        }
    root = fixture()
    source = root / "lua-5.4.6/src"
    required = [source / "lua.o", root / "lua-5.4.6-tests/all.lua"]
    required.extend(
        root / name for name in ("relink_measure.py", "workload.lua", "hash_oracle.c")
    )
    if not all(path.is_file() for path in required):
        return {
            "success": False,
            "error": "The bound Lua fixture is missing build or test artifacts",
        }
    with TemporaryDirectory(prefix="lua-repository-rewrite-") as workdir:
        work = Path(workdir)
        (work / "objects").mkdir()
        (work / "headers").mkdir()
        for src in source.glob("*.o"):
            if src.name != "luac.o":
                shutil.copy2(src, work / "objects" / src.name)
        for src in source.glob("*.h"):
            shutil.copy2(src, work / "headers" / src.name)
        shutil.copytree(root / "lua-5.4.6-tests", work / "tests")
        for name in ("relink_measure.py", "workload.lua", "hash_oracle.c"):
            shutil.copy2(root / name, work / name)
        (work / "candidate.s").write_text(assembly)
        command = "python3 relink_measure.py" + (
            " --holdout --trials 15" if holdout else ""
        )
        rc, stdout, stderr = await agent_sandbox_runtime.run_in_sandbox(
            command,
            workdir,
            image=IMAGE,
            timeout_seconds=260,
        )
        if rc:
            return {
                "success": False,
                "error": f"Repository candidate failed (exit {rc})",
                "data": {"detail": (stderr or stdout)[-2500:]},
            }
        report = json.loads((work / "result.json").read_text())
        report["upstream_suite_logs"] = {
            arm: "\n".join((work / f"tests-{arm}.log").read_text().splitlines()[-6:])
            for arm in ("orig", "cand")
        }
    for workload in report["measurements"]:
        series = {
            basis: {arm: [] for arm in ("orig", "cand", "control")}
            for basis in ("cpu_us", "wall_us")
        }
        for trial in workload["trials"]:
            for basis in series:
                series[basis][trial["arm"]].append(trial[basis])
        workload["timing"] = judge_speed(
            series["wall_us"],
            baseline="orig",
            candidate="cand",
            ceiling=None,
            load=report["load_average"],
            cpus=report["cpu_count"],
            cpu_timings=series["cpu_us"],
            control="control",
        )
    timing = report["measurements"][0]["timing"]
    return {
        "success": True,
        "data": report,
        "findings": [
            {
                "type": "repository_rewrite_result",
                "title": f"{label}: {timing['verdict']}",
                "verdict": timing["verdict"],
                "median_speedup": timing.get("median_speedup"),
                "basic_tests_passed": report["basic_tests_passed"],
                "verified_relink": True,
            }
        ],
    }


def provider(_executor):
    from app.services.agent_tool_providers.base import FunctionToolProvider

    async def run(params, _context):
        return await evaluate(
            str(params.get("replacement_asm") or ""),
            str(params.get("label") or "Lua candidate"),
        )

    return FunctionToolProvider(
        name="uarch_lab_repository_pilot", modes={"autonomous"}, handlers={NAME: run}
    )
