#!/usr/bin/env python3
"""Export the RORV measurement recipe as a KnowledgeDBChat sandbox skill."""

import argparse
import json

from measure import CANDIDATE, HERE


def manifest(image: str) -> dict:
    return {
        "id": "rorv_performance",
        "name": "Measure RORV speedup",
        "description": (
            "Measure the proposed zeroing 32-bit SVE RORV against stock SVE shifts "
            "and OR in an AXIS cycle model. Use after verifying RORV semantics."
        ),
        "image": image,
        "procedure": (
            "Run the control command with collect_result=true. The default input is "
            "the verified AXIS RORV model. For a compatible revision, supply "
            "candidate.axisl in files and pass --candidate candidate.axisl. Keep the "
            "same encoding shape and register layout as the default model. The report "
            "contains correctness-checked cycles per vector, speedup over stock, "
            "and the outcome for each latency, unit and workload. Report regressions "
            "and the modeled scope alongside gains. Preserve the AXIS source, stock "
            "assembly, and raw cycles for reproduction."
        ),
        "files": {
            **{
                f"rorv-performance/{name}": (HERE / name).read_text(encoding="utf-8")
                for name in ("measure.py", "measure.c", "stock_rotate.c")
            },
            "rorv-executable/rorv.axisl": CANDIDATE.read_text(encoding="utf-8"),
        },
        "result": {
            "fields": {
                "measurement": "string",
                "minimum_relative_cycle_change": "number",
                "correctness_checked_runs": "number",
                "assumptions": "object",
                "comparisons": "array",
                "axis_description_sha256": "string",
                "axis": "string",
                "clang": "string",
            }
        },
        "control": {"command": "python3 skill/rorv-performance/measure.py --out ."},
        "perishable": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image", required=True, help="Allowlisted AXIS/Clang sandbox image"
    )
    print(json.dumps(manifest(parser.parse_args().image), indent=2))
