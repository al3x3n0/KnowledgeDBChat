#!/usr/bin/env python3
"""Extract the checked AXIS source, emitted semantics and proof from run evidence."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


def digest(content: bytes) -> str:
    return sha256(content).hexdigest()


def read_record(directory: Path, name: str, expected: str) -> dict:
    data = (directory / name).read_bytes()
    if digest(data) != expected:
        raise ValueError(
            f"{directory.name}/{name} does not match the evidence manifest"
        )
    return json.loads(data)


def collect(run_bundle: Path) -> tuple[dict, list[dict]]:
    """Select the latest emitted model with a matching check, proof and control."""
    manifest = (run_bundle / "manifest.jsonl").read_text(encoding="utf-8")
    models: dict[tuple[str, str], list[dict]] = {}
    for line in manifest.splitlines():
        entry = json.loads(line)
        if entry["tool"] not in {"axis_check", "axis_emit", "axis_prove"}:
            continue
        directory = run_bundle / entry["artifact_dir"]
        params = read_record(directory, "params.json", entry["params_sha256"])
        result = read_record(directory, "result.json", entry["result_sha256"])
        source = params.get("source")
        image = entry.get("image_id")
        if (
            not entry["succeeded"]
            or not result.get("success")
            or not source
            or not image
        ):
            continue
        data = result.get("data", {})
        kind = entry["tool"]
        if kind == "axis_emit" and (
            data.get("target") != "smt2"
            or data.get("truncated")
            or not data.get("artifact")
        ):
            continue
        if kind == "axis_prove" and data.get("verdict") not in {"sat", "unsat"}:
            continue
        models.setdefault((source, image), []).append(
            {
                "tool": kind,
                "sequence": entry["sequence"],
                "params": params,
                "data": data,
            }
        )

    matches = []
    for (source, image), rows in models.items():
        by_kind = {row["tool"]: row for row in rows if row["tool"] != "axis_prove"}
        proofs = {
            row["data"]["verdict"]: row for row in rows if row["tool"] == "axis_prove"
        }
        if {"axis_check", "axis_emit"} <= by_kind.keys() and {
            "unsat",
            "sat",
        } <= proofs.keys():
            emit = by_kind["axis_emit"]
            matches.append(
                (
                    emit["sequence"],
                    source,
                    image,
                    by_kind["axis_check"],
                    emit,
                    proofs,
                )
            )
    if not matches:
        raise ValueError(
            "No single pinned model has a check, complete SMT-LIB, proof and negative control"
        )
    _, source, image, validation, emit, proofs = max(
        matches, key=lambda match: match[0]
    )
    details = {
        "source": source,
        "semantics": emit["data"]["artifact"],
        "image": image,
        "check_sequence": validation["sequence"],
        "emit_sequence": emit["sequence"],
    }
    return details, [proofs["unsat"], proofs["sat"]]


def export(run_bundle: Path, output: Path, name: str, candidate: str) -> None:
    if re.fullmatch(r"[a-z][a-z0-9_-]*", name) is None:
        raise ValueError("Expected a lowercase bundle name")
    model, proofs = collect(run_bundle)
    output.mkdir(parents=True)
    (output / "proof").mkdir()
    source_file = f"{name}.axisl"
    source = model["source"].encode()
    semantics = model["semantics"].encode()
    (output / source_file).write_bytes(source)
    (output / "semantics.smt2").write_bytes(semantics)
    manifest = {
        "bundle": name,
        "candidate": candidate,
        "source": source_file,
        "semantics_file": "semantics.smt2",
        "provenance": {
            "platform_job_id": run_bundle.name,
            "axis_image_id": model["image"],
            "source_check_sequence": model["check_sequence"],
            "smtlib_emission_sequence": model["emit_sequence"],
        },
        "source_sha256": digest(source),
        "semantics_sha256": digest(semantics),
        "obligations": [],
    }
    for proof, proof_name in zip(proofs, ("equivalence", "negative_control")):
        file = f"proof/{proof_name}.smt2"
        obligation = proof["params"]["obligation"].encode()
        (output / file).write_bytes(obligation)
        manifest["obligations"].append(
            {
                "file": file,
                "expect": proof["data"]["verdict"],
                "claim": proof_name.replace("_", " "),
                "evidence_sequence": proof["sequence"],
                "sha256": digest(obligation),
            }
        )
    (output / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    try:
        export(args.run_bundle, args.output, args.name, args.candidate)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
