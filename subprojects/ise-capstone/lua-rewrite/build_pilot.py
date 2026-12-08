"""Build the Lua pilot and its deployment manifest from a pinned lab checkout."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

LAB_COMMIT = "56760a3f1fdfed78dc8ddf7e79ba3acc3af9443c"
PILOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lab", required=True, type=Path, help="Local kdbc-uarch-lab checkout"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="Wheel and manifest directory"
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="lua-pilot-") as tmp:
        root = Path(tmp)
        archive = root / "lab.tar"
        source = root / "source"
        wheels = root / "wheels"
        subprocess.run(
            [
                "git",
                "-C",
                str(args.lab),
                "archive",
                "--format=tar",
                "-o",
                str(archive),
                LAB_COMMIT,
            ],
            check=True,
        )
        with tarfile.open(archive) as tar:
            tar.extractall(source, filter="data")
        subprocess.run(
            [
                "patch",
                "--batch",
                "--forward",
                "-p1",
                "-i",
                str(PILOT / "uarch-lab-pilot.patch"),
            ],
            cwd=source,
            check=True,
        )
        shutil.copy2(
            PILOT / "repository_rewrite_tool.py",
            source / "src" / "kdbc_uarch_lab",
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-index",
                "--no-cache-dir",
                "--no-deps",
                "--no-build-isolation",
                "--wheel-dir",
                str(wheels),
                str(source),
            ],
            check=True,
        )
        (wheel,) = wheels.glob("*.whl")
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        manifest = {
            "programs": [{"name": "uarch_lab", "wheel": wheel.name, "sha256": digest}]
        }
        args.out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(wheel, args.out)
        (args.out / "programs-lua-pilot.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
