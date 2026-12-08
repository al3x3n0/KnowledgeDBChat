# Lua repository rewrite pilot

This pilot adds `evaluate_repository_rewrite` to `uarch_lab`. It takes GNU
AArch64 assembly for Lua 5.4.6's `luaS_hashlongstr`, relinks the complete
interpreter, and returns correctness checks, raw timings, and a speed verdict.
The source checkout, target symbol, and workload are supplied by this study.

## Build and install

Use Python 3.11 or later with setuptools 68 or later, pip, Git, and patch.
Build from the pinned commit in a local `kdbc-uarch-lab` checkout.

```sh
python3 build_pilot.py --lab /path/to/kdbc-uarch-lab --out /path/to/deployment
```

The output contains the wheel and its SHA-256 deployment manifest. Install
the wheel with the research program bundle installer or into a compatible
API and worker environment. The pilot was exercised with KnowledgeDBChat
core revision `e862513`.

## Prepare the worker fixture

Place the [Lua source archive](https://www.lua.org/ftp/) and [matching test
suite archive](https://www.lua.org/tests/) beside the fixture files. The
archive names and SHA-256 checksums are in `sources.sha256`. Build the ARM64
compiler image from the supplied Dockerfile if the worker needs it.

```sh
docker build --platform linux/arm64 -t ghcr.io/al3x3n0/kdbc-compiler-research:latest .
docker run --rm --platform linux/arm64 --network none \
  -v "$PWD:/fixture" -w /fixture \
  ghcr.io/al3x3n0/kdbc-compiler-research:latest sh prepare.sh
docker run --rm --platform linux/arm64 --network none \
  -v "$PWD:/fixture" -w /fixture \
  ghcr.io/al3x3n0/kdbc-compiler-research:latest python3 relink_preflight.py
```

The image ID used for the recorded measurements was
`sha256:6e760f3c7ef4650898b79b9f6e16bd38e399a96644d1c1960cb52016e61d6cf6`.
The Dockerfile pins the base image and resolves LLVM from its package
repository at build time. For image-identical replay use that original
compiler image. Set `KDBC_REPOSITORY_FIXTURE` to the prepared directory as
seen by the worker. The platform's sandbox execution and image policy apply.

## Evaluate

Use the tool with `replacement_asm` and an optional `label` during search.
For holdout measurements, call the same wheel in a configured worker
environment with a saved candidate.

```python
import asyncio
import json
from pathlib import Path

from kdbc_uarch_lab.repository_rewrite_tool import evaluate

assembly = Path("structured-candidate.s").read_text()
report = asyncio.run(evaluate(assembly, "Lua fixed holdout", holdout=True))
Path("fixed-holdout-replay.json").write_text(json.dumps(report, indent=2) + "\n")
```

The holdout uses fixed input sizes and iteration counts in four workloads.
Each workload records 15 rotations of the baseline, candidate, and a
byte-identical baseline control. Each trial compares the program output
with the baseline. Correctness also covers the upstream basic suite,
1,664 oracle calls, and a reachability check for the replaced symbol.
