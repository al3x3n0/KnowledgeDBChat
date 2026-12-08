"""Validate that the baseline relinks identically and the edited symbol is live."""
import json
import os
from pathlib import Path
import resource
import shutil
import tempfile

import relink_measure as bench


def main():
    root = Path.cwd()
    stock = root / "lua-5.4.6/src"
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="lua-preflight-", dir=root) as scratch:
        try:
            os.chdir(scratch)
            bench.ROOT = Path(scratch)
            shutil.copy2(root / "workload.lua", "workload.lua")
            objects = [p for p in stock.glob("*.o") if p.name != "luac.o"]
            bench.link(objects, "orig", None)
            expected = bench.sha(stock / "lua")
            actual = bench.sha(Path("orig"))
            trap = Path("trap.s")
            trap.write_text(
                f".text\n.globl {bench.SYMBOL}\n.type {bench.SYMBOL}, %function\n{bench.SYMBOL}:\n brk #0\n ret\n"
            )
            bench.link(objects, "trap", trap)
            baseline = bench.execute("orig", "string_table", 200, 1)[0]
            candidate = bench.execute("trap", "string_table", 200, 1, check=False)[0]
            result = {
                "stock_sha256": expected,
                "relinked_sha256": actual,
                "byte_identical_baseline": actual == expected,
                "stock_stdout": baseline.stdout,
                "reachability_exit": candidate.returncode,
            }
            (root / "relink-preflight.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
            print(json.dumps(result))
            if actual != expected:
                raise ValueError("Relinking changed the stock executable")
            if candidate.returncode != -5:
                raise ValueError("The prepared replacement was not reached")
        finally:
            os.chdir(root)


if __name__ == "__main__":
    main()
