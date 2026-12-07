# Formal output for instruction-extension research

The uarch_lab program can validate an AXIS Lisp description with axis_check,
emit SMT-LIB with axis_emit, and check a difference query with axis_prove.
The worker needs the program's axis-research sandbox image with AXIS and Z3
available inside it. The agent's tool calls store the exact source, solver
query, and emitted text in the run evidence bundle.

## Run the formalization stage

Use sve-formal-campaign.json as the request body for
POST /api/v1/research/campaigns. Replace the first item's detail with the
shortlisted instruction, the baseline evidence, and the semantics to verify.
The job selects its tool calls and can revise the model after validation
failures. Its completion contract requires the AXIS check, a complete
SMT-LIB emission, an unsat equivalence result, an intact evidence bundle,
and a saved knowledge-base note.

An equivalence obligation should compare the emitted instruction semantics
with a separately expressed reference and assert that the outputs differ.
A negative control should intentionally change the reference and produce sat.
Keep each check in its own query. Record the exact widths, lane and predicate
behavior, and whether any encoding in the model is experimental.

## Recheck an archived research bundle

Export a run's matching description, SMT-LIB and solver queries as separate files.
The exporter checks the original tool record hashes and links the check,
emission and proof to one source and pinned image.

~~~sh
python3 subprojects/ise-capstone/axis/export_formal.py \
  /path/to/platform-job-bundle subprojects/ise-capstone/axis/bundles/rorv \
  --name rorv --candidate 'SVE per-lane variable rotate-right'
~~~

Put AXIS and Z3 on PATH and run the verifier against a bundled instruction.

~~~sh
python3 subprojects/ise-capstone/axis/verify.py rorv
~~~

The verifier regenerates SMT-LIB from the .axisl source and reruns the recorded
equivalence and negative-control obligations. A proof covers only the modeled
semantics and the stated operands and widths.

## Execute the generated RORV model

The executable revision in rorv-executable retains the original formal
semantics and uses the separate predicate register class. The original
AXIS description and proof remain available in bundles/rorv.

~~~sh
python3 subprojects/ise-capstone/axis/rorv-executable/verify.py
~~~

This needs AXIS and Clang on PATH. It regenerates the encoder, lifter,
functional simulator and LLVM IR from the revised description. The test
executes encoded instruction words, checks all predicate masks and rotate
counts, and tests register-number overlap and destination aliasing. Every
result is compared with an independent scalar reference. The encoding is
local to the AXIS model. The emitted LLVM IR represents instruction
semantics, and the SelectionDAG emitter currently has no RORV pattern.

## Measure RORV speedup

Run the benchmark with AXIS `b8953c0` and Clang on PATH, or supply their
paths with `--axis` and `--clang`.

~~~sh
python3 subprojects/ise-capstone/axis/rorv-performance/measure.py --out ./timing
~~~

The runner builds an execution-driven AXIS timing model and compares one
dependent rotate chain with eight independent chains. The stock reference
uses two shifts and one OR, with one-cycle shifts, prepared counts, and
inactive lanes zeroed before timing. The modeled stock operations also have
separate destinations. Clang compiles the stock SVE intrinsics to assembly
for inspection. The timed workload covers the register-resident compute
slice at 128-bit vector length.

Each timed run checks the final lane values against a scalar reference.
Three workload lengths let the runner estimate steady-state cycles per
vector and check that the slopes agree. `result.json` reports stock cycles
divided by candidate cycles as the speedup. A gain or regression must clear
the relative cycle-change threshold on both data sets. The default is 5%.
Keep `cycles.csv`, `model.axisl`, and `stock_rotate.s` with that result.

To make the recipe available to an agent, build the AXIS/Clang image from
`rorv-performance/Dockerfile` using the cached AXIS and sandbox base images,
then make the resulting image available to the workers and allowlist it.
Export the skill and use the Sandbox Skills UI to create a draft, run its
control, and activate it.

~~~sh
docker build --network none --pull=false -t kdbc-rorv-performance:local \
  subprojects/ise-capstone/axis/rorv-performance
python3 subprojects/ise-capstone/axis/rorv-performance/export_skill.py \
  --image kdbc-rorv-performance:local > rorv-performance-skill.json
~~~

The skill can supply `skill_rorv_performance` evidence through the existing
`run_sandbox_skill` tool. Its scope is AXIS cycle-model timing of RORV.
Application performance, custom-op gem5 timing, and realized hardware costs
require separate measurements.
