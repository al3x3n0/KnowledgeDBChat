# KnowledgeOps Lab CLI

Install `kdbc` from the repository root with Rust and Cargo.

```sh
cargo install --path tools/kdbc --locked
```

Set `KDBC_URL` to your deployment URL. It defaults to the local gateway at
`http://localhost:23000`. You can also pass `--url` for a single invocation.

## Sign in and find context

Read your password without echo and pipe it to `auth login`. The command
returns an account token on stdout. Keep it in the current shell session.

```sh
printf 'Password: ' >&2
read -rs password
printf '\n' >&2
token="$(printf '%s\n' "$password" | kdbc auth login --username alice)"
unset password
export KDBC_TOKEN="$token"
unset token

kdbc auth whoami
kdbc search "cache behavior" --mode keyword
kdbc sources
kdbc campaigns list
kdbc review
kdbc context "$TRACE_ID" --text
kdbc notes list --query "cache"
kdbc notes get "$NOTE_ID" --markdown
```

## Discover and run research capabilities

Use the live catalog to see built-in tools, installed research program tools,
plugin tools, evidence types, and your active sandbox skills. Tool definitions
include their input schema and supported job types. A declared image still
needs to be available on the worker.

```sh
kdbc research capabilities
kdbc research tools --source uarch_lab
kdbc research tool axis_check
kdbc research skill rorv_performance
```

Save a job request as `job.json`. For example, if `axis_check` appears in your
catalog, this queues an instruction-model validation job.

```json
{
  "name": "Check the RORV instruction model",
  "goal": "Write and validate an AXIS model for a zeroing 32-bit lane rotate-right. Record the model and the validation result.",
  "max_tool_calls": 12,
  "max_runtime_minutes": 10,
  "config": {"allowed_tools": ["axis_check"]}
}
```

```sh
kdbc research run --file job.json
kdbc research get "$JOB_ID"
kdbc research watch "$JOB_ID" --timeout 600
```

Use the returned `id` as `JOB_ID`. `run` defaults to the `research` job type
and accepts the API's job request fields. `watch` prints the job and exits
nonzero if it fails, is cancelled, or pauses. A paused job can be reviewed
or resumed in Agent Runs.

For a multi-job investigation, submit a campaign request with its name, goal,
and budget, then use the existing campaign and write-up commands.

```sh
printf '%s\n' '{"name":"SVE instruction search","goal":"Study per-lane rotate instructions","max_jobs":3}' | kdbc campaigns create --file -
kdbc campaigns get "$CAMPAIGN_ID"
```

Both create commands accept `--file -` for stdin and use the account token.

## Queue and track workflows

List saved workflows, then queue one by its ID. Supply `--inputs inputs.json`
when the workflow needs initial inputs. The file must contain a JSON object.
Use the returned `execution_id` to inspect or watch that run.

```sh
kdbc workflows list
kdbc workflows run "$WORKFLOW_ID" --inputs inputs.json
kdbc workflows get "$EXECUTION_ID"
kdbc workflows watch "$EXECUTION_ID" --timeout 600
```

The watch command prints status changes to stderr and the final execution as
JSON. Failed or cancelled executions also return a nonzero exit code. A watch
timeout leaves the execution running so you can resume watching it by ID.

## Write up a campaign

Use `campaigns list` or `campaigns get` to find a finished campaign. `write-up`
queues a Synthesis report with the campaign's contributing runs and open
questions. Use the `id` from its JSON response as `SYNTHESIS_ID`.

```sh
kdbc campaigns get "$CAMPAIGN_ID"
kdbc campaigns write-up "$CAMPAIGN_ID"
kdbc synthesis watch "$SYNTHESIS_ID" --timeout 600
kdbc synthesis get "$SYNTHESIS_ID" --markdown
kdbc notes save-synthesis "$SYNTHESIS_ID"
```

`synthesis get` returns the full job JSON by default. `synthesis watch` reports
progress on stderr and prints the final job JSON, with a nonzero exit for a
failed or cancelled job. The report and saved note include campaign and run
provenance. Pass `--title` to set a custom report or note title. To publish
the note through MCP, use its returned `id` with `mcp create --note`.

## Publish and verify an MCP profile

Find program and tool names with `kdbc mcp options`. If you have a Context
Pack, `notes save-context` accepts its retrieval trace ID and returns the saved
note with its citations. Use that note ID when creating a profile.

```sh
kdbc notes save-context "$TRACE_ID"
kdbc mcp options
kdbc mcp create --name "Cache research" --note "$NOTE_ID"
kdbc mcp list
```

The create response contains the profile ID and the one-time `api_key`.
Capture the response in a secure location. Set `KDBC_MCP_KEY` to that key to
test the client-facing profile. The account token is used for managing profiles.

```sh
kdbc mcp check
kdbc mcp read-note "$NOTE_ID" --markdown
```

Repeat `--note`, `--program`, `--tool`, or `--source` to select multiple
items. When selecting document tools, choose document sources with `--source`,
or use `--all-sources` to grant all-source access deliberately.

```sh
kdbc mcp create --name "Compiler library" --program "$PROGRAM_NAME" \
  --tool search --source "$SOURCE_ID"
```

### Reuse a profile definition

Put the selections in a JSON file. This also lets you publish custom prompts.
Replace the sample IDs with IDs from your deployment.

```json
{
  "name": "Compiler research",
  "tools": ["search"],
  "source_ids": ["6159cd56-4995-43b3-bbc9-fcfece28c29f"],
  "note_ids": ["5f89821a-4c01-4130-8267-c7d7a31c331e"],
  "prompts": [
    {
      "name": "benchmark_summary",
      "title": "Benchmark summary",
      "instructions": "Summarize the findings about {{topic}} and cite the sources.",
      "use_inputs": true
    }
  ]
}
```

```sh
kdbc mcp create --file profile.json --dry-run
kdbc mcp create --file profile.json
kdbc mcp inspect "$PROFILE_ID"
```

Use `--file -` to read from stdin. For document tools, use `source_ids` or
set `all_sources` to `true`. Preview prints the request locally. The server
checks the selected programs, sources, notes, and prompts when you create
the profile. Each create issues a new profile and key.

Commands return JSON by default. `auth login` returns the token as text,
`context --text` returns the Context Pack text, and `--markdown` returns
report or note Markdown. Errors go to stderr with a nonzero exit
status. The CLI does not store credentials on disk.
