use std::fs::File;
use std::io::{self, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Subcommand;
use serde_json::Value;
use uuid::Uuid;

use crate::client::Platform;
use crate::watch::{watch, WatchOptions, WatchTarget};

const VOCABULARY: &str = "agent-pipelines/vocabulary";

#[derive(Subcommand)]
pub enum Research {
    /// List the deployment's tools, evidence, job types, and your active sandbox skills.
    Capabilities,
    /// List tool definitions, optionally from one research program or plugin.
    Tools {
        /// Exact catalog source, such as uarch_lab or built-in.
        #[arg(long)]
        source: Option<String>,
    },
    /// Inspect a tool's input schema and the evidence it produces.
    Tool { name: String },
    /// Inspect an active sandbox skill by its slug.
    Skill { slug: String },
    /// Create an agent job from JSON and print its response.
    Run {
        /// Read a job request from this file, or stdin with `-`.
        #[arg(long, value_name = "FILE")]
        file: PathBuf,
    },
    /// Read an agent job by ID.
    Get { job_id: Uuid },
    /// Watch an agent job until it finishes or pauses.
    Watch {
        job_id: Uuid,
        #[command(flatten)]
        options: WatchOptions,
    },
}

impl Research {
    pub fn execute(self, platform: &Platform) -> Result<Value> {
        match self {
            Self::Capabilities => platform.get(VOCABULARY, &[]),
            Self::Tools { source } => {
                let mut catalog = platform.get(VOCABULARY, &[])?;
                let mut tools = catalog
                    .get_mut("tools")
                    .context("Catalog has no tool list")?
                    .take();
                let entries = tools.as_array_mut().context("Catalog has no tool list")?;
                if let Some(source) = source {
                    entries.retain(|tool| tool["source"].as_str() == Some(source.as_str()));
                }
                Ok(tools)
            }
            Self::Tool { name } => {
                let catalog = platform.get(VOCABULARY, &[])?;
                catalog["tools"]
                    .as_array()
                    .context("Catalog has no tool list")?
                    .iter()
                    .find(|tool| tool["name"].as_str() == Some(name.as_str()))
                    .cloned()
                    .with_context(|| format!("Tool {name:?} is not in this deployment's catalog"))
            }
            Self::Skill { slug } => {
                let catalog = platform.get(VOCABULARY, &[])?;
                catalog["evidence_types"]
                    .as_array()
                    .context("Catalog has no evidence list")?
                    .iter()
                    .filter_map(|entry| entry.get("sandbox_skill"))
                    .find(|skill| skill["skill"].as_str() == Some(slug.as_str()))
                    .cloned()
                    .with_context(|| format!("No active sandbox skill with slug {slug:?}"))
            }
            Self::Run { file } => {
                let mut request = read_request(&file)?;
                request.entry("job_type").or_insert(Value::from("research"));
                submit(platform, "agent-jobs", Value::Object(request))
            }
            Self::Get { job_id } => platform.get(&format!("agent-jobs/{job_id}"), &[]),
            Self::Watch { job_id, options } => {
                watch(platform, WatchTarget::Research, job_id, options)
            }
        }
    }
}

pub fn read_request(path: &Path) -> Result<serde_json::Map<String, Value>> {
    let value: Value = if path == Path::new("-") {
        serde_json::from_reader(io::stdin().lock()).context("Could not read JSON from stdin")?
    } else {
        let file =
            File::open(path).with_context(|| format!("Could not open {}", path.display()))?;
        serde_json::from_reader(BufReader::new(file))
            .with_context(|| format!("Could not read JSON from {}", path.display()))?
    };
    let Value::Object(request) = value else {
        bail!("The request must be a JSON object");
    };
    Ok(request)
}

pub fn submit(platform: &Platform, path: &str, request: Value) -> Result<Value> {
    let result = platform.post(path, Some(&request))?;
    result["id"]
        .as_str()
        .and_then(|id| Uuid::parse_str(id).ok())
        .context("Create response did not contain a valid ID")?;
    Ok(result)
}
