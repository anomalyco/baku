//! Independent wire examples. Do not derive expected requests from the adapter.
//! Sources (2026-12; see docs/cloud-farm-research.md for units and limitations):
//! * https://docs.runpod.io/api-reference-v2/pods/create-a-pod.md
//! * https://docs.runpod.io/api-reference-v2/pods/list-pods.md
//! * https://docs.runpod.io/api-reference-v2/catalog/get-a-gpu-type.md
//! * https://api.shadeform.ai/v1/openapi.json
//! * https://huggingface.co/.well-known/openapi.json and /api/jobs/hardware
//! * src/cloud/providers/custom.json describes a trusted lease gateway. It is
//!   **not** the native machines API at https://api.voyager.so/v1/openapi.json.
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

pub const IMAGE: &str = "example.org/team/worker@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const GPU: &str = "NVIDIA GeForce RTX 5090";
// 60 minutes plus the two-minute vendor stop allowance, at the preset's
// $2.50/hour ceiling, rounded up once per machine to the next micro-dollar.
const BUDGET: u64 = 2_583_334;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Api {
    Runpod,
    Shadeform,
    Huggingface,
    Custom,
}

pub enum Operation {
    Quote,
    Create { tag: String, token: String },
    List(Option<String>),
    Status(String),
    Delete(String),
}

fn valid_tag(tag: &str) -> bool {
    let hex = |s: &str, n| s.len() == n && s.bytes().all(|c| matches!(c,b'0'..=b'9'|b'a'..=b'f'));
    tag.strip_prefix("ba-")
        .and_then(|s| s.split_once('-'))
        .is_some_and(|(a, b)| hex(a, 12) && hex(b, 16))
}

impl Api {
    pub const ALL: [Self; 4] = [
        Self::Runpod,
        Self::Shadeform,
        Self::Huggingface,
        Self::Custom,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Runpod => "runpod",
            Self::Shadeform => "shadeform",
            Self::Huggingface => "huggingface",
            Self::Custom => "custom",
        }
    }

    pub fn preset(self) -> &'static str {
        match self {
            Self::Runpod => "rtx5090",
            Self::Shadeform | Self::Huggingface => "l40s",
            Self::Custom => "render",
        }
    }

    pub fn id(self, n: usize) -> String {
        match self {
            Self::Runpod => format!("mockpod{n:07}"),
            Self::Shadeform => format!("00000000-0000-4000-8000-{n:012}"),
            Self::Huggingface => format!("{n:024x}"),
            Self::Custom => format!("lease-{n}"),
        }
    }

    pub fn operation(self, method: &str, path: &str, body: Option<Value>) -> Result<Operation> {
        let (quote, create, list, prefix, info, delete, verb) = match self {
            Self::Runpod => (
                "/v2/catalog/gpus/NVIDIA%20GeForce%20RTX%205090",
                "/v2/pods",
                "/v2/pods",
                "/v2/pods/",
                "",
                "",
                "DELETE",
            ),
            Self::Shadeform => (
                "/v1/instances/types?cloud=massedcompute&region=desmoines-usa-1&shade_instance_type=L40S&num_gpus=1&shade_cloud=true",
                "/v1/instances/create",
                "/v1/instances?limit=100",
                "/v1/instances/",
                "/info",
                "/delete",
                "POST",
            ),
            Self::Huggingface => (
                "/api/jobs/hardware",
                "/api/jobs/isolated",
                "/api/jobs/isolated?label=baku%3D",
                "/api/jobs/isolated/",
                "",
                "/cancel",
                "POST",
            ),
            Self::Custom => (
                "/v1/rates/render",
                "/v1/leases",
                "/v1/leases",
                "/v1/leases/",
                "",
                "",
                "DELETE",
            ),
        };
        if method == "POST" && path == create {
            return self.create(body.context("missing create body")?);
        }
        ensure!(body.is_none(), "only create has a request body");
        if method == "GET" && path == quote {
            return Ok(Operation::Quote);
        }
        if method == "GET"
            && self == Self::Huggingface
            && let Some(tag) = path.strip_prefix(list)
        {
            ensure!(valid_tag(tag), "bad label filter");
            return Ok(Operation::List(Some(tag.into())));
        }
        if method == "GET" && path == list && self != Self::Huggingface {
            return Ok(Operation::List(None));
        }
        let rest = path.strip_prefix(prefix).context("bad request route")?;
        if method == "GET"
            && let Some(id) = rest.strip_suffix(info)
        {
            return Ok(Operation::Status(id.into()));
        }
        if method == verb
            && let Some(id) = rest.strip_suffix(delete)
        {
            return Ok(Operation::Delete(id.into()));
        }
        bail!("bad resource route or verb")
    }

    fn create(self, body: Value) -> Result<Operation> {
        let (name, private) = match self {
            Self::Runpod => ("/name", "/env/BAKU_JOIN_TOKEN"),
            Self::Shadeform => (
                "/name",
                "/launch_configuration/docker_configuration/envs/0/value",
            ),
            Self::Huggingface => ("/labels/baku", "/secrets/BAKU_JOIN_TOKEN"),
            Self::Custom => ("/tag", "/secrets/BAKU_JOIN_TOKEN"),
        };
        let tag = body
            .pointer(name)
            .and_then(Value::as_str)
            .context("missing tag")?;
        let token = body
            .pointer(private)
            .and_then(Value::as_str)
            .context("missing private env")?;
        ensure!(
            valid_tag(tag) && token.starts_with("bkt1_") && token.len() <= 8192,
            "invalid tag or bootstrap"
        );
        // Bounded drift between the durable reservation and receipt on loopback.
        let end = OffsetDateTime::now_utc().unix_timestamp() + 3600;
        let valid = end - 30..=end;
        let timestamp = |value: &Value| -> Result<String> {
            let stamp = value.as_str().context("expected RFC3339 expiry")?;
            ensure!(
                valid.clone().any(|s| OffsetDateTime::from_unix_timestamp(s)
                    .ok()
                    .and_then(|t| t.format(&Rfc3339).ok())
                    .as_deref()
                    == Some(stamp)),
                "wrong absolute lease expiry"
            );
            Ok(stamp.into())
        };
        let expected = match self {
            Self::Runpod => json!({
                "name":tag, "image":IMAGE, "env":{"BAKU_JOIN_TOKEN":token},
                "gpu":{"id":GPU,"count":1}, "cloud":"SECURE","disk":50,
                "stopAt":timestamp(&body["stopAt"])?,"ports":[],
                "restarts":{"policy":"NEVER","terminateOnExit":true}
            }),
            Self::Shadeform => json!({
                "name":tag,"cloud":"massedcompute","region":"desmoines-usa-1","shade_instance_type":"L40S",
                "shade_cloud":true,"rental_type":"on_demand",
                "auto_delete":{"date_threshold":timestamp(&body["auto_delete"]["date_threshold"])?,
                    "spend_threshold":"2.583334"},
                "launch_configuration":{"type":"docker","docker_configuration":{
                    "image":IMAGE,"shared_memory_in_gb":8,
                    "envs":[{"name":"BAKU_JOIN_TOKEN","value":token}]
                }}
            }),
            Self::Huggingface => {
                let runtime = body["timeoutSeconds"]
                    .as_u64()
                    .context("missing attempt timeout")?;
                ensure!(
                    (3450..=3480).contains(&runtime),
                    "job scheduling + runtime outside hard lease"
                );
                json!({"dockerImage":IMAGE,"flavor":"l40sx1","secrets":{"BAKU_JOIN_TOKEN":token},
                    "labels":{"baku":tag},"attempts":1,"timeoutSeconds":runtime,"schedulingTimeoutSeconds":120})
            }
            Self::Custom => {
                let expiry = body["expires_at"]
                    .as_i64()
                    .context("missing lease expiry")?;
                ensure!(valid.contains(&expiry), "wrong gateway lease expiry");
                json!({"tag":tag,"sku":"render","disk_gb":80,"image":IMAGE,"secrets":{"BAKU_JOIN_TOKEN":token},
                   "budget_micro_usd":BUDGET,"expires_at":expiry})
            }
        };
        // Whole-body equality also rules out extra ports, retries, mounts,
        // command arguments or a second copy of the ticket in a public field.
        ensure!(
            body == expected,
            "create payload does not match provider contract"
        );
        Ok(Operation::Create {
            tag: tag.into(),
            token: token.into(),
        })
    }

    pub fn quote(self) -> Value {
        match self {
            Self::Runpod => json!({"id":GPU,"memory":32,"secure":true,"price":{"secure":0.89}}),
            Self::Shadeform => json!({"instance_types":[{
                "cloud":"massedcompute","shade_instance_type":"L40S","num_gpus":1,
                "configuration":{"vram_per_gpu_in_gb":48},"deployment_type":"vm","hourly_price":135,
                "availability":[{"region":"desmoines-usa-1","rental_type":"on_demand","available":true}]
            }]}),
            Self::Huggingface => {
                json!([{"name":"l40sx1","accelerator":{"quantity":"1","type":"gpu","vram":"48 GB"},
                "unitLabel":"minute","unitCostMicroUSD":30000}])
            }
            Self::Custom => json!({"sku":"render","vram_gb":96,"hourly_micro_usd":1550000}),
        }
    }

    pub fn list(self, rows: Vec<Value>) -> Value {
        match self {
            Self::Runpod => {
                json!({"pods":rows,"pagination":{"hasNextPage":false,"nextCursor":null}})
            }
            Self::Shadeform => json!({"instances":rows,"total":rows.len()}),
            Self::Huggingface | Self::Custom => Value::Array(rows),
        }
    }

    pub fn created(self, id: &str, tag: &str) -> Value {
        if self == Self::Shadeform {
            json!({"id":id,"status":"creating"})
        } else {
            self.row(id, tag)
        }
    }

    pub fn row(self, id: &str, tag: &str) -> Value {
        match self {
            Self::Runpod => json!({"id":id,"name":tag,"gpu":{"id":GPU,"count":1},"cloud":"SECURE",
                "cost":0.89,"status":"RUNNING"}),
            Self::Shadeform => json!({"id":id,"name":tag,"status":"active","shade_cloud":true}),
            Self::Huggingface => json!({"id":id,"labels":{"baku":tag},"flavor":"l40sx1",
                "owner":{"name":"isolated"},"status":{"stage":"RUNNING"}}),
            Self::Custom => json!({"id":id,"tag":tag,"sku":"render","status":"active"}),
        }
    }
}
