use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::env;
use std::time::{Duration, Instant};
use tokio::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerInfo {
    pub provider: String,
    pub name: String,
    pub status: String,
    pub endpoint_url: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CloudConfig {
    pub provider: String,
    pub api_key: String,
    pub worker_base_url: String,
    pub worker_port: u16,
    pub gcp_project_id: String,
    pub gcp_zone: String,
    pub gcp_vm_name: String,
    pub gcp_gcloud_config: String,
    pub aws_instance_id: String,
    pub aws_region: String,
    pub aws_profile: String,
    pub wake_timeout_secs: u64,
}

impl CloudConfig {
    pub fn from_env() -> Self {
        let gcp_project_id = env::var("GCP_PROJECT_ID").unwrap_or_default();
        let aws_instance_id = env::var("AWS_INSTANCE_ID").unwrap_or_default();
        let worker_base_url = env::var("WORKER_BASE_URL").unwrap_or_default();
        let mut provider = env::var("COMPUTE_PROVIDER").unwrap_or_else(|_| "auto".to_string());
        if provider == "auto" {
            provider = if !gcp_project_id.is_empty() {
                "gcp".to_string()
            } else if !aws_instance_id.is_empty() {
                "aws".to_string()
            } else if !worker_base_url.is_empty() {
                "http".to_string()
            } else {
                "local".to_string()
            };
        }
        Self {
            provider,
            api_key: env::var("SLOP_ZERO_API_KEY").unwrap_or_default(),
            worker_base_url: worker_base_url.trim_end_matches('/').to_string(),
            worker_port: env::var("WORKER_PORT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8765),
            gcp_project_id,
            gcp_zone: env::var("GCP_ZONE").unwrap_or_else(|_| "us-central1-a".to_string()),
            gcp_vm_name: env::var("GCP_VM_NAME").unwrap_or_else(|_| "slop-zero-spot-l4".to_string()),
            gcp_gcloud_config: env::var("GCP_GCLOUD_CONFIG").unwrap_or_default(),
            aws_instance_id,
            aws_region: env::var("AWS_REGION").unwrap_or_else(|_| "us-east-1".to_string()),
            aws_profile: env::var("AWS_PROFILE").unwrap_or_default(),
            wake_timeout_secs: env::var("WAKE_TIMEOUT_SECONDS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(180),
        }
    }

    pub async fn describe(&self) -> Result<WorkerInfo, String> {
        match self.provider.as_str() {
            "gcp" => self.gcp_describe().await,
            "aws" => self.aws_describe().await,
            "http" => {
                let ok = self.is_healthy(&self.worker_base_url).await;
                Ok(WorkerInfo {
                    provider: "http".to_string(),
                    name: self.worker_base_url.clone(),
                    status: if ok { "RUNNING" } else { "STOPPED" }.to_string(),
                    endpoint_url: Some(self.worker_base_url.clone()),
                })
            }
            _ => Ok(WorkerInfo {
                provider: "local".to_string(),
                name: "local-rust-engine".to_string(),
                status: "RUNNING".to_string(),
                endpoint_url: None,
            }),
        }
    }

    pub async fn start(&self) -> Result<WorkerInfo, String> {
        match self.provider.as_str() {
            "gcp" => {
                self.run_gcloud(&["start"]).await?;
                self.gcp_describe().await
            }
            "aws" => {
                self.run_aws(&["start-instances", "--instance-ids", &self.aws_instance_id])
                    .await?;
                self.aws_describe().await
            }
            _ => self.describe().await,
        }
    }

    pub async fn stop(&self) -> Result<WorkerInfo, String> {
        match self.provider.as_str() {
            "gcp" => {
                self.run_gcloud(&["stop"]).await?;
                self.gcp_describe().await
            }
            "aws" => {
                self.run_aws(&["stop-instances", "--instance-ids", &self.aws_instance_id])
                    .await?;
                self.aws_describe().await
            }
            _ => self.describe().await,
        }
    }

    pub async fn wake_and_wait(&self) -> Result<WorkerInfo, String> {
        if self.provider == "local" {
            return Err("No worker is configured. Set WORKER_BASE_URL, GCP_PROJECT_ID, or AWS_INSTANCE_ID, or use the Python slop-zero-mcp server, which can rewrite through a local or hosted LLM.".to_string());
        }
        let mut info = self.describe().await?;
        if info.status != "RUNNING" && info.status != "STARTING" {
            info = self.start().await?;
        }
        let deadline = Instant::now() + Duration::from_secs(self.wake_timeout_secs);
        while Instant::now() < deadline {
            if let Some(url) = &info.endpoint_url {
                if self.is_healthy(url).await {
                    info.status = "RUNNING".to_string();
                    return Ok(info);
                }
            }
            tokio::time::sleep(Duration::from_secs(4)).await;
            info = self.describe().await?;
        }
        Err(format!("Timed out waiting for {} worker", self.provider))
    }

    pub async fn post_worker(&self, path: &str, body: Value) -> Result<Value, String> {
        let info = self.wake_and_wait().await?;
        let base = info
            .endpoint_url
            .ok_or_else(|| "No remote worker endpoint configured".to_string())?;
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(180))
            .build()
            .map_err(|e| e.to_string())?;
        let mut req = client.post(format!("{base}{path}")).json(&body);
        if !self.api_key.is_empty() {
            req = req.bearer_auth(&self.api_key);
        }
        let resp = req.send().await.map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("Worker returned {status}: {text}"));
        }
        resp.json::<Value>().await.map_err(|e| e.to_string())
    }

    async fn is_healthy(&self, base_url: &str) -> bool {
        let client = match reqwest::Client::builder().timeout(Duration::from_secs(4)).build() {
            Ok(c) => c,
            Err(_) => return false,
        };
        match client.get(format!("{base_url}/health")).send().await {
            Ok(r) => r.status().is_success(),
            Err(_) => false,
        }
    }

    async fn run_gcloud(&self, sub: &[&str]) -> Result<String, String> {
        let mut cmd = Command::new("gcloud");
        cmd.args(["compute", "instances"]).args(sub).args([
            &self.gcp_vm_name,
            &format!("--project={}", self.gcp_project_id),
            &format!("--zone={}", self.gcp_zone),
            "--quiet",
        ]);
        if !self.gcp_gcloud_config.is_empty() {
            cmd.arg(format!("--configuration={}", self.gcp_gcloud_config));
        }
        let out = cmd.output().await.map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        Ok(String::from_utf8_lossy(&out.stdout).to_string())
    }

    async fn gcp_describe(&self) -> Result<WorkerInfo, String> {
        let raw = self.run_gcloud(&["describe", "--format=json"]).await?;
        let v: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let status = match v["status"].as_str().unwrap_or("UNKNOWN") {
            "RUNNING" => "RUNNING",
            "STAGING" | "PROVISIONING" => "STARTING",
            "STOPPING" => "STOPPING",
            _ => "STOPPED",
        };
        let ip = v["networkInterfaces"][0]["accessConfigs"][0]["natIP"]
            .as_str()
            .map(ToString::to_string);
        let endpoint = if !self.worker_base_url.is_empty() {
            Some(self.worker_base_url.clone())
        } else {
            ip.map(|i| format!("http://{i}:{}", self.worker_port))
        };
        Ok(WorkerInfo {
            provider: "gcp".to_string(),
            name: self.gcp_vm_name.clone(),
            status: status.to_string(),
            endpoint_url: endpoint,
        })
    }

    async fn run_aws(&self, args: &[&str]) -> Result<String, String> {
        let mut cmd = Command::new("aws");
        cmd.arg("ec2")
            .args(args)
            .args(["--region", &self.aws_region, "--output", "json"]);
        if !self.aws_profile.is_empty() {
            cmd.args(["--profile", &self.aws_profile]);
        }
        let out = cmd.output().await.map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        Ok(String::from_utf8_lossy(&out.stdout).to_string())
    }

    async fn aws_describe(&self) -> Result<WorkerInfo, String> {
        let raw = self
            .run_aws(&["describe-instances", "--instance-ids", &self.aws_instance_id])
            .await?;
        let v: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let inst = &v["Reservations"][0]["Instances"][0];
        let status = match inst["State"]["Name"].as_str().unwrap_or("unknown") {
            "running" => "RUNNING",
            "pending" => "STARTING",
            "stopping" | "shutting-down" => "STOPPING",
            _ => "STOPPED",
        };
        let ip = inst["PublicIpAddress"].as_str().map(ToString::to_string);
        let endpoint = if !self.worker_base_url.is_empty() {
            Some(self.worker_base_url.clone())
        } else {
            ip.map(|i| format!("http://{i}:{}", self.worker_port))
        };
        Ok(WorkerInfo {
            provider: "aws".to_string(),
            name: self.aws_instance_id.clone(),
            status: status.to_string(),
            endpoint_url: endpoint,
        })
    }
}

pub fn mcp_tools_schema() -> Value {
    json!([
        {
            "name": "evaluate_ai_slop",
            "description": "Evaluate English, Korean, Chinese, or Spanish text for AI slop across the remote detector ensemble (or instant local Rust heuristics if no remote cloud is configured).",
            "inputSchema": {
                "type": "object",
                "properties": { "text": { "type": "string" } },
                "required": ["text"]
            }
        },
        {
            "name": "humanize_text",
            "description": "Rewrite English, Korean, Chinese, or Spanish text on your remote GCP/AWS/Railway worker with 2-stage restructuring, similarity controls, and As-Is/To-Be UI highlight metadata.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string" },
                    "lang": { "type": "string", "enum": ["auto", "en", "ko", "zh", "es"], "default": "auto" },
                    "mode": { "type": "string", "default": "natural" },
                    "intensity": { "type": "string", "default": "balanced" },
                    "restructure": { "type": "boolean", "default": false },
                    "max_similarity": { "type": "number", "default": 1.0 },
                    "max_lexical_overlap": { "type": "number", "default": 1.0 },
                    "target_detectors": {
                        "type": "array",
                        "items": { "type": "string", "enum": ["vanguard", "desklib_deberta", "roberta_detector"] },
                        "description": "English only. Extra detectors the rewrite tries to satisfy. Reported in `targets`; never changes `passed`"
                    }
                },
                "required": ["text"]
            }
        },
        {
            "name": "ui_highlights",
            "description": "Compute instant local Rust As-Is red slop spans and To-Be diff highlights between original and rewritten text.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "as_is": { "type": "string" },
                    "to_be": { "type": "string" }
                },
                "required": ["as_is", "to_be"]
            }
        },
        {
            "name": "worker_status",
            "description": "Check cloud worker status (GCP, AWS, Railway/HTTP, or local).",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "wake_worker",
            "description": "Wake the configured GCP or AWS Spot GPU worker.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "stop_worker",
            "description": "Stop the configured GCP or AWS Spot GPU worker immediately.",
            "inputSchema": { "type": "object", "properties": {} }
        }
    ])
}
