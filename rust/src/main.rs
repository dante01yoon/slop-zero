mod cloud;
mod slop;

use clap::{Parser, Subcommand};
use cloud::{mcp_tools_schema, CloudConfig};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};

#[derive(Parser)]
#[command(name = "slop-zero", version, about = "Zero-dependency Rust CLI & MCP proxy for slop-zero")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Analyze English, Korean, Chinese, or Spanish text locally in <1ms and print slop spans JSON
    Analyze { text: String },
    /// Compute As-Is red slop spans and To-Be replacement highlights JSON
    Highlights { as_is: String, to_be: String },
    /// Run native JSON-RPC 2.0 MCP server over stdio
    Mcp,
    /// Print configured cloud worker status
    Status,
    /// Wake configured cloud worker (GCP/AWS/HTTP)
    Wake,
    /// Stop configured cloud worker (GCP/AWS)
    Stop,
}

async fn run_mcp_stdio(cfg: CloudConfig) {
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let id = req.get("id").cloned();
        let method = req["method"].as_str().unwrap_or("");

        let result = match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "slop-zero-rust", "version": env!("CARGO_PKG_VERSION") }
            })),
            "notifications/initialized" => continue,
            "tools/list" => Ok(json!({ "tools": mcp_tools_schema() })),
            "tools/call" => {
                let name = req["params"]["name"].as_str().unwrap_or("");
                let args = &req["params"]["arguments"];
                handle_tool_call(&cfg, name, args).await.map(|payload| {
                    json!({
                        "content": [{ "type": "text", "text": serde_json::to_string_pretty(&payload).unwrap_or_default() }]
                    })
                })
            }
            _ => Err(format!("Unknown method: {method}")),
        };

        if let Some(id_val) = id {
            let resp = match result {
                Ok(res) => json!({ "jsonrpc": "2.0", "id": id_val, "result": res }),
                Err(msg) => json!({ "jsonrpc": "2.0", "id": id_val, "error": { "code": -32000, "message": msg } }),
            };
            let _ = writeln!(stdout, "{resp}");
            let _ = stdout.flush();
        }
    }
}

async fn handle_tool_call(cfg: &CloudConfig, name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "evaluate_ai_slop" => {
            let text = args["text"].as_str().unwrap_or("");
            if cfg.provider == "local" {
                Ok(serde_json::to_value(slop::analyze_local(text)).unwrap())
            } else {
                cfg.post_worker("/v1/evaluate", json!({ "text": text })).await
            }
        }
        "humanize_text" => cfg.post_worker("/v1/humanize", args.clone()).await,
        "ui_highlights" => {
            let a = args["as_is"].as_str().unwrap_or("");
            let b = args["to_be"].as_str().unwrap_or("");
            Ok(serde_json::to_value(slop::build_highlights(a, b)).unwrap())
        }
        "worker_status" => Ok(serde_json::to_value(cfg.describe().await?).unwrap()),
        "wake_worker" => Ok(serde_json::to_value(cfg.wake_and_wait().await?).unwrap()),
        "stop_worker" => Ok(serde_json::to_value(cfg.stop().await?).unwrap()),
        _ => Err(format!("Unknown tool: {name}")),
    }
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let cfg = CloudConfig::from_env();

    match cli.command {
        Commands::Analyze { text } => {
            println!("{}", serde_json::to_string_pretty(&slop::analyze_local(&text)).unwrap());
        }
        Commands::Highlights { as_is, to_be } => {
            println!(
                "{}",
                serde_json::to_string_pretty(&slop::build_highlights(&as_is, &to_be)).unwrap()
            );
        }
        Commands::Mcp => run_mcp_stdio(cfg).await,
        Commands::Status => match cfg.describe().await {
            Ok(info) => println!("{}", serde_json::to_string_pretty(&info).unwrap()),
            Err(e) => eprintln!("Error: {e}"),
        },
        Commands::Wake => match cfg.wake_and_wait().await {
            Ok(info) => println!("{}", serde_json::to_string_pretty(&info).unwrap()),
            Err(e) => eprintln!("Error: {e}"),
        },
        Commands::Stop => match cfg.stop().await {
            Ok(info) => println!("{}", serde_json::to_string_pretty(&info).unwrap()),
            Err(e) => eprintln!("Error: {e}"),
        },
    }
}
