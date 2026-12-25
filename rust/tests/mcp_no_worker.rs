use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn worker_tools_fail_at_once_when_no_worker_is_configured() {
    let mut server = Command::new(env!("CARGO_BIN_EXE_slop-zero"))
        .arg("mcp")
        .env_remove("COMPUTE_PROVIDER")
        .env_remove("GCP_PROJECT_ID")
        .env_remove("AWS_INSTANCE_ID")
        .env_remove("WORKER_BASE_URL")
        // A server that waits for a worker would answer "Timed out" after this long
        .env("WAKE_TIMEOUT_SECONDS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = server.stdin.take().unwrap();
    for (id, tool) in ["humanize_text", "wake_worker"].iter().enumerate() {
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":"{tool}","arguments":{{"text":"Hi"}}}}}}"#
        )
        .unwrap();
    }
    drop(stdin);

    let output = server.wait_with_output().unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let replies: Vec<&str> = stdout.lines().collect();
    assert_eq!(replies.len(), 2, "{stdout}");
    for reply in replies {
        assert!(reply.contains("No worker is configured. Set WORKER_BASE_URL"), "{reply}");
    }
}
