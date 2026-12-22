from proxy.mcp_server import mcp


async def test_mcp_server_exposes_documented_tools() -> None:
    assert {tool.name for tool in await mcp.list_tools()} == {
        "evaluate_ai_slop",
        "humanize_text",
        "suggest_deslop_edits",
        "rewrite_segment",
        "worker_status",
        "wake_worker",
        "stop_worker",
    }
