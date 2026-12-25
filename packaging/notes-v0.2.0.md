First tagged release. Prebuilt binaries mean you no longer need Rust or a GPU to try slop-zero.

## What works without a server

- `slop-zero analyze "text"` marks AI-sounding phrases and gives a reason and a suggested fix for each one.
- `slop-zero highlights "before" "after"` compares two drafts.
- `slop-zero mcp` serves the same checks to Claude Code, Cursor, and other MCP clients.
- English, Korean, Chinese, and Spanish are detected automatically.

## What needs your own worker

Rewriting and the model-based detectors run on the Python worker, which needs a GPU for the documented Docker and cloud setups.

The worker's detectors often fail text that a person wrote, especially with the default English set. A fail does not mean that AI wrote the text.

## Known issues

- Without a worker, `humanize_text` waits 180 seconds before it returns an error. Use `evaluate_ai_slop` instead, or set `WAKE_TIMEOUT_SECONDS`.
- The local score counts known phrases per word. A short text with one or two matches can score 100. Read the marked phrases, not only the number.
- In the last benchmark, none of the three AI-written English samples passed every detector after rewriting.
- The GCP and AWS GPU deployments have not been tested end to end.
- The binaries are not notarized by Apple or signed for Windows. The `.mcpb` bundle includes Linux x64 but not Linux arm64.
