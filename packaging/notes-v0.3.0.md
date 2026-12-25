You can now score and rewrite text on your own machine with no cloud account, and the default English detectors fail far fewer texts that people wrote.

## New

- **Local mode in the Python MCP server.** With nothing configured, it scores text at once. To rewrite, point it at Ollama or any OpenAI-compatible endpoint. With a hosted endpoint, the text you rewrite goes to that host.

  ```bash
  claude mcp add slop-zero -- uvx --from git+https://github.com/dante01yoon/slop-zero slop-zero-mcp
  ```

- **New default English detectors on a worker:** `slop_heuristics` and `vanguard`. They replace `desklib_deberta`, `roberta_detector`, and English `fast_detectgpt`.

  | Texts that fail | Before | Now |
  | :--- | :---: | :---: |
  | Human-written, 280 texts | 82.1% | 0.7% |
  | Human-written, second publisher, 644 texts | 64.6% | 0.5% |
  | AI-written, 280 texts | 98.2% | 90.7% |
  | AI-written, second publisher, 56 texts | 100% | 85.7% |

  Expect about 2% of human texts to fail in use. Human writing that AI polished is usually flagged. A result does not prove who wrote a text. See the [evaluation](https://github.com/dante01yoon/slop-zero/blob/main/docs/detector-evaluation.md).

- Rewrites that drop a number of two or more digits are rejected and retried.

## Fixed

- Without a worker, `humanize_text` and `wake_worker` in the Rust binary return an error at once. In v0.2.0 they waited 180 seconds.

## Upgrading a worker

- If your `.env` or Terraform state sets `ENABLED_DETECTORS`, it keeps the old list. Set it to `slop_heuristics,vanguard,aigc_detector_zh,fast_detectgpt`.
- `FAST_DETECTGPT_MODEL` is gone. `perplexity_gate` now reads `PERPLEXITY_MODEL`.
- The first start downloads about 1.6 GB for `vanguard`.

## Known limits

- The prebuilt binary checks text but does not rewrite it. For local rewriting, use the Python server above.
- The binary's score counts known phrases per word, so a short text with one match can score 100. Read the marked phrases, not only the number.
- How often rewrites pass the new detectors has not been measured.
- The GCP and AWS GPU deployments have not been tested end to end.
- The binaries are not notarized by Apple or signed for Windows. The `.mcpb` bundle includes Linux x64 but not Linux arm64.
