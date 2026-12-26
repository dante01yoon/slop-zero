---
name: slop-zero
description: Write or rewrite English prose with minimal AI slop, fresh sentence structure, and low surface similarity. Use whenever the user asks to write natural/human-sounding English, remove AI slop, avoid AI detectors, lower wording similarity/overlap, or humanize an English draft ("슬롭 줄여서 영문 써줘", "AI 티 안 나게 영어 작성", "유사도 낮춰서 영어로 다시 써줘", "humanize / de-slop English"). Works directly in-context and optionally verifies scores via the slop-zero GCP Spot VM MCP tools.
---

# slop-zero — Low-Slop English Writing & Rewriting Skill

Produce grounded, natural English prose that avoids AI-generated cadence, cliché vocabulary, and high surface overlap with a source draft.

## When to Use

- Writing a new English blog post, README, essay, email, or social post that should sound genuinely human.
- Rewriting an AI draft or reference draft to remove AI slop, restructure sentences, and lower similarity/overlap.
- Checking an English draft for remaining slop with scores (`slop_heuristics`, `vanguard`) via the `slop-zero` MCP server.

---

## Core Workflow (Direct Writing & Rewriting)

### 1. Lock Protected Tokens First
Never alter fenced code blocks, inline code, URLs, numbers, citations, or user-specified `preserve_terms`.

### 2. Two-Stage Deconstruct → Rebuild (For Rewrites / Low Similarity)
Do **not** paraphrase sentence-by-sentence or swap synonyms — that leaves the AI sentence skeleton and high 3-gram overlap intact.
1. **Deconstruct**: Extract only the raw facts, numbers, and concrete examples into terse, neutral bullet points. Discard all transitions, framing clichés, and paragraph symmetry.
2. **Rebuild**: Write fresh English prose strictly from those bullets:
   - Reorder or merge ideas so the paragraph flow is genuinely different.
   - Break textbook `First, ... Second, ... Finally, ...` symmetry.
   - Lead each paragraph with a concrete claim or observation, not a throat-clearing opener.
   - Invert clause order and use plain, active verbs.

### 3. Eliminate AI Slop Lexicon & Patterns
Replace or drop these high-signal AI tells:

| Avoid (AI Slop) | Use Instead (Plain English) |
| :--- | :--- |
| `in today's fast-paced/digital/modern world` | Drop completely; start with the subject |
| `it's worth noting / important to note that` | Delete the hedge; state the fact directly |
| `plays a crucial/pivotal/vital role in` | `drives`, `shapes`, `matters most for` |
| `serves as a testament / beacon to` | `shows`, `proves`, `points to` |
| `navigating the complexities of` | `handling`, `dealing with`, `working through` |
| `unlock the full potential of` | `get more out of` or name the concrete result |
| `in conclusion / in summary / to sum up` | Drop; end with a grounded takeaway |
| `not only ... but also` | Split into two direct clauses or use `and` |
| `delve`, `tapestry`, `realm`, `landscape`, `multifaceted`, `seamless`, `meticulous`, `paramount`, `bolster`, `foster`, `leverage`, `holistic`, `ever-evolving`, `cutting-edge` | `look at / dig into`, `mix`, `area`, `market / field`, `layered`, `smooth / clean`, `careful`, `main`, `back up`, `build`, `use`, `full`, `shifting`, `new` |

### 4. Control Rhythm & Burstiness
- **Mix sentence lengths deliberately**: follow a 22–28 word analytical sentence with a crisp 4–9 word punchy one.
- **Cut em-dash (`—`) chains**: max 0–1 per ~250 words; use periods, commas, or parentheses instead.
- **Vary sentence openers**: avoid repeating the same starting word or participial phrase (`By leveraging...`, `With...`) across consecutive sentences.
- **Match the requested mode**:
  - `natural`: clear human editor, active voice, concrete verbs.
  - `academic`: measured, precise, citations intact, zero dramatic fluff.
  - `casual`: colleague-to-colleague, natural contractions (`don't`, `isn't`, `you're`), direct.
  - `concise`: strip every filler hedge and redundant clause.

### 5. Self-Check Before Replying
- Zero banned slop words/phrases remain.
- No symmetrical `First / Second / Finally` skeleton or generic wrap-up sentence.
- When rewriting a source draft, 3-gram wording overlap is low (`<= 15-20%`) while all facts and protected terms remain accurate.

---

## Optional: Quantitative Multi-Detector Verification (`slop-zero` MCP)

A score is an editing signal. It does not prove who wrote a text, so never present it as proof of authorship.

If the user asks for **exact scores (`%`)** or wants to run the remote GCP Spot GPU pipeline (`https://github.com/dante01yoon/slop-zero`), use the `slop-zero` MCP tools when configured:

1. `evaluate_ai_slop(text)` — checks `slop_heuristics` and `vanguard` (auto-wakes the Spot VM if stopped).
2. `suggest_deslop_edits(text)` — returns concrete low-slop word/phrase swaps and structural issues.
3. `humanize_text(text, mode="natural")` — rewrites with detector feedback and rejects versions that lose or invent claims. Read the result against the source. Forcing low overlap (`max_lexical_overlap`, `restructure=True`) costs facts, so use it only when the user asks for new wording.
4. `stop_worker()` — immediately stops the GCP Spot VM after batch work to keep GPU billing at `$0/hr` (otherwise auto-shuts down after 10 min idle).
