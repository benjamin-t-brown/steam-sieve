---
name: steamsieve-blind-review
description: >-
  Run an independent, strictly blind AI earnestness review of Steam games in SteamSieve
  using a browser (Playwright MCP or built-in browser tools) to inspect the /blind UI,
  live Steam store pages, YouTube gameplay, and Google search results. Use this skill
  when the user asks an AI agent to blindly review, audit, or label SteamSieve games
  for Human-vs-AI bias comparison.
---

# SteamSieve Blind AI Review

Perform an independent, **strictly blind** earnestness review of Steam games so your verdicts can be compared against human labels in SteamSieve's **Human vs. AI** audit view.

## 1. Strict Blindness Rules (Mandatory)

To keep the bias audit scientifically valid, you **MUST NOT** inspect any human labels or model scores before or during your review:

- **DO NOT** query or read `data/steamsieve.db` (`earnestness_labels`, `anchor_labels`, `predictions`).
- **DO NOT** read `seeds/*.csv` or any exported human label files.
- **DO NOT** open `/`, `/api/next-item`, `/api/games`, or `/api/review-diff`.
- **ONLY** use `/blind`, `/api/blind/next-item`, `/api/ai-label` (or `steamsieve ai-label`), and external public sources (Steam store, YouTube, Google, SteamDB).

## 2. Earnestness Rubric (Sieve, Not a Quality Ranker)

Judge **earnestness / legitimacy as a real game**, NOT budget, AAA polish, or personal genre taste — **while holding a real bar against shovelware, copycat waves, hollow prototypes, and unrefined AI slop**:

- **`earnest`**: A real, sincere attempt to build and sell a distinctive game for value — regardless of budget, team size, simplicity, weirdness, or rough edges. Oddball, lo-fi, ASCII, minimalist puzzle, or rough sincere indies with **genuine personal vision or bespoke mechanics** (e.g. *Marrow*, *TowerClimb*, *Hexcells*, *Vampire Survivors*, *Papers, Please*) are **`earnest`**.
- **`borderline`**: Genuinely murky gray-zone cases — rushed commercial/licensed tie-ins, ultra-thin novelty toys, or ambiguous AI-assisted / derivative projects where sincere craft vs. quick cash-in is hard to call.
- **`reject`**: Asset flips / unmodified templates, shovelware cash grabs, AI-generated clones, raw/unrefined AI-overuse listings, low-effort trend-chasing knockoffs, hollow concept prototypes with no real game underneath, joke/meme/test entries, and viral idle-drop / achievement-farm widgets.

### Calibration Rules (Avoid Over-Leniency)

Do **not** "rubric-lawyer" a defense for every game that shows non-zero effort:

1. **Don't trust store bullet lists at face value.** Claims like *"80 jobs!"*, *"9,440 items!"*, *"20+ minigames!"*, or *"14 languages!"* are often inflated or auto-translated. Judge what the actual screenshots, trailer, and reviews show.
2. **A polite AI disclosure does not automatically make a game `earnest`.** If core visual assets, capsule art, or copy feel raw, uncurated, and overwhelmingly AI-generated (`unrefined_ai_overuse`) or clone a hit with AI art (`ai_clone`), label **`reject`** (or **`borderline`** only if AI use is clearly minor/contained).
3. **Call out trend-chasing copycat waves.** Generic knockoffs riding a viral format (e.g. *Supermarket Sim* / *TCG Card Shop* / *"sort N thousand items"* / *Cookie Clicker* / *Granny* / *Lethal Company* clones) without distinctive craft belong in **`reject`** (`low_effort_derivation`), even if the dev added extra maps, achievements, or a demo.
4. **Watch for hollow concept shells.** Games with a cool premise or directed AI art but almost no real gameplay loop underneath belong in **`reject`** or **`borderline`** (`thin_prototype`).
5. **Base-rate sanity check.** On unfiltered recent Steam releases, a substantial share (~30–50%) are legitimately `reject` or `borderline`. If you find yourself labeling >85% of recent releases `earnest`, recalibrate — you are being too lenient.

### Multi-Select Reason Tags (for `reject`, or optionally `borderline`)

You may attach **zero, one, or multiple** tags from this exact vocabulary:

| Tag | Meaning |
|---|---|
| `asset_flip` | Unmodified or barely reskinned Unity/Unreal/template/stolen-source flip |
| `idle_farm` | Viral drop clicker, desktop idle widget, or achievement-farm listing |
| `other` | Any other reject/borderline reason (always explain in the rationale/notes) |
| `cash_grab` | Shovelware factory, absurd price/discount scheme, or blatant cynically rushed cash-in |
| `ai_clone` | AI-generated clone/copycat of an existing game |
| `unrefined_ai_overuse` | Raw, uncurated, wall-to-wall AI-generated assets/copy with little human polish or craft |
| `low_effort_derivation` | Shallow copycat / trend-chasing knockoff adding minimal original craft |
| `thin_prototype` | Has a premise or direction (often AI-assisted) but almost no actual game loop or content underneath |
| `joke_or_test` | Meme/gag/test listing not intended as a real playable game |

*(Leave reasons empty when labeling `earnest`.)*

## 3. Pre-Flight Setup

1. Confirm the local SteamSieve UI is reachable at `http://127.0.0.1:8765/blind`.
   - If unreachable, ask the user to start it (`steamsieve label-ui`), or start it only if the user explicitly asks.
2. Determine session parameters (ask if unclear, or use defaults):
   - **Batch size**: default `15` games (or whatever count the user requested).
   - **Scope**: `unlabeled` (parallel blind review before human triage), `human_labeled` (audit overlap on already-labeled games), or `all`.
   - **Reviewer ID**: a short slug identifying your harness + mode, e.g. `claude-browser`, `gemini-browser`, `codex-browser`, `opencode-browser`.
   - **Model**: your exact human-readable model name (e.g. `Claude Opus 4.6`, `Gemini 4 Neon`, `GPT-5`).
   - **Reasoning Effort**: your current effort level (`low`, `medium`, `high`, or `max`).

## 4. Per-Game Verification Workflow (Browser)

Open:
```text
http://127.0.0.1:8765/blind?reviewer=<reviewer>&model=<url_encoded_model>&effort=<effort>&scope=<scope>
```

For each game in the batch:

1. **Read the blind card** on `/blind`: title, dev/publisher, price, release date, short description, tags, AI disclosure box, screenshots, and review forensics (review count, positive %, median playtime, free/key %, slop-keyword %).
2. **Verify externally in the browser**:
   - Open the **Steam Page** link: inspect real screenshots, trailer thumbnails, full description, developer's other games, and recent user reviews (especially negative reviews calling out asset flips, stolen code, AI slop, or broken templates).
   - Open **YouTube Gameplay** and/or **Google** (and **SteamDB** if helpful) whenever a game is unfamiliar, newly released with few reviews, or murky — check whether real gameplay exists, whether it matches a known template/clone, or whether it's an earnest niche indie.
   - **Anti-bot / CAPTCHA rule**: If Google, SteamDB, or another site presents a CAPTCHA or anti-bot gate, do **not** attempt to solve or bypass it — close that tab and rely on the Steam page, YouTube, and other accessible evidence (note any missing check in your rationale).
   - **Age gates on Steam**: Standard Steam mature-content birth-date prompts are normal UI, not CAPTCHAs; if a page is otherwise gated/unavailable, note it and use available evidence.
3. **Record your independent judgment** on `/blind`:
   - Toggle all applicable reason pills (if `reject` or `borderline`).
   - Set **Confidence** (`0.0` to `1.0`, e.g. `0.90` for clear cases, `0.55–0.70` for murky cases).
   - Write a **concise 1–2 sentence Rationale** citing concrete evidence you observed (e.g., *"Custom hand-drawn sprites and active dev patch notes on Steam + real YouTube gameplay loop; clearly earnest solo indie."* or *"Identical UI to Unity template flip, AI-disclosed portraits, and multiple negative reviews calling out stolen assets."*).
   - Click **Submit: Earnest**, **Submit: Borderline**, or **Submit: Reject** (the page automatically loads the next game in the queue).

### Fallback (If Running Without Browser Tools)

If the current harness does not have Playwright MCP or browser tools enabled:
- Fetch the next blind item from `GET http://127.0.0.1:8765/api/blind/next-item?reviewer=<reviewer>&scope=<scope>`.
- Verify using web search + inspecting cached screenshots in `data/media/<appid>/` (if multimodal) + live Steam store page fetch.
- Submit via `POST http://127.0.0.1:8765/api/ai-label` with JSON `{item_id, label, reject_reasons, reviewer, model_name, reasoning_effort, confidence, rationale}` (or CLI `steamsieve ai-label <appid> <label> --reviewer ... --model ... --effort ... --confidence ... --rationale ...`).

## 5. Wrap-Up

After finishing the requested batch (or exhausting the queue):

1. Stop — do **not** open `/api/review-diff` or read human labels unless the user explicitly asks you to review the diff afterwards.
2. Give the user a compact summary table of the batch (`AppID`, `Title`, `Label`, `Reasons`, `Confidence`, `Rationale`) plus total counts (`earnest` / `borderline` / `reject`).
3. Remind the user they can inspect the side-by-side comparison at `http://127.0.0.1:8765` → **Human vs. AI** tab or via `steamsieve review-diff --reviewer <reviewer>`.
