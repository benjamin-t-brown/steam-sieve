# SteamSieve — Agent Handoff Prompt

We are resuming work on SteamSieve (currently at commit `ef85878` on `main`).

## What's Already Built
- End-to-end local Steam ingestion (`steamsieve ingest`, `ingest-recent`, `ingest-curator`, `import-seeds`), SQLite DB (`src/steamsieve/db.py`), incremental feature & embedding extraction (`src/steamsieve/features/extractor.py`, `--force` to recompute), zero-leakage nested OOF embedding probes (`src/steamsieve/model/probes.py`), publisher-grouped 5-fold CV (`GroupKFold`), `steamsieve evaluate` CLI, FastAPI labeling UI (`src/steamsieve/labeling/web.py`), LightGBM + SHAP scoring (`src/steamsieve/model/train.py`, `score.py`), and 7 passing pytest tests.
- `.venv/` and `data/` (SQLite DB, cached thumbnails, trained models) are intentionally gitignored—bootstrap the venv first (`pip install -e ".[dev]"` and optionally `pip install -e ".[embeddings]"` for MiniLM + CLIP). Keep `steamsieve.db` out of git; version human labels as plain-text CSV/JSONL instead.
- Previous baseline on `seeds/v4_seeds.csv` (148 verified games across 113 publisher groups, fast CPU embeddings, 0–100 effort regression):
  - Full CV MAE `12.05` / Spearman `0.837`
  - Cold-start CV MAE `17.88` / Spearman `0.673`
  - `emb_text_effort_probe` (#7 importance, standalone Spearman `0.509`) and `emb_screenshot_effort_probe` (#10, `0.280`) both landed in LightGBM's top 10 features even without neural embeddings.

## Core Design Pivot (Next Priority)
Stop treating the target as a 0–100 "effort / scope / quality" regression leaderboard (which forced LightGBM to separate e.g. *Factorio* = 95 vs. *Hexcells* = 62 vs. *BIOMUTANT* = 58). Instead, reframe SteamSieve around what we actually want to measure: **Earnestness / Legitimacy as a real game (a sieve, not a quality ranker)**:

- **PASS (`earnest`)**: Any real, earnest attempt to build and sell a game for value — regardless of whether it's AAA or solo-dev, simple or complex, polished or a bit rough (e.g., *Factorio*, *Vampire Survivors*, *Hexcells*, *Gas Station Simulator*, *Forsaken Realms*, *BIOMUTANT*, *Mouthwashing* are all `earnest`).
- **FILTER (`reject`)**: Asset flips / unmodified templates, cash grabs, AI-generated clones or zero-care AI listings, joke/meme/test entries, and viral idle-drop / achievement-farm widgets (e.g., *Banana*, *Egg Squeeze*, *Bongo Cat*, *Zup! S*, *Rock Simulator*, HEDE shovelware).
- **REVIEW (`borderline`, optional middle bucket)**: Murky gray-zone cases (rushed licensed cash-ins like *Skull Island: Rise of Kong* / *Gollum*, ultra-thin novelty sims, ambiguous AI-heavy projects).

## Immediate Docket
1. **Refactor target & modeling to Earnestness classification**:
   - Create `seeds/v5_seeds.csv` (derived from `seeds/v4_seeds.csv`) using `earnest` / `borderline` / `reject` labels plus an optional `reject_reason` tag (`asset_flip`, `cash_grab`, `ai_clone`, `joke_or_test`, `idle_farm`).
   - Switch LightGBM + embedding probes (`src/steamsieve/model/train.py`, `probes.py`, `score.py`) to output a calibrated `P(earnest)` probability (0–100%) and sieve verdict (`PASS` / `REVIEW` / `FILTER`) with SHAP explanations.
   - Update `steamsieve evaluate` to report publisher-grouped ROC-AUC, PR-AUC, per-reason recall (how well we catch idle/clicker slop vs. asset flips vs. jokes), and threshold tradeoffs (*"at threshold T: % of junk caught vs. % of earnest games falsely hidden"*).
2. **Update the labeling UI (`src/steamsieve/labeling/web.py`) & label portability**:
   - Make single-game 3-button triage (`Earnest` / `Borderline` / `Reject` + optional reason tag) fast with hotkeys, plus undo last label, active-learning queue (prioritizing uncertain / `|full - cold|` disagreement games), and an in-UI retrain/rescore button.
   - Add `steamsieve export-labels` / `import-labels` (plain-text CSV/JSONL) so human labels sync cleanly via git across machines without checking in `steamsieve.db`.
3. **Bootstrap DB & benchmark neural embeddings**:
   - Install `.[embeddings]` (`all-MiniLM-L6-v2` + `clip-ViT-B-32`), ingest the seed set + a batch of recent Steam releases (`steamsieve ingest-recent --count 100 --include-established 40`), run `extract` → `evaluate` → `train` → `score`, and compare `fast` vs. `neural` embeddings (especially on cold-start games and high-positive-review clicker/achievement false positives).

Please inspect the current repo state first, confirm the plan with me, and start with step 1.
