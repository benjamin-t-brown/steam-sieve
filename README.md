# SteamSieve

**SteamSieve** is a local machine-learning toolkit and SQLite database for estimating the genuine craft and effort put into Steam games—so you can separate sincere work from mass-produced, low-effort "slop" without equating effort to raw popularity.

Designed for Steam first, with a pluggable `sources/` layer so YouTube (or other platforms) can be added later.

## How It Works

1. **Ingest (`steamsieve ingest` / `steamsieve ingest-recent`)**: Pulls structured Steam store metadata, HTML-parsed AI disclosures & user tags, screenshot/capsule URLs, review forensics (playtime distributions, reviewer account depth, burstiness, free-key ratios), and optional trusted Steam Curator lists into a local SQLite database.
2. **Extract Features (`steamsieve extract`)**: Computes tabular/forensic features, publisher cadence & track-record metrics, and local text + image embeddings (`all-MiniLM-L6-v2` + `clip-ViT-B-32`, with a fast CPU fallback) to measure:
   - **Capsule-to-screenshot visual consistency** (catches slick AI cover art hiding mismatched asset-flip screenshots)
   - **Intra-game screenshot diversity** (varied levels/UI vs. 6 angles of the same asset pack)
   - **Nearest-recent-neighbor similarity** (catches template flips & clone waves from other publishers)
3. **Label (`steamsieve label-ui`)**: Launches a fast local web UI for **side-by-side pairwise comparisons** (*"Which game shows more genuine craft/effort?"*) plus optional anchor tags (`high_effort` / `slop`). Converts pairwise votes into smooth continuous 0–100 scores via a Bradley-Terry model.
4. **Train & Score (`steamsieve train` / `steamsieve score`)**: Trains a **LightGBM** model (plus a cold-start variant for brand-new games with zero reviews) with **SHAP explanations**, producing an effort score (0–100), confidence rating, and plain-English reasons for every prediction.

## Quickstart

```powershell
cd C:\progs\steam-sieve
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
# Optional: install neural text + CLIP image embeddings
pip install -e ".[embeddings]"

# 1. Initialize database
steamsieve init

# 2. Import curated seed anchors (high, medium, low, and slop tiers)
steamsieve import-seeds seeds/v4_seeds.csv

# 3. Fetch a balanced sample (newest releases + popular/established games)
steamsieve ingest-recent --count 100 --include-established 40

# 4. (Optional) Import a trusted Steam Curator's recommendations
steamsieve ingest-curator 4771848 --name "Example Curator" --weight 1.0

# 5. Extract embeddings & forensic features (incremental by default; pass --force to recompute)
steamsieve extract

# 6. Open the local pairwise labeling UI (http://127.0.0.1:8765)
steamsieve label-ui

# 7. Evaluate publisher-grouped CV, train the model, and score all games in the DB
steamsieve evaluate
steamsieve train
steamsieve score

# 8. Inspect top/bottom scored games or a specific appid
steamsieve inspect --sort lowest --limit 20
steamsieve inspect --appid 620
```
