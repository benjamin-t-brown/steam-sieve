"""Steam storefront, HTML metadata, review forensics, and curator ingestor."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np
from bs4 import BeautifulSoup

from steamsieve.config import (
    HTTP_TIMEOUT_SEC,
    STEAM_REVIEW_DELAY_SEC,
    STEAM_STORE_DELAY_SEC,
    USER_AGENT,
)
from steamsieve.db import (
    normalize_publisher_key,
    upsert_curator,
    upsert_curator_recommendation,
    upsert_publisher_profile,
    upsert_review_summary,
    upsert_steam_game,
)
from steamsieve.sources.base import ContentSource

SLOP_REVIEW_PATTERNS = re.compile(
    r"\b(asset\s*flip|ai\s*slop|ai[-\s]?generated|shovelware|reskin|template\s*flip|"
    r"cash\s*grab|low\s*effort|stolen\s*assets|chatgpt|midjourney|unity\s*store\s*asset|"
    r"unreal\s*marketplace|slop)\b",
    re.IGNORECASE,
)

STEAM_DATE_FORMATS = (
    "%b %d, %Y",
    "%d %b, %Y",
    "%B %d, %Y",
    "%d %B, %Y",
    "%b %Y",
    "%B %Y",
    "%Y",
)


def parse_steam_release_ts(date_str: str | None) -> int | None:
    """Best-effort parser for Steam's locale-ish release date strings -> Unix timestamp."""
    if not date_str:
        return None
    cleaned = date_str.strip()
    if not cleaned or cleaned.lower() in {"coming soon", "to be announced", "tba"}:
        return None
    for fmt in STEAM_DATE_FORMATS:
        try:
            dt = datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        except ValueError:
            continue
    year_match = re.search(r"\b(19\d{2}|20\d{2})\b", cleaned)
    if year_match:
        dt = datetime(int(year_match.group(1)), 7, 1, tzinfo=timezone.utc)
        return int(dt.timestamp())
    return None


def strip_html(html_text: str | None) -> str:
    if not html_text:
        return ""
    soup = BeautifulSoup(html_text, "html.parser")
    text = soup.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def count_supported_languages(lang_html: str | None) -> int:
    if not lang_html:
        return 0
    # Steam separates languages with commas; remove footnotes like "<br><strong>*</strong>..."
    cleaned = lang_html.split("<br>")[0]
    plain = strip_html(cleaned)
    if not plain:
        return 0
    parts = [p.strip() for p in plain.split(",") if p.strip()]
    return len(parts)


def parse_store_html(html: str) -> dict[str, Any]:
    """Extract AI disclosure, community tags, and Early Access flag from a Steam store page."""
    soup = BeautifulSoup(html, "html.parser")

    # 1. User-defined community tags
    tags: list[str] = []
    for el in soup.select("a.app_tag"):
        txt = el.get_text(strip=True)
        if txt and txt != "+" and txt not in tags:
            tags.append(txt)

    # 2. Early Access detection
    early_access = bool(soup.select_one(".early_access_header"))

    # 3. AI-Generated Content Disclosure
    ai_disclosed = False
    ai_disclosure_text = ""

    ai_div = soup.find(id="ai_content_description")
    if ai_div is not None:
        ai_disclosed = True
        ai_disclosure_text = re.sub(r"\s+", " ", ai_div.get_text(" ", strip=True)).strip()
    else:
        for heading in soup.find_all(["h2", "h3"]):
            text = heading.get_text(" ", strip=True)
            if "ai generated content disclosure" in text.lower():
                ai_disclosed = True
                paragraphs: list[str] = []
                for sib in heading.find_next_siblings("p"):
                    p_txt = re.sub(r"\s+", " ", sib.get_text(" ", strip=True)).strip()
                    if p_txt and not p_txt.lower().startswith("the developers describe how"):
                        paragraphs.append(p_txt)
                ai_disclosure_text = " ".join(paragraphs).strip()
                break

    return {
        "tags": tags[:20],
        "early_access": early_access,
        "ai_disclosed": ai_disclosed,
        "ai_disclosure_text": ai_disclosure_text or None,
    }


def compute_review_forensics(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute forensic effort/integrity metrics from Steam's public user reviews JSON."""
    body = payload.get("response") if isinstance(payload.get("response"), dict) else payload
    qs = body.get("query_summary") or {}
    reviews = body.get("reviews") or []

    total_reviews = int(qs.get("total_reviews") or 0)
    total_positive = int(qs.get("total_positive") or 0)
    total_negative = int(qs.get("total_negative") or 0)
    positive_ratio = (total_positive / total_reviews) if total_reviews > 0 else None

    pos_playtimes: list[float] = []
    neg_playtimes: list[float] = []
    pos_low_games = 0
    pos_free_or_key = 0
    pos_count = 0
    neg_count = 0
    neg_slop_hits = 0
    timestamps: list[int] = []
    lengths: list[int] = []

    for r in reviews:
        author = r.get("author") or {}
        voted_up = bool(r.get("voted_up"))
        playtime_mins = author.get("playtime_forever")
        playtime_hrs = (float(playtime_mins) / 60.0) if playtime_mins is not None else None
        text = (r.get("review") or "").strip()
        lengths.append(len(text))

        ts = r.get("timestamp_created")
        if ts is not None:
            timestamps.append(int(ts))

        if voted_up:
            pos_count += 1
            if playtime_hrs is not None:
                pos_playtimes.append(playtime_hrs)
            games_owned = author.get("num_games_owned")
            num_reviews_authored = author.get("num_reviews")
            if games_owned is not None:
                if int(games_owned) <= 5:
                    pos_low_games += 1
            elif num_reviews_authored is not None and int(num_reviews_authored) <= 1:
                pos_low_games += 1
            if bool(r.get("received_for_free")) or (r.get("steam_purchase") is False):
                pos_free_or_key += 1
        else:
            neg_count += 1
            if playtime_hrs is not None:
                neg_playtimes.append(playtime_hrs)
            if SLOP_REVIEW_PATTERNS.search(text):
                neg_slop_hits += 1

    # Burstiness: max fraction of sampled reviews falling inside any 48-hour sliding window
    burstiness: float | None = None
    if len(timestamps) >= 5:
        ts_sorted = sorted(timestamps)
        max_in_window = 0
        left = 0
        window_sec = 48 * 3600
        for right, t in enumerate(ts_sorted):
            while t - ts_sorted[left] > window_sec:
                left += 1
            max_in_window = max(max_in_window, right - left + 1)
        burstiness = max_in_window / len(ts_sorted)

    return {
        "total_reviews": total_reviews,
        "total_positive": total_positive,
        "total_negative": total_negative,
        "positive_ratio": positive_ratio,
        "review_score_desc": qs.get("review_score_desc"),
        "sampled_count": len(reviews),
        "pos_median_playtime_hrs": float(np.median(pos_playtimes)) if pos_playtimes else None,
        "neg_median_playtime_hrs": float(np.median(neg_playtimes)) if neg_playtimes else None,
        "pos_p90_playtime_hrs": (
            float(np.percentile(pos_playtimes, 90)) if pos_playtimes else None
        ),
        "low_game_count_pos_ratio": (pos_low_games / pos_count) if pos_count > 0 else None,
        "free_key_pos_ratio": (pos_free_or_key / pos_count) if pos_count > 0 else None,
        "review_burstiness_48h": burstiness,
        "slop_keyword_neg_ratio": (neg_slop_hits / neg_count) if neg_count > 0 else None,
        "median_review_len": float(np.median(lengths)) if lengths else None,
        "raw_sample": reviews[:20],
    }


def normalize_appdetails(appid: int, data: dict[str, Any], html_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalize Steam's `appdetails` JSON + HTML metadata into our DB row shape."""
    html_meta = html_meta or {}
    price = data.get("price_overview") or {}
    release = data.get("release_date") or {}
    release_str = release.get("date")
    screenshots = [
        {
            "id": s.get("id"),
            "thumbnail": s.get("path_thumbnail"),
            "full": s.get("path_full"),
        }
        for s in (data.get("screenshots") or [])
        if s.get("path_thumbnail") or s.get("path_full")
    ]
    demos = data.get("demos") or []
    dlcs = data.get("dlc") or []
    achievements = data.get("achievements") or {}
    metacritic = data.get("metacritic") or {}
    recommendations = data.get("recommendations") or {}
    support_info = data.get("support_info") or {}
    categories = [c.get("description") for c in (data.get("categories") or []) if c.get("description")]
    genres = [g.get("description") for g in (data.get("genres") or []) if g.get("description")]
    supported_languages = data.get("supported_languages") or ""

    return {
        "appid": appid,
        "title": data.get("name") or f"App {appid}",
        "app_type": data.get("type"),
        "is_free": bool(data.get("is_free")),
        "price_cents": 0 if data.get("is_free") else price.get("initial"),
        "discount_percent": price.get("discount_percent") or 0,
        "coming_soon": bool(release.get("coming_soon")),
        "early_access": bool(html_meta.get("early_access") or ("Early Access" in genres)),
        "release_date": release_str,
        "release_ts": parse_steam_release_ts(release_str),
        "short_description": strip_html(data.get("short_description")),
        "about_the_game": strip_html(data.get("about_the_game") or data.get("detailed_description")),
        "developers": data.get("developers") or [],
        "publishers": data.get("publishers") or [],
        "genres": genres,
        "categories": categories,
        "tags": html_meta.get("tags") or [],
        "supported_languages": strip_html(supported_languages),
        "language_count": count_supported_languages(supported_languages),
        "has_demo": len(demos) > 0,
        "demo_count": len(demos),
        "dlc_count": len(dlcs),
        "achievement_count": int(achievements.get("total") or 0),
        "movie_count": len(data.get("movies") or []),
        "screenshot_count": len(screenshots),
        "screenshots": screenshots,
        "header_image": data.get("header_image"),
        "capsule_image": data.get("capsule_image") or data.get("capsule_imagev5"),
        "website": data.get("website"),
        "support_url": support_info.get("url") or support_info.get("email"),
        "metacritic_score": metacritic.get("score"),
        "recommendations_total": int(recommendations.get("total") or 0),
        "ai_disclosed": bool(html_meta.get("ai_disclosed")),
        "ai_disclosure_text": html_meta.get("ai_disclosure_text"),
        "raw_appdetails": data,
    }


class SteamSource(ContentSource):
    """Polite Steam storefront client using public endpoints (no API key required)."""

    platform = "steam"

    def __init__(
        self,
        store_delay: float = STEAM_STORE_DELAY_SEC,
        review_delay: float = STEAM_REVIEW_DELAY_SEC,
        client: httpx.Client | None = None,
    ) -> None:
        self.store_delay = store_delay
        self.review_delay = review_delay
        self._owns_client = client is None
        self.client = client or httpx.Client(
            timeout=HTTP_TIMEOUT_SEC,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
            cookies={"birthtime": "568022401", "mature_content": "1", "wants_mature_content": "1"},
        )

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "SteamSource":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
        for attempt in range(3):
            resp = self.client.get(url, params=params)
            if resp.status_code == 429:
                time.sleep(5.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        return None

    def discover_apps(
        self,
        limit: int = 50,
        sort_by: str = "Released_DESC",
        extra_filter: str | None = None,
    ) -> list[int]:
        """Discover Steam game appids via the public store search endpoint."""
        appids: list[int] = []
        seen: set[int] = set()
        start = 0
        page_size = 50

        while len(appids) < limit:
            params: dict[str, Any] = {
                "query": "",
                "start": start,
                "count": page_size,
                "category1": "998",  # Games only
                "sort_by": sort_by,
                "infinite": "1",
            }
            if extra_filter:
                params["filter"] = extra_filter

            payload = self._get_json(
                "https://store.steampowered.com/search/results/", params=params
            )
            if not payload or not payload.get("results_html"):
                break

            soup = BeautifulSoup(payload["results_html"], "html.parser")
            found_on_page = 0
            for row in soup.select("a.search_result_row"):
                raw_id = row.get("data-ds-appid")
                if not raw_id:
                    continue
                # Bundles can list comma-separated appids; take first
                first_id = str(raw_id).split(",")[0].strip()
                if first_id.isdigit():
                    aid = int(first_id)
                    if aid not in seen:
                        seen.add(aid)
                        appids.append(aid)
                        found_on_page += 1
                        if len(appids) >= limit:
                            break
            if found_on_page == 0:
                break
            start += page_size
            time.sleep(self.store_delay)

        return appids

    def discover_recent(self, limit: int = 50) -> list[str]:
        return [str(aid) for aid in self.discover_apps(limit=limit, sort_by="Released_DESC")]

    def discover_apps_by_date(
        self,
        target_date: str,
        limit: int | None = None,
        max_offset: int = 100000,
    ) -> list[int]:
        """Binary-search Steam's Released_DESC feed to find games released on `YYYY-MM-DD`."""
        dt = datetime.strptime(target_date.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
        target_ts = int(dt.timestamp())

        def _fetch_page(start: int) -> list[tuple[int, int | None]]:
            payload = self._get_json(
                "https://store.steampowered.com/search/results/",
                params={
                    "query": "",
                    "start": start,
                    "count": 50,
                    "category1": "998",
                    "sort_by": "Released_DESC",
                    "infinite": "1",
                },
            )
            if not payload or not payload.get("results_html"):
                return []
            soup = BeautifulSoup(payload["results_html"], "html.parser")
            out: list[tuple[int, int | None]] = []
            for row in soup.select("a.search_result_row"):
                raw_id = str(row.get("data-ds-appid") or "").split(",")[0].strip()
                dt_el = row.select_one(".search_released")
                dt_str = dt_el.get_text(strip=True) if dt_el else ""
                if raw_id.isdigit():
                    out.append((int(raw_id), parse_steam_release_ts(dt_str)))
            return out

        # Exponential search to find upper bound <= target_ts
        lo = 0
        hi = 500
        while hi < max_offset:
            rows = _fetch_page(hi)
            time.sleep(min(self.store_delay, 0.5))
            if not rows:
                break
            ts_vals = [ts for _, ts in rows if ts is not None]
            if ts_vals and min(ts_vals) <= target_ts:
                break
            lo = hi
            hi = min(max_offset, hi * 2)

        # Binary search for first page containing ts <= target_ts
        while lo + 50 < hi:
            mid = ((lo + hi) // 100) * 50
            rows = _fetch_page(mid)
            time.sleep(min(self.store_delay, 0.5))
            ts_vals = [ts for _, ts in rows if ts is not None]
            if not rows or not ts_vals:
                hi = mid
                continue
            if max(ts_vals) > target_ts:
                lo = mid
            else:
                hi = mid

        # Walk linearly across the matching date window
        matched: list[int] = []
        seen: set[int] = set()
        start = max(0, lo - 100)
        while start <= hi + 600:
            rows = _fetch_page(start)
            if not rows:
                break
            for aid, ts in rows:
                if ts == target_ts and aid not in seen:
                    seen.add(aid)
                    matched.append(aid)
                    if limit is not None and len(matched) >= limit:
                        return matched
            ts_vals = [ts for _, ts in rows if ts is not None]
            if ts_vals and max(ts_vals) < target_ts:
                break
            start += 50
            time.sleep(min(self.store_delay, 0.5))

        return matched

    def fetch_item(self, external_id: str, include_html: bool = True) -> dict[str, Any] | None:
        appid = int(external_id)
        payload = self._get_json(
            "https://store.steampowered.com/api/appdetails",
            params={"appids": str(appid), "l": "english", "cc": "us"},
        )
        if not payload:
            return None
        entry = payload.get(str(appid))
        if not entry or not entry.get("success") or not entry.get("data"):
            return None

        html_meta: dict[str, Any] = {}
        if include_html:
            time.sleep(self.store_delay * 0.5)
            resp = self.client.get(f"https://store.steampowered.com/app/{appid}/")
            if resp.status_code == 200:
                html_meta = parse_store_html(resp.text)

        return normalize_appdetails(appid, entry["data"], html_meta=html_meta)

    def fetch_reviews(self, appid: int, num_per_page: int = 100) -> dict[str, Any] | None:
        input_payload = {
            "appid": int(appid),
            "num_per_page": min(int(num_per_page), 100),
            "filter": 1,  # recent
            "purchase_type": 1,  # all purchase types
            "languages": ["all"],
        }
        payload = self._get_json(
            "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/",
            params={"input_json": json.dumps(input_payload)},
        )
        if not payload or not isinstance(payload.get("response"), dict):
            return None
        return compute_review_forensics(payload)

    def fetch_curator_recommendations(
        self, curator_id: str, max_items: int = 200
    ) -> list[dict[str, Any]]:
        """Fetch public recommendations for a Steam Curator ID."""
        recs: list[dict[str, Any]] = []
        start = 0
        count = 50
        while len(recs) < max_items:
            payload = self._get_json(
                f"https://store.steampowered.com/curator/{curator_id}/ajaxgetfilteredrecommendations/render/",
                params={"query": "", "start": start, "count": count, "sort": "recent"},
            )
            if not payload or not payload.get("results_html"):
                break
            soup = BeautifulSoup(payload["results_html"], "html.parser")
            rows = soup.select(".recommendation")
            if not rows:
                break
            for row in rows:
                link = row.select_one("a[data-ds-appid]")
                if not link:
                    continue
                raw_id = str(link.get("data-ds-appid") or "").split(",")[0].strip()
                if not raw_id.isdigit():
                    continue
                blurb_el = row.select_one(".recommendation_desc")
                blurb = blurb_el.get_text(" ", strip=True) if blurb_el else None
                rec_type = "recommended"
                if row.select_one(".color_not_recommended"):
                    rec_type = "not_recommended"
                elif row.select_one(".color_informational"):
                    rec_type = "informational"
                recs.append(
                    {
                        "appid": int(raw_id),
                        "recommendation_type": rec_type,
                        "blurb": blurb,
                    }
                )
                if len(recs) >= max_items:
                    break
            start += count
            time.sleep(self.store_delay)
        return recs

    def fetch_publisher_profile(
        self, publisher_name: str, max_sample: int = 50
    ) -> dict[str, Any] | None:
        """Fetch live Steam catalog cadence and title-template stats for a publisher."""
        clean_pub = (publisher_name or "").strip()
        if not clean_pub:
            return None
        payload = self._get_json(
            "https://store.steampowered.com/search/results/",
            params={
                "publisher": clean_pub,
                "category1": "998",
                "sort_by": "Released_DESC",
                "start": 0,
                "count": min(int(max_sample), 50),
                "infinite": "1",
            },
        )
        if not payload:
            return None
        total_count = int(payload.get("total_count") or 0)
        soup = BeautifulSoup(payload.get("results_html") or "", "html.parser")
        items: list[tuple[str, int | None]] = []
        for row in soup.select("a.search_result_row"):
            t_el = row.select_one(".title")
            d_el = row.select_one(".search_released")
            title = t_el.get_text(strip=True) if t_el else ""
            dt_str = d_el.get_text(strip=True) if d_el else ""
            if title:
                items.append((title, parse_steam_release_ts(dt_str)))
        return compute_publisher_catalog_stats(clean_pub, total_count, items)


def compute_publisher_catalog_stats(
    publisher_name: str,
    total_count: int,
    items: list[tuple[str, int | None]],
) -> dict[str, Any]:
    """Compute time-invariant publisher release velocity, burstiness, and title-template repetition."""
    titles = [t for t, _ in items if t]
    ts_list = sorted(int(ts) for _, ts in items if ts is not None)
    sampled = len(titles)
    total = max(int(total_count), sampled)

    # Max games released within any 90-day / 365-day sliding window (time-invariant)
    burst_90 = 0
    burst_365 = 0
    if ts_list:
        j90 = 0
        j365 = 0
        for i, t in enumerate(ts_list):
            while ts_list[j90] < t - 90 * 86400:
                j90 += 1
            while ts_list[j365] < t - 365 * 86400:
                j365 += 1
            burst_90 = max(burst_90, i - j90 + 1)
            burst_365 = max(burst_365, i - j365 + 1)

    games_per_year: float | None = None
    median_gap_days: float | None = None
    if len(ts_list) >= 2:
        span_years = max((ts_list[-1] - ts_list[0]) / (365.25 * 86400.0), 0.10)
        games_per_year = float(len(ts_list) / span_years)
        gaps = [max(0.0, (ts_list[k + 1] - ts_list[k]) / 86400.0) for k in range(len(ts_list) - 1)]
        median_gap_days = float(np.median(gaps))
    elif total == 1:
        games_per_year = 1.0

    # Title-template repetition: share of recent titles matching a repeated prefix/suffix
    # requiring >= 3 matching titles so normal 2-game sequels (e.g. Hades / Hades II) stay 0.0.
    template_ratio = 0.0
    if len(titles) >= 3:
        prefix_counts: Counter[str] = Counter()
        suffix_counts: Counter[str] = Counter()
        for t in titles:
            alnum = re.sub(r"[^a-z0-9]+", "", t.lower())
            if len(alnum) >= 5:
                prefix_counts[alnum[:5]] += 1
            words = re.findall(r"[a-z0-9]+", t.lower())
            if len(words) >= 2:
                prefix_counts[f"w:{words[0]} {words[1]}"] += 1
                suffix_counts[f"s:{words[-1]}"] += 1
        max_cluster = max(
            [c for c in (*prefix_counts.values(), *suffix_counts.values()) if c >= 3],
            default=0,
        )
        template_ratio = float(max_cluster / len(titles))

    return {
        "publisher_key": normalize_publisher_key(publisher_name),
        "publisher_name": publisher_name.strip(),
        "steam_total_games": total,
        "sampled_count": sampled,
        "recent_90d_burst": burst_90,
        "recent_365d_count": burst_365,
        "games_per_year": games_per_year,
        "median_gap_days": median_gap_days,
        "title_template_ratio": template_ratio,
        "sample_titles": titles[:10],
    }


def ingest_publisher_profiles(
    conn: sqlite3.Connection,
    publisher_names: list[str] | None = None,
    source: SteamSource | None = None,
    skip_existing: bool = True,
    on_progress: Any = None,
) -> dict[str, int]:
    """Fetch and cache live Steam publisher catalog stats for all unique publishers."""
    owns = source is None
    src = source or SteamSource()
    stats = {"fetched": 0, "skipped": 0, "failed": 0}

    if publisher_names is None:
        rows = conn.execute(
            "SELECT DISTINCT publisher_name FROM items WHERE platform = 'steam' AND publisher_name IS NOT NULL AND TRIM(publisher_name) != ''"
        ).fetchall()
        raw_pubs = [str(r[0]).strip() for r in rows]
    else:
        raw_pubs = [p.strip() for p in publisher_names if p and p.strip()]

    # Deduplicate by normalized key preserving display name
    pub_map: dict[str, str] = {}
    for p in raw_pubs:
        key = normalize_publisher_key(p)
        if key and key not in pub_map:
            pub_map[key] = p

    existing_keys: set[str] = set()
    if skip_existing:
        existing_keys = {
            r[0] for r in conn.execute("SELECT publisher_key FROM publisher_profiles").fetchall()
        }

    ordered = list(pub_map.items())
    try:
        for idx, (pub_key, pub_name) in enumerate(ordered, start=1):
            if skip_existing and pub_key in existing_keys:
                stats["skipped"] += 1
                continue
            try:
                prof = src.fetch_publisher_profile(pub_name)
                if prof:
                    upsert_publisher_profile(conn, prof)
                    conn.commit()
                    stats["fetched"] += 1
                    if on_progress:
                        on_progress(
                            idx,
                            len(ordered),
                            pub_name,
                            f"total={prof['steam_total_games']} burst90={prof['recent_90d_burst']} tmpl={prof['title_template_ratio']:.0%}",
                        )
                else:
                    stats["failed"] += 1
            except Exception as exc:
                stats["failed"] += 1
                if on_progress:
                    on_progress(idx, len(ordered), pub_name, f"error: {exc}")
            time.sleep(min(src.store_delay, 0.45))
    finally:
        if owns:
            src.close()

    return stats


def ingest_appids(
    conn: sqlite3.Connection,
    appids: list[int],
    source: SteamSource | None = None,
    skip_existing: bool = True,
    fetch_reviews: bool = True,
    fetch_publisher_profiles: bool = True,
    on_progress: Any = None,
) -> dict[str, int]:
    """Ingest a batch of Steam appids (store details + HTML + review forensics + publisher stats)."""
    owns = source is None
    src = source or SteamSource()
    stats = {"ingested": 0, "skipped": 0, "failed": 0}

    existing_ids = set()
    if skip_existing:
        existing_ids = {
            int(r[0]) for r in conn.execute("SELECT appid FROM steam_games").fetchall()
        }
    cached_pub_keys = {
        r[0] for r in conn.execute("SELECT publisher_key FROM publisher_profiles").fetchall()
    }

    try:
        for idx, appid in enumerate(appids, start=1):
            if skip_existing and appid in existing_ids:
                stats["skipped"] += 1
                if on_progress:
                    on_progress(idx, len(appids), appid, "skipped")
                continue

            try:
                game = src.fetch_item(str(appid), include_html=True)
                if not game:
                    stats["failed"] += 1
                    if on_progress:
                        on_progress(idx, len(appids), appid, "not_found")
                    continue

                item_id = upsert_steam_game(conn, game)

                if fetch_reviews:
                    time.sleep(src.review_delay)
                    rev = src.fetch_reviews(appid)
                    if rev:
                        upsert_review_summary(conn, item_id, rev)

                if fetch_publisher_profiles:
                    pubs = game.get("publishers") or []
                    pub_name = str(pubs[0]).strip() if pubs else ""
                    pub_key = normalize_publisher_key(pub_name)
                    if pub_key and pub_key not in cached_pub_keys:
                        time.sleep(min(src.store_delay, 0.45))
                        try:
                            prof = src.fetch_publisher_profile(pub_name)
                            if prof:
                                upsert_publisher_profile(conn, prof)
                                cached_pub_keys.add(pub_key)
                        except Exception:
                            pass

                conn.commit()
                stats["ingested"] += 1
                if on_progress:
                    on_progress(idx, len(appids), appid, game["title"])
            except Exception as exc:
                stats["failed"] += 1
                if on_progress:
                    on_progress(idx, len(appids), appid, f"error: {exc}")
            time.sleep(src.store_delay)
    finally:
        if owns:
            src.close()

    return stats


def ingest_curator(
    conn: sqlite3.Connection,
    curator_id: str,
    name: str,
    trust_weight: float = 1.0,
    max_items: int = 200,
    source: SteamSource | None = None,
) -> int:
    owns = source is None
    src = source or SteamSource()
    try:
        upsert_curator(conn, curator_id=curator_id, platform="steam", name=name, trust_weight=trust_weight)
        recs = src.fetch_curator_recommendations(curator_id, max_items=max_items)
        for rec in recs:
            upsert_curator_recommendation(
                conn,
                curator_id=curator_id,
                item_id=f"steam:{rec['appid']}",
                recommendation_type=rec["recommendation_type"],
                blurb=rec.get("blurb"),
            )
        conn.commit()
        return len(recs)
    finally:
        if owns:
            src.close()
