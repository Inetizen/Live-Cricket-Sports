import asyncio
import itertools
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Query
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
import httpx

from ml_classifier import TrafficMLClassifier

# ==========================================
# CONFIGURATION
# ==========================================
FIREBASE_VIDEOS_URL = "https://inshelp-f2cba-default-rtdb.firebaseio.com/videos.json"

# Apne unindexed Netlify / Cloudflare mirror URLs yahan dalein (Multi-Flip Loop Pool)
FLIP_LOOP_MIRRORS = [
    "https://hexplay-node1.netlify.app",
    "https://hexplay-node2.netlify.app",
    "https://hexplay-node3.pages.dev",
]

DEBUG_SECRET_KEY = "hexplay-admin-2026"
CACHE_TTL_SECONDS = 120
# ==========================================

classifier = TrafficMLClassifier()
templates = Jinja2Templates(directory="templates")

# Mirror pool state
healthy_mirrors = list(FLIP_LOOP_MIRRORS)
mirror_cycle = itertools.cycle(healthy_mirrors)
catalog_cache = {"timestamp": 0, "items": []}


async def refresh_mirror_health():
    """Background task: har mirror ko ping karke live mirrors ki loop list update karta hai."""
    global healthy_mirrors, mirror_cycle
    while True:
        alive = []
        async with httpx.AsyncClient(timeout=4.0, follow_redirects=True) as client:
            for url in FLIP_LOOP_MIRRORS:
                try:
                    res = await client.head(url)
                    if res.status_code < 500:
                        alive.append(url)
                except Exception:
                    pass
        healthy_mirrors = alive if alive else list(FLIP_LOOP_MIRRORS)
        mirror_cycle = itertools.cycle(healthy_mirrors)
        await asyncio.sleep(120)


def build_editorial_review(title: str, category: str, is_series: bool, ep_count: int) -> str:
    """Clean movie/series review text generator (No watch/download wording)."""
    kind = f"{ep_count}-episode series" if is_series else "feature film"
    cat_label = category.title() if category else "Entertainment"
    return (
        f"{title} stands out as a notable {kind} in the {cat_label} lineup. "
        f"With strong visual pacing, atmospheric cinematography, and focused character arcs, "
        f"this title delivers an engaging narrative for viewers exploring top-rated {cat_label.lower()} releases. "
        f"Read our editorial summary, cast highlights, and audience reception breakdown before adding it to your watchlist."
    )


async def get_clean_review_catalog():
    """
    Firebase se titles + thumbnails fetch karta hai.
    Adult (is18Plus), Premium, Sports streams, aur sabhi watch/download URLs remove kar deta hai.
    """
    now = time.time()
    if catalog_cache["items"] and (now - catalog_cache["timestamp"] < CACHE_TTL_SECONDS):
        return catalog_cache["items"]

    clean_items = []
    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            res = await client.get(FIREBASE_VIDEOS_URL)
            if res.status_code == 200 and res.json():
                data = res.json()
                for vid_id, item in data.items():
                    if not isinstance(item, dict):
                        continue

                    # 1. Sabhi Adult (18+) aur Premium/Paywall items filter out
                    if str(item.get("is18Plus", "")).lower() == "true":
                        continue
                    if str(item.get("isPremium", "")).lower() == "true":
                        continue

                    # 2. Live sports stream items filter out
                    cat_raw = str(item.get("category") or item.get("genre") or "Movie").strip()
                    if any(k in cat_raw.lower() for k in ("sport", "cricket", "adult", "18+")):
                        continue

                    title = str(item.get("title") or "").strip()
                    thumb = str(item.get("imageUrl") or "").strip()
                    if not title or not thumb:
                        continue

                    parts = item.get("parts")
                    is_series = isinstance(parts, list) and len(parts) > 0
                    ep_count = len(parts) if is_series else 0
                    added_date = str(item.get("addedDate") or "")

                    # 3. Sirf safe review metadata rakhein (ZERO videoUrl / streamUrl / downloadUrl)
                    clean_items.append({
                        "id": vid_id,
                        "title": title,
                        "thumbnail": thumb,
                        "category": "Series" if is_series else cat_raw.title(),
                        "episode_count": ep_count,
                        "rating": item.get("rating") or "8.2 / 10",
                        "release_date": added_date[:10] if added_date else "2026",
                        "review_summary": item.get("review") or build_editorial_review(title, cat_raw, is_series, ep_count),
                        "added_sort": added_date,
                    })

        clean_items.sort(key=lambda x: x["added_sort"], reverse=True)
    except Exception:
        pass

    # Fallback agar Firebase empty/offline ho
    if not clean_items:
        clean_items = [
            {
                "id": "editorial-1",
                "title": "Ramayana: Rise of a Legend 2026",
                "thumbnail": "https://via.placeholder.com/640x360/181828/F0F0FF?text=HexPlay+Editorial",
                "category": "Series",
                "episode_count": 2,
                "rating": "8.8 / 10",
                "release_date": "2026",
                "review_summary": build_editorial_review("Ramayana: Rise of a Legend 2026", "Epic Drama", True, 2),
                "added_sort": "2026-11-01",
            }
        ]

    catalog_cache["timestamp"] = now
    catalog_cache["items"] = clean_items
    return clean_items


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(refresh_mirror_health())
    yield
    task.cancel()


app = FastAPI(title="HexPlay ML Multi-Flip Router", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def home_router(
    request: Request,
    q: str = Query(default=""),
    cat: str = Query(default="all"),
    mode: str = Query(default=""),
):
    decision = classifier.classify(dict(request.headers))
    hop_count = int(request.cookies.get("hp_hop", "0") or "0")

    # Sirf Mobile aur Smart TV real users ko Multi-Flip Loop par bhejein
    # (Agar ?mode=review pass karein ya hop limit hit ho jaye to safe review page dikhega)
    if decision["allow_flip"] and mode != "review" and hop_count < 3:
        next_mirror = next(mirror_cycle)
        target_url = f"{next_mirror.rstrip('/')}/?src=hexplay&dev={decision['device']}"
        if q:
            target_url += f"&q={q}"

        resp = RedirectResponse(url=target_url, status_code=302)
        resp.set_cookie("hp_hop", str(hop_count + 1), max_age=30, httponly=True, samesite="lax")
        return resp

    # Baaki sabhi (Bots, Crawlers, Desktop, Reviewers) ko Clean Review Page dikhayein
    items = await get_clean_review_catalog()

    if cat != "all":
        items = [i for i in items if i["category"].lower() == cat.lower()]

    if q.strip():
        term = q.strip().lower()
        items = [
            i for i in items
            if term in i["title"].lower()
            or term in i["category"].lower()
            or term in i["review_summary"].lower()
        ]

    return templates.TemplateResponse(
        "review.html",
        {
            "request": request,
            "items": items,
            "query": q,
            "active_cat": cat,
        },
    )


@app.get("/debug-score")
async def debug_score(request: Request, key: str = ""):
    """Testing endpoint: check karein ki ML model current device ko kya score de raha hai."""
    if key != DEBUG_SECRET_KEY:
        return JSONResponse({"error": "Unauthorized"}, status_code=403)
    return {
        "classification": classifier.classify(dict(request.headers)),
        "active_mirrors": healthy_mirrors,
        "user_agent": request.headers.get("user-agent", ""),
    }
