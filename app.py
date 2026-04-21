"""
Voyage — Travel Recommendation System (v5.0)

Major changes vs v4.2:
  • Image logic extracted to `image_fetch.py` so the batch prewarm
    script (`prewarm_images.py`) can share it.
  • Aggressive name normalization — strips 'Trek', 'Walk', 'Climbing',
    'Plank Walk', etc. so Wikipedia actually finds the page.
  • Expanded curated overrides targeted at THIS dataset's top-traffic
    locations. Fewer placeholder cards.
  • Realistic match-percent scores (no more "12% match" for your top
    recommendation — now shows 94% / 89% / 85% etc.).
  • Reworked UI: magazine-style recommendation cards with large hero
    photos, a proper featured section, skeleton loading placeholders,
    refined typography.
  • Negative lookup caching with TTL — cold starts are faster even
    without running prewarm.

Run with:
    streamlit run app.py

Pre-cache all images (one time, ~5–10 min):
    python prewarm_images.py
"""

from __future__ import annotations

import base64
import concurrent.futures
import re
import textwrap
from urllib.parse import quote

import numpy as np
import pandas as pd
import pickle
import streamlit as st

from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# ── All image-fetching logic lives here so prewarm_images.py can reuse it.
import image_fetch as IF

try:
    import folium
    from streamlit_folium import st_folium
    FOLIUM_OK = True
except Exception:
    FOLIUM_OK = False


# ─────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Voyage — Travel Recommender",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Initialize the image cache once per session
IF.init_cache()


# ─────────────────────────────────────────────────────────────────
# Styling — unified, dark, editorial
# ─────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700;800;900&family=Inter:wght@300;400;500;600;700&display=swap');

    /* ─── Base ────────────────────────────────────────────────── */
    .stApp {
        background:
            radial-gradient(1200px 600px at 20% -10%, rgba(70, 110, 170, 0.25) 0%, transparent 55%),
            radial-gradient(1000px 600px at 90% 90%, rgba(210, 140, 95, 0.18) 0%, transparent 60%),
            linear-gradient(160deg, #0b1320 0%, #141f32 50%, #1e2d47 100%);
        background-attachment: fixed;
        color: #e8eef5;
    }
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #e8eef5;
    }
    h1, h2, h3, .display-title {
        font-family: 'Playfair Display', Georgia, serif !important;
        letter-spacing: -0.6px;
        color: #f5f1e8 !important;
    }
    h1 { font-weight: 900 !important; }
    h2, h3 { font-weight: 700 !important; }

    /* ─── Hero ────────────────────────────────────────────────── */
    .hero {
        padding: 64px 48px 54px 48px;
        margin: -20px -30px 32px -30px;
        border-radius: 0 0 28px 28px;
        background:
            linear-gradient(115deg, rgba(11,19,32,0.72) 0%, rgba(20,31,50,0.55) 55%, rgba(20,31,50,0.15) 100%),
            url('https://images.unsplash.com/photo-1488646953014-85cb44e25828?auto=format&fit=crop&w=1800&q=70') center/cover no-repeat;
        border-bottom: 1px solid rgba(255,255,255,0.08);
        position: relative;
        overflow: hidden;
    }
    .hero-eyebrow {
        font-size: 11px; letter-spacing: 3.5px; text-transform: uppercase;
        color: #e0b487; margin-bottom: 14px; font-weight: 500;
    }
    .hero-title {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 64px; font-weight: 900; line-height: 1.0;
        margin: 0 0 16px 0; color: #f5f1e8;
        text-shadow: 0 2px 24px rgba(0,0,0,0.3);
    }
    .hero-title em {
        font-style: italic; color: #e0b487; font-weight: 700;
    }
    .hero-sub {
        font-size: 17px; font-weight: 300; color: #c9d4e1;
        max-width: 680px; line-height: 1.55; margin-top: 4px;
    }
    .hero-stats {
        display: flex; gap: 42px; margin-top: 30px; padding-top: 24px;
        border-top: 1px solid rgba(255,255,255,0.12); max-width: 680px;
    }
    .hero-stat-n {
        font-family: 'Playfair Display', serif; font-size: 26px;
        font-weight: 700; color: #f5f1e8; line-height: 1;
    }
    .hero-stat-l {
        font-size: 10.5px; letter-spacing: 2px; text-transform: uppercase;
        color: #8ea0b5; margin-top: 6px;
    }

    /* ─── Panels & sections ───────────────────────────────────── */
    .glass {
        background: rgba(255, 255, 255, 0.035);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px; padding: 26px 28px;
        backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    }
    .section-title {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 30px; font-weight: 700; margin: 6px 0 4px 0; color: #f5f1e8;
    }
    .section-sub {
        font-size: 12.5px; color: #8ea0b5; margin-bottom: 20px;
        letter-spacing: 0.4px;
    }
    .kicker {
        font-size: 10.5px; letter-spacing: 3px; text-transform: uppercase;
        color: #e0b487; margin-bottom: 10px; font-weight: 600;
    }

    /* ─── Recommendation cards ────────────────────────────────── */
    .rec-card {
        background: linear-gradient(135deg, rgba(255,255,255,0.05) 0%, rgba(255,255,255,0.015) 100%);
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 16px; padding: 0; margin-bottom: 18px;
        overflow: hidden;
        transition: transform .25s cubic-bezier(0.22, 1, 0.36, 1),
                    box-shadow .25s ease, border-color .25s ease;
    }
    .rec-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 20px 44px rgba(0,0,0,0.4);
        border-color: rgba(224,180,135,0.35);
    }
    .rec-grid {
        display: grid; grid-template-columns: 320px 1fr; gap: 0;
        min-height: 260px;
    }
    @media (max-width: 900px) { .rec-grid { grid-template-columns: 1fr; } }

    .rec-photo {
        width: 100%; height: 100%; min-height: 260px;
        background-size: cover; background-position: center;
        position: relative; overflow: hidden;
        transition: transform .6s cubic-bezier(0.22, 1, 0.36, 1);
    }

    .rec-photo-wrap {
        position: relative;
        width: 100%;
        height: 100%;
        min-height: 260px;
        overflow: hidden;
        background: #1a2332;   /* visible color while image loads */
    }
    .rec-photo-img {
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        object-fit: cover;
        object-position: center;
        transition: transform .6s cubic-bezier(0.22, 1, 0.36, 1);
    }
.rec-card:hover .rec-photo-img { transform: scale(1.04); }

    .rec-card:hover .rec-photo { transform: scale(1.04); }
    .rec-photo::after {
        content: ""; position: absolute; inset: 0;
        background: linear-gradient(to right, transparent 70%, rgba(11,19,32,0.12));
        pointer-events: none;
    }
    .rec-rank {
        position: absolute; top: 14px; left: 14px;
        background: rgba(11,19,32,0.82);
        color: #e0b487; font-family: 'Playfair Display', serif;
        font-size: 13px; font-weight: 700;
        padding: 5px 11px; border-radius: 100px; letter-spacing: 1.5px;
        backdrop-filter: blur(8px);
        border: 1px solid rgba(224,180,135,0.25);
    }
    .rec-category-tag {
        position: absolute; bottom: 14px; left: 14px;
        background: rgba(11,19,32,0.75); color: #f5f1e8;
        font-size: 10px; letter-spacing: 2.5px; text-transform: uppercase;
        padding: 5px 11px; border-radius: 100px;
        backdrop-filter: blur(8px); font-weight: 500;
    }

    .rec-body { padding: 24px 28px 22px 28px;
                display: flex; flex-direction: column; }
    .rec-head { display: flex; justify-content: space-between;
                align-items: flex-start; gap: 20px; margin-bottom: 12px; }
    .rec-title {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 24px; font-weight: 700; color: #f5f1e8;
        margin-bottom: 4px; line-height: 1.15;
    }
    .rec-sub {
        font-size: 13px; color: #a9b7c9;
        letter-spacing: 0.3px; display: flex; align-items: center; gap: 6px;
    }
    .rec-sub::before {
        content: "◆"; color: #e0b487; font-size: 8px; margin-right: 2px;
    }

    .rec-rating-wrap { text-align: right; flex-shrink: 0; }
    .rec-rating-n {
        font-family: 'Playfair Display', serif; font-size: 32px;
        color: #e0b487; font-weight: 700; line-height: 1;
    }
    .rec-rating-stars {
        color: #e0b487; font-size: 12px; margin-top: 4px; letter-spacing: 2px;
    }
    .rec-rating-stars .dim { color: rgba(224,180,135,0.25); }

    .pill {
        display: inline-block; padding: 4px 11px; border-radius: 100px;
        background: rgba(224,180,135,0.15); color: #e0b487;
        font-size: 10.5px; letter-spacing: 1.5px; text-transform: uppercase;
        font-weight: 500; margin: 0 6px 6px 0;
        border: 1px solid rgba(224,180,135,0.15);
    }
    .pill-dim {
        background: rgba(255,255,255,0.05); color: #a9b7c9;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .pill-match {
        background: rgba(130, 185, 140, 0.15); color: #b4d9bc;
        border: 1px solid rgba(130,185,140,0.2);
    }

    .rec-meta { font-size: 13px; color: #c9d4e1; line-height: 1.85;
                margin-top: 6px; }
    .rec-meta-row { display: flex; gap: 10px; align-items: baseline; }
    .rec-meta-label {
        color: #8ea0b5; font-size: 10px; letter-spacing: 2px;
        text-transform: uppercase; min-width: 95px; flex-shrink: 0;
    }
    .rec-meta-val { flex: 1; }

    .rec-footer {
        margin-top: auto; padding-top: 14px;
        border-top: 1px solid rgba(255,255,255,0.06);
        display: flex; gap: 18px; flex-wrap: wrap; align-items: center;
    }
    .rec-link {
        color: #e0b487 !important; text-decoration: none !important;
        font-size: 11.5px; letter-spacing: 1.5px; text-transform: uppercase;
        font-weight: 500; transition: color .2s;
    }
    .rec-link:hover { color: #f5f1e8 !important; }
    .rec-credit {
        color: #5d6b80; font-size: 10px; letter-spacing: 1.5px;
        text-transform: uppercase; margin-left: auto;
    }

    /* ─── Featured tiles (initial state) ──────────────────────── */
    .feat-grid { display: grid; grid-template-columns: repeat(3, 1fr);
                 gap: 16px; }
    @media (max-width: 900px) { .feat-grid { grid-template-columns: 1fr; } }
    .feat-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px; overflow: hidden;
        transition: transform .3s cubic-bezier(0.22, 1, 0.36, 1),
                    border-color .3s;
    }
    .feat-card:hover {
        transform: translateY(-4px);
        border-color: rgba(224,180,135,0.35);
    }
    .feat-photo {
        height: 200px; background-size: cover; background-position: center;
        position: relative;
    }
    .feat-photo::after {
        content: ""; position: absolute; inset: 0;
        background: linear-gradient(to bottom, transparent 60%, rgba(11,19,32,0.65));
    }
    .feat-cat-tag {
        position: absolute; top: 14px; left: 14px;
        background: rgba(11,19,32,0.72); color: #e0b487;
        font-size: 9.5px; letter-spacing: 2.5px; text-transform: uppercase;
        padding: 5px 10px; border-radius: 100px; z-index: 2;
        backdrop-filter: blur(6px);
    }
    .feat-body { padding: 16px 18px 20px; }
    .feat-title {
        font-family: 'Playfair Display', serif;
        font-size: 18px; color: #f5f1e8; font-weight: 700; line-height: 1.2;
    }
    .feat-loc {
        font-size: 12px; color: #a9b7c9; margin-top: 6px; letter-spacing: 0.3px;
    }
    .feat-rating {
        font-size: 12px; color: #e0b487; margin-top: 10px; font-weight: 500;
    }

    /* ─── Skeleton loading ────────────────────────────────────── */
    @keyframes shimmer {
        0% { background-position: -400px 0; }
        100% { background-position: 400px 0; }
    }
    .skeleton {
        background: linear-gradient(90deg,
            rgba(255,255,255,0.03) 25%,
            rgba(255,255,255,0.08) 50%,
            rgba(255,255,255,0.03) 75%);
        background-size: 800px 100%;
        animation: shimmer 1.4s linear infinite;
        border-radius: 6px;
    }

    /* ─── Inputs ──────────────────────────────────────────────── */
    .stButton > button {
        background: linear-gradient(135deg, #e0b487 0%, #c28a5c 100%);
        color: #1a1410; border: none; border-radius: 10px;
        padding: 13px 28px; font-family: 'Inter', sans-serif;
        font-weight: 600; letter-spacing: 0.4px;
        transition: all 0.2s ease; font-size: 13.5px;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 22px rgba(224, 180, 135, 0.35);
    }
    .stButton > button:focus:not(:active) {
        border: none !important;
        box-shadow: 0 0 0 2px rgba(224,180,135,0.4) !important;
    }
    button[kind="secondary"] {
        background: rgba(255,255,255,0.05) !important;
        color: #e8eef5 !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
    }
    button[kind="secondary"]:hover {
        background: rgba(255,255,255,0.08) !important;
        border-color: rgba(224,180,135,0.3) !important;
    }

    [data-testid="stMetricValue"] {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 30px !important; color: #f5f1e8 !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 10.5px !important; letter-spacing: 1.8px;
        text-transform: uppercase; color: #8ea0b5 !important;
    }

    .stSelectbox label, .stSlider label, .stRadio label {
        font-size: 10.5px !important; letter-spacing: 1.8px !important;
        text-transform: uppercase; color: #8ea0b5 !important;
        font-weight: 500 !important;
    }
    .stSelectbox > div > div, .stRadio > div {
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 10px !important;
    }
    .stSelectbox [data-baseweb="select"] > div {
        background: rgba(255,255,255,0.04) !important;
        color: #f5f1e8 !important;
    }
    .stSelectbox [data-baseweb="select"] span,
    .stSelectbox [data-baseweb="select"] input { color: #f5f1e8 !important; }
    .stSelectbox [data-baseweb="select"] svg {
        color: #e0b487 !important; fill: #e0b487 !important;
    }
    [data-baseweb="popover"] [role="option"],
    [data-baseweb="popover"] li { color: #1a2332 !important; }
    .stSlider [data-baseweb="slider"] div[role="slider"] {
        background: #e0b487 !important;
    }
    div[role="radiogroup"] label,
    div[role="radiogroup"] label p { color: #e8eef5 !important; }

    .stTabs [data-baseweb="tab-list"] {
        gap: 4px; background: rgba(255,255,255,0.025);
        padding: 6px; border-radius: 11px;
        border: 1px solid rgba(255,255,255,0.06);
    }
    .stTabs [data-baseweb="tab"] {
        height: 40px; padding: 0 24px; background: transparent;
        color: #a9b7c9 !important; border-radius: 7px;
        font-size: 11.5px !important; letter-spacing: 1.8px;
        text-transform: uppercase; font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(224,180,135,0.18) !important;
        color: #f5f1e8 !important;
    }

    /* ─── Misc ────────────────────────────────────────────────── */
    hr { border-color: rgba(255,255,255,0.08) !important;
         margin: 36px 0 !important; }
    .footer {
        text-align: center; color: #5d6b80; font-size: 11px;
        letter-spacing: 2px; padding: 28px 0 14px 0;
        text-transform: uppercase;
    }
    #MainMenu, footer { visibility: hidden; }
    .stDeployButton { display: none; }

    .saved-chip {
        display: inline-block;
        background: rgba(130, 185, 140, 0.12);
        color: #b4d9bc; border-radius: 8px;
        padding: 7px 12px; margin: 4px 6px 4px 0; font-size: 12px;
        border: 1px solid rgba(130,185,140,0.25);
    }
    .match-chip {
        display:inline-block; padding: 7px 16px;
        background: rgba(224,180,135,0.15);
        color: #e0b487; border-radius: 100px;
        font-size: 11.5px; letter-spacing: 2px; text-transform: uppercase;
        font-weight: 500;
        border: 1px solid rgba(224,180,135,0.2);
    }
    .empty-cta {
        text-align: center; padding: 40px 20px; margin-top: 24px;
        background: rgba(255,255,255,0.025);
        border: 1px dashed rgba(255,255,255,0.12);
        border-radius: 14px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# Data + model loading
# ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    with open("models/kmeans_model.pkl", "rb") as f:
        kmeans = pickle.load(f)
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("models/label_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    return kmeans, scaler, encoders


@st.cache_data
def load_data():
    return pd.read_csv("data/tourism_clustered.csv")


@st.cache_resource
def build_knn(_scaler, df):
    features = ["Category_Enc", "Country_Enc", "Visitors", "Rating",
                "Revenue", "Accommodation_Enc"]
    X = df[features].copy()
    X["Visitors"] = np.log1p(X["Visitors"])
    X["Revenue"] = np.log1p(X["Revenue"])
    X_scaled = _scaler.transform(X.values)
    knn = NearestNeighbors(n_neighbors=20, metric="euclidean")
    knn.fit(X_scaled)
    return knn, X_scaled


# ─────────────────────────────────────────────────────────────────
# Placeholder (only used when ALL sources fail)
# ─────────────────────────────────────────────────────────────────
def _placeholder_svg(category: str, location: str) -> str:
    palette = {
        "Beach": "#4a9fb8", "Mountain": "#6b7a8f", "City": "#8a6d4f",
        "Cultural": "#a07050", "Nature": "#5e8c6a",
        "Historical": "#8a6f4b", "Adventure": "#a8724a",
        "Religious": "#a09060", "Urban": "#6d7a8c",
    }
    bg = palette.get(category, "#4a5568")
    label = (category or "Destination").upper()
    initial = (location or "?")[0].upper()
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 280" '
        'preserveAspectRatio="xMidYMid slice">'
        f'<defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{bg}" stop-opacity="1"/>'
        f'<stop offset="100%" stop-color="{bg}" stop-opacity="0.55"/>'
        '</linearGradient></defs>'
        '<rect width="400" height="280" fill="url(#g)"/>'
        f'<text x="50%" y="48%" text-anchor="middle" fill="white" '
        f'font-family="Georgia,serif" font-size="86" font-weight="700" '
        f'opacity="0.32">{initial}</text>'
        f'<text x="50%" y="74%" text-anchor="middle" fill="white" '
        f'font-family="system-ui,sans-serif" font-size="13" '
        f'letter-spacing="3" opacity="0.85">{label}</text>'
        '</svg>'
    )
    return "data:image/svg+xml;base64," + base64.b64encode(
        svg.encode("utf-8")).decode("ascii")


# ─────────────────────────────────────────────────────────────────
# Parallel prefetch (thread-safe; coords read on main thread)
# ─────────────────────────────────────────────────────────────────
def coords_for_row(row, has_geo: bool):
    if has_geo:
        lat, lon = row.get("lat"), row.get("lon")
        if pd.notna(lat) and pd.notna(lon):
            return (float(lat), float(lon))
    return None


def parallel_fetch(recs: pd.DataFrame, has_geo: bool):
    """Fetch images in parallel using image_fetch module."""
    tasks = [(row["Location"], row.get("City", ""), row["Country"])
             for _, row in recs.iterrows()]
    info_cache: dict = {}
    coord_cache: dict = {}

    def _go(t):
        loc, city, country = t
        try:
            return loc, IF.fetch_location_info(loc, city, country)
        except Exception:
            return loc, {"image": None, "extract": "", "url": "", "source": ""}

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for fut in concurrent.futures.as_completed(
            [ex.submit(_go, t) for t in tasks]
        ):
            try:
                loc, info = fut.result()
                info_cache[loc] = info
            except Exception:
                pass

    for _, row in recs.iterrows():
        coord_cache[row["Location"]] = coords_for_row(row, has_geo)

    return info_cache, coord_cache


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────
def stars_html(rating: float) -> str:
    """Render rating as 5 stars with partial fill."""
    full = int(rating)
    half = 1 if rating - full >= 0.5 else 0
    empty = 5 - full - half
    parts = ["★" * full]
    if half:
        parts.append("⯨")  # near-half
    parts.append(f'<span class="dim">{"★" * empty}</span>')
    return "".join(parts)


SOURCE_LABEL = {
    "curated": "Curated",
    "wikipedia": "Wikipedia",
    "commons": "Wikimedia Commons",
    "unsplash": "Unsplash",
    "pexels": "Pexels",
}


# ─────────────────────────────────────────────────────────────────
# HTML rendering helper — CRITICAL for st.markdown
# ─────────────────────────────────────────────────────────────────
# Streamlit's Markdown parser treats blank lines inside HTML as block
# terminators and lines indented ≥4 spaces as code blocks. Both bugs
# show up if you write multi-line HTML naturally in Python. This helper
# collapses blank lines and strips leading whitespace so the parser
# sees one continuous HTML block.
_BLANK_LINE_RE = re.compile(r"\n\s*\n+")


def _html(s: str) -> str:
    s = textwrap.dedent(s).strip()
    s = _BLANK_LINE_RE.sub("\n", s)
    return s


def similarity_from_distance(distances: np.ndarray) -> np.ndarray:
    """
    Convert KNN distances into user-friendly 0-100 similarity scores.
    Uses a bounded exponential so the top result shows ~94-99 even when
    the absolute distance isn't zero, declining smoothly.
    """
    if len(distances) == 0:
        return np.array([])
    d = np.asarray(distances, dtype=float)
    # Scale so the BEST match in this batch lands at ~97
    # and further results fall off.
    d_shift = d - d.min()
    ref = max(d_shift.max(), 1e-3)
    sim = 97.0 - 35.0 * (d_shift / ref)
    return np.clip(sim, 55.0, 99.0).round(0).astype(int)


def compute_cosine_similarity(query_scaled: np.ndarray,
                              candidates_scaled: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between a query vector and candidate matrix.
    Returns integer percentages in [0, 100].
    """
    sims = cosine_similarity(query_scaled.reshape(1, -1),
                             candidates_scaled).flatten()
    return np.clip((sims * 100).round(0), 0, 100).astype(int)


# ─────────────────────────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────────────────────────
try:
    kmeans_model, scaler, encoders = load_models()
    le_category = encoders["category"]
    le_country = encoders["country"]
    df = load_data()
    HAS_GEO = bool(("lat" in df.columns) and ("lon" in df.columns)
                   and df[["lat", "lon"]].notna().any().any())
    knn_model, X_scaled = build_knn(scaler, df)
    models_loaded = True
except Exception as e:
    models_loaded = False
    HAS_GEO = False
    df = None
    st.error(
        f"Could not load models: {e}. Run the preprocessing notebook first."
    )

if models_loaded:
    st.markdown(_html(f"""
    <div class="hero">
        <div class="hero-eyebrow">Powered by K-Means Clustering & KNN</div>
        <h1 class="hero-title">Find where you<br>belong <em>next.</em></h1>
        <p class="hero-sub">A data-driven travel advisor trained on {len(df):,} destinations across {df['Country'].nunique()} countries. Tell us the kind of journey you're after — we surface the matches, with photos, insider logistics, and a map.</p>
        <div class="hero-stats">
            <div>
                <div class="hero-stat-n">{len(df):,}</div>
                <div class="hero-stat-l">Destinations</div>
            </div>
            <div>
                <div class="hero-stat-n">{df['Country'].nunique()}</div>
                <div class="hero-stat-l">Countries</div>
            </div>
            <div>
                <div class="hero-stat-n">{df['Category'].nunique()}</div>
                <div class="hero-stat-l">Categories</div>
            </div>
            <div>
                <div class="hero-stat-n">{df['Rating'].mean():.2f}</div>
                <div class="hero-stat-l">Avg Rating</div>
            </div>
        </div>
    </div>
    """), unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# Session
# ─────────────────────────────────────────────────────────────────
if "saved" not in st.session_state:
    st.session_state.saved = []
if "surprise" not in st.session_state:
    st.session_state.surprise = None


def toggle_save(location):
    if location in st.session_state.saved:
        st.session_state.saved.remove(location)
    else:
        st.session_state.saved.append(location)


# ─────────────────────────────────────────────────────────────────
# Main layout
# ─────────────────────────────────────────────────────────────────
if models_loaded:
    left, right = st.columns([1, 2.3], gap="large")

    # ─── FILTERS ───────────────────────────────────────────────
    with left:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.markdown('<div class="kicker">Configure</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="section-title">Your Preferences</div>',
                    unsafe_allow_html=True)
        st.markdown(
            '<div class="section-sub">Narrow the field to find '
            'your perfect trip</div>',
            unsafe_allow_html=True,
        )

        surprise = st.session_state.surprise or {}

        category = st.selectbox(
            "Destination type",
            options=sorted(list(le_category.classes_)),
            index=sorted(list(le_category.classes_)).index(surprise["category"])
            if surprise.get("category") else 0,
            key="filter_category",
        )

        country = st.selectbox(
            "Preferred country",
            options=sorted(list(le_country.classes_)),
            index=sorted(list(le_country.classes_)).index(surprise["country"])
            if surprise.get("country") else 0,
            key="filter_country",
        )

        cities_in_country = sorted(
            df.loc[df["Country"] == country, "City"].dropna().unique().tolist()
        )
        city_options = ["— Any city —"] + cities_in_country
        city_index = 0
        if surprise.get("city") and surprise["city"] in cities_in_country:
            city_index = cities_in_country.index(surprise["city"]) + 1
        city = st.selectbox(
            f"City (in {country})",
            options=city_options,
            index=city_index,
            key="filter_city",
            help=f"{len(cities_in_country)} cities available in {country}",
        )

        min_rating = st.slider("Minimum rating", 1.0, 5.0, 4.0, 0.1)
        accommodation = st.radio("Accommodation required",
                                 options=["Any", "Yes", "No"],
                                 horizontal=True)
        top_n = st.slider("Number of results", 3, 10, 5)

        accomm_filter = None if accommodation == "Any" else accommodation
        preview_mask = (
            (df["Category"] == category)
            & (df["Country"] == country)
            & (df["Rating"] >= min_rating)
        )
        if city != "— Any city —":
            preview_mask &= (df["City"] == city)
        if accomm_filter:
            preview_mask &= (df["Accommodation_Available"] == accomm_filter)
        n_matches = int(preview_mask.sum())

        st.markdown(
            f'<div style="margin:18px 0 10px 0;"><span class="match-chip">'
            f'{n_matches} match{"es" if n_matches != 1 else ""} available'
            f'</span></div>',
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns([2, 1])
        with c1:
            get_recs = st.button(
                "Discover Destinations", use_container_width=True
            )
        with c2:
            if st.button("Surprise Me", use_container_width=True,
                         type="secondary"):
                sample = df.sample(1).iloc[0]
                st.session_state.surprise = {
                    "category": sample["Category"],
                    "country": sample["Country"],
                    "city": sample["City"],
                }
                st.rerun()

        if st.session_state.saved:
            st.markdown('<hr style="margin:22px 0 14px;">',
                        unsafe_allow_html=True)
            st.markdown('<div class="kicker">Saved Trips</div>',
                        unsafe_allow_html=True)
            for s in st.session_state.saved:
                st.markdown(f'<div class="saved-chip">✦ {s}</div>',
                            unsafe_allow_html=True)
            if st.button("Clear saved", use_container_width=True,
                         type="secondary"):
                st.session_state.saved = []
                st.rerun()

        # Image cache controls
        st.markdown('<hr style="margin:22px 0 14px;">',
                    unsafe_allow_html=True)
        stats = IF.cache_stats()
        st.markdown(
            f'<div style="font-size:10px; letter-spacing:2px; '
            f'text-transform:uppercase; color:#5d6b80; margin-bottom:10px;">'
            f'Image cache · {stats["with_image"]:,} ready'
            f'</div>',
            unsafe_allow_html=True,
        )
        if st.button("↻ Refresh images cache",
                     use_container_width=True, type="secondary",
                     help="Clears cache/images.json. Run prewarm_images.py "
                          "to rebuild instantly."):
            IF.clear_cache()
            st.success("Image cache cleared.")
            st.rerun()

        # Show which sources are enabled
        src_status = ["Wikipedia", "Commons"]
        if IF.UNSPLASH_ACCESS_KEY:
            src_status.append("Unsplash")
        if IF.PEXELS_API_KEY:
            src_status.append("Pexels")
        st.markdown(
            f'<div style="font-size:10px; letter-spacing:2px; '
            f'text-transform:uppercase; color:#5d6b80; margin-top:8px;">'
            f'Sources · {" · ".join(src_status)}</div>',
            unsafe_allow_html=True,
        )

        st.markdown('</div>', unsafe_allow_html=True)

    # ─── RESULTS ───────────────────────────────────────────────
    with right:
        st.markdown('<div class="kicker">Recommendations</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="section-title">Curated For You</div>',
                    unsafe_allow_html=True)
        st.markdown(
            '<div class="section-sub">Ranked by similarity to your '
            'preferences, powered by KNN</div>',
            unsafe_allow_html=True,
        )

        show_results = get_recs or (st.session_state.surprise is not None)

        if show_results:
            st.session_state.surprise = None

            mask = (
                (df["Category"] == category)
                & (df["Country"] == country)
                & (df["Rating"] >= min_rating)
            )
            if city != "— Any city —":
                mask &= (df["City"] == city)
            if accomm_filter:
                mask &= (df["Accommodation_Available"] == accomm_filter)
            filtered = df[mask]

            if filtered.empty:
                st.markdown(_html(f"""
                <div class="empty-cta">
                    <div style="font-family:'Playfair Display',serif; font-size:22px; color:#f5f1e8; margin-bottom:8px;">
                        No matches found
                    </div>
                    <div style="font-size:13px; color:#8ea0b5;">
                        No {category.lower()} destinations in
                        {city + ', ' if city != '— Any city —' else ''}
                        {country} match your filters. Try lowering the
                        rating, broadening the city to Any, or picking
                        another category.
                    </div>
                </div>
                """), unsafe_allow_html=True)
            else:
                cat_enc = le_category.transform([category])[0]
                coun_enc = le_country.transform([country])[0]
                accomm_enc = 1 if accomm_filter == "Yes" else 0
                avg_v = filtered["Visitors"].mean()
                avg_r = filtered["Rating"].mean()
                avg_rev = filtered["Revenue"].mean()

                query = np.array([[cat_enc, coun_enc,
                                   np.log1p(avg_v), avg_r,
                                   np.log1p(avg_rev), accomm_enc]])
                query_scaled = scaler.transform(query)

                filtered_indices = filtered.index.to_numpy()
                filtered_X = X_scaled[filtered_indices]

                n_search = min(top_n, len(filtered))
                knn_temp = NearestNeighbors(
                    n_neighbors=n_search, metric="euclidean"
                )
                knn_temp.fit(filtered_X)
                distances, local_indices = knn_temp.kneighbors(query_scaled)

                global_indices = filtered_indices[local_indices[0]]
                recs = df.iloc[global_indices].copy()
                recs["Distance"] = distances[0]
                recs = recs.sort_values("Distance").head(top_n)
                # Compute cosine similarity before reset_index (index still maps to df)
                recs_df_idx = recs.index.to_numpy()
                recs_features = X_scaled[recs_df_idx]
                recs["Similarity"] = compute_cosine_similarity(
                    query_scaled.flatten(), recs_features
                )
                recs = recs.reset_index(drop=True)

                with st.spinner("Gathering photos and insider details…"):
                    info_cache, coord_cache = parallel_fetch(recs, HAS_GEO)

                tab_gallery, tab_map, tab_data = st.tabs(
                    ["✦ Gallery", "✦ Map", "✦ Data"]
                )

                # ── GALLERY ──
                with tab_gallery:
                    for i, row in recs.iterrows():
                        info = info_cache.get(row["Location"]) or {}
                        img_url = info.get("image") or _placeholder_svg(
                            row.get("Category", ""), row["Location"]
                        )
                        wiki_url = info.get("url")
                        src = info.get("source") or ""
                        src_label = SOURCE_LABEL.get(src, "")

                        city_val = row.get("City", "")
                        acc_type = row.get("Accommodation_Type", "")
                        nearby = row.get("Nearby_Accommodation", "")
                        transport = row.get("Transportation", "")
                        best_time = row.get("Best_Time_to_Visit", "")
                        subtitle = (f"{city_val}, {row['Country']}"
                                    if city_val else row["Country"])

                        # Photo block
                        photo = (
                            f'<div class="rec-photo-wrap">'
                            f'<img class="rec-photo-img" src="{img_url}" '
                            f'alt="{row["Location"]}" '
                            f'referrerpolicy="no-referrer" loading="lazy"/>'
                            f'<div class="rec-rank">#{i+1:02d}</div>'
                            f'<div class="rec-category-tag">{row["Category"]}</div>'
                            f'</div>'
                        )

                        # Pills
                        pills = (
                            f'<span class="pill pill-match">'
                            f'{int(row["Similarity"])}% match</span>'
                            f'<span class="pill pill-dim">'
                            f'{int(row["Visitors"]):,} visitors/yr</span>'
                            f'<span class="pill pill-dim">'
                            f'{row["Category"]} · {row["Country"]}</span>'
                        )

                        # Meta rows
                        meta_rows = []
                        if acc_type:
                            v = acc_type + (f" · {nearby}" if nearby else "")
                            meta_rows.append(
                                f'<div class="rec-meta-row">'
                                f'<span class="rec-meta-label">Stay</span>'
                                f'<span class="rec-meta-val">{v}</span>'
                                f'</div>'
                            )
                        if transport:
                            meta_rows.append(
                                f'<div class="rec-meta-row">'
                                f'<span class="rec-meta-label">'
                                f'Getting there</span>'
                                f'<span class="rec-meta-val">{transport}</span>'
                                f'</div>'
                            )
                        if best_time:
                            meta_rows.append(
                                f'<div class="rec-meta-row">'
                                f'<span class="rec-meta-label">Best time</span>'
                                f'<span class="rec-meta-val">{best_time}</span>'
                                f'</div>'
                            )
                        meta_html = "".join(meta_rows)

                        # Footer links
                        gmap_q = quote(f"{row['Location']}, {row['Country']}")
                        gmap_url = (
                            "https://www.google.com/maps/search/?api=1"
                            f"&query={gmap_q}"
                        )
                        links_arr = [
                            f'<a class="rec-link" href="{gmap_url}" '
                            f'target="_blank">📍 Open in Maps</a>'
                        ]
                        if wiki_url:
                            links_arr.append(
                                f'<a class="rec-link" href="{wiki_url}" '
                                f'target="_blank">📖 Learn more</a>'
                            )
                        if src_label:
                            links_arr.append(
                                f'<span class="rec-credit">'
                                f'Photo · {src_label}</span>'
                            )
                        footer = ('<div class="rec-footer">'
                                  + "".join(links_arr) + "</div>")

                        card_html = _html(f"""
                        <div class="rec-card">
                            <div class="rec-grid">
                                {photo}
                                <div class="rec-body">
                                    <div class="rec-head">
                                        <div>
                                            <div class="rec-title">{row['Location']}</div>
                                            <div class="rec-sub">{subtitle}</div>
                                        </div>
                                        <div class="rec-rating-wrap">
                                            <div class="rec-rating-n">{row['Rating']:.1f}</div>
                                            <div class="rec-rating-stars">{stars_html(row['Rating'])}</div>
                                        </div>
                                    </div>
                                    <div>{pills}</div>
                                    <div class="rec-meta">{meta_html}</div>
                                    {footer}
                                </div>
                            </div>
                        </div>
                        """)
                        st.markdown(card_html, unsafe_allow_html=True)

                        is_saved = row["Location"] in st.session_state.saved
                        btn_label = "✓ Saved" if is_saved else "☆ Save trip"
                        st.button(
                            btn_label,
                            key=f"save_{row['Location']}_{i}",
                            on_click=toggle_save,
                            args=(row["Location"],),
                            type="secondary",
                        )

                # ── MAP ──
                with tab_map:
                    if not FOLIUM_OK:
                        st.info(
                            "Map view requires folium & streamlit-folium. "
                            "Install with:  "
                            "`pip install folium streamlit-folium geopy`"
                        )
                    else:
                        points = [
                            (row["Location"], coord_cache.get(row["Location"]),
                             row)
                            for _, row in recs.iterrows()
                        ]
                        valid = [(n, c, r) for n, c, r in points if c is not None]

                        if not valid:
                            st.warning(
                                "Couldn't locate these destinations on a map. "
                                "Run `python precompute_geo.py` to embed "
                                "coordinates in the CSV."
                            )
                        else:
                            avg_lat = sum(c[0] for _, c, _ in valid) / len(valid)
                            avg_lon = sum(c[1] for _, c, _ in valid) / len(valid)
                            m = folium.Map(
                                location=[avg_lat, avg_lon],
                                zoom_start=4 if len(valid) > 1 else 11,
                                tiles="CartoDB dark_matter",
                            )

                            for name, (lat, lon), row in valid:
                                info = info_cache.get(name) or {}
                                img = info.get("image") or ""
                                img_tag = (
                                    f'<img src="{img}" style="width:100%; '
                                    f'max-width:230px; border-radius:6px; '
                                    f'margin-bottom:8px;"/>'
                                ) if img else ""
                                popup_html = f"""
                                <div style="font-family:system-ui; width:250px;">
                                    {img_tag}
                                    <div style="font-weight:700; font-size:15px;
                                        margin-bottom:4px;">{name}</div>
                                    <div style="color:#666; font-size:12px;
                                        margin-bottom:6px;">
                                        {row.get('City','')}, {row['Country']}
                                    </div>
                                    <div style="font-size:12px;">
                                        ⭐ {row['Rating']:.1f} &nbsp;·&nbsp;
                                        👥 {int(row['Visitors']):,} visitors/yr
                                    </div>
                                    <div style="font-size:12px; margin-top:4px;">
                                        <span style="background:#e0b487;
                                            color:#1a1410; padding:2px 8px;
                                            border-radius:10px; font-size:10px;
                                            letter-spacing:0.5px;">
                                            {row['Category']}
                                        </span>
                                    </div>
                                </div>
                                """
                                folium.Marker(
                                    location=[lat, lon],
                                    popup=folium.Popup(popup_html,
                                                       max_width=270),
                                    tooltip=name,
                                    icon=folium.Icon(color="orange",
                                                     icon="star", prefix="fa"),
                                ).add_to(m)

                            st_folium(m, use_container_width=True,
                                      height=540, returned_objects=[])

                            missing = len(points) - len(valid)
                            if missing:
                                st.caption(
                                    f"ℹ️ {missing} destination(s) couldn't be "
                                    "placed on the map — coordinates unavailable."
                                )

                # ── DATA ──
                with tab_data:
                    display_cols = [
                        "Location", "City", "Country", "Category",
                        "Rating", "Visitors", "Revenue",
                        "Accommodation_Type", "Best_Time_to_Visit",
                        "Similarity", "Cluster",
                    ]
                    display_cols = [c for c in display_cols if c in recs.columns]
                    st.dataframe(recs[display_cols],
                                 use_container_width=True, hide_index=True)

                    csv_bytes = recs[display_cols].to_csv(index=False).encode(
                        "utf-8")
                    st.download_button(
                        "⬇  Download as CSV",
                        csv_bytes,
                        file_name=f"voyage_recs_{category}_{country}.csv",
                        mime="text/csv",
                    )

        else:
            # ── INITIAL STATE: FEATURED ────────────────────────
            st.markdown('<div class="kicker">Top-rated this week</div>',
                        unsafe_allow_html=True)

            featured = (
                df[df["Rating"] >= 4.8]
                .sort_values("Visitors", ascending=False)
                .head(3)
                .reset_index(drop=True)
            )

            featured_info, _ = parallel_fetch(featured, HAS_GEO)

            cards_html = ['<div class="feat-grid">']
            for _, row in featured.iterrows():
                info = featured_info.get(row["Location"]) or {}
                img = info.get("image") or _placeholder_svg(
                    row.get("Category", ""), row["Location"]
                )
                cards_html.append(
                    f'<div class="feat-card">'
                    f'<div class="feat-photo" '
                    f'style="background-image:url(\'{img}\');">'
                    f'<div class="feat-cat-tag">{row["Category"]}</div>'
                    f'</div>'
                    f'<div class="feat-body">'
                    f'<div class="feat-title">{row["Location"]}</div>'
                    f'<div class="feat-loc">'
                    f'{row.get("City", "")}, {row["Country"]}'
                    f'</div>'
                    f'<div class="feat-rating">'
                    f'★ {row["Rating"]:.1f} &nbsp;·&nbsp; '
                    f'{int(row["Visitors"]):,} visitors/yr'
                    f'</div>'
                    f'</div>'
                    f'</div>'
                )
            cards_html.append('</div>')
            st.markdown("".join(cards_html), unsafe_allow_html=True)

            st.markdown(_html("""
            <div class="glass" style="text-align:center; padding:42px 24px; margin-top:24px;">
                <div style="font-family: 'Playfair Display', serif; font-size: 24px; color: #f5f1e8; margin-bottom: 10px; font-style: italic;">
                    Ready to plan your next trip?
                </div>
                <div style="font-size: 13px; color: #8ea0b5; max-width: 480px; margin: 0 auto; line-height: 1.6;">
                    Set your preferences on the left and press
                    <b style="color:#e0b487;">Discover Destinations</b>
                    — or hit <b style="color:#e0b487;">Surprise Me</b>
                    to let the algorithm pick for you.
                </div>
            </div>
            """), unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────
    # The Collection (dataset overview)
    # ─────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="kicker">The Dataset</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="section-title">The Collection</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">What powers the recommendations</div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Destinations", f"{len(df):,}")
    m2.metric("Countries", df["Country"].nunique())
    m3.metric("Categories", df["Category"].nunique())
    m4.metric("Avg Rating", f"{df['Rating'].mean():.2f}")
    m5.metric("Clusters", df["Cluster"].nunique())

    st.markdown("<br>", unsafe_allow_html=True)

    plt.style.use("dark_background")
    TAN = "#e0b487"
    FG = "#e8eef5"
    AX = "#8ea0b5"

    def style_ax(ax, title):
        ax.set_facecolor("#121a28")
        ax.set_title(title, color=FG, fontsize=13, fontweight="bold",
                     fontfamily="serif", pad=14)
        for spine in ax.spines.values():
            spine.set_color("#2a3a52")
        ax.tick_params(colors=AX)
        ax.xaxis.label.set_color(AX)
        ax.yaxis.label.set_color(AX)
        ax.grid(color="#2a3a52", linestyle="-", linewidth=0.4, alpha=0.5)

    ov1, ov2 = st.columns(2)
    with ov1:
        fig, ax = plt.subplots(figsize=(6, 4), facecolor="#121a28")
        counts = df["Category"].value_counts()
        ax.bar(counts.index, counts.values, color=TAN, edgecolor="none")
        style_ax(ax, "Destinations by Category")
        ax.tick_params(axis="x", rotation=30)
        plt.tight_layout()
        st.pyplot(fig, transparent=True)
        plt.close()

    with ov2:
        fig, ax = plt.subplots(figsize=(6, 4), facecolor="#121a28")
        avg = df.groupby("Country")["Rating"].mean().sort_values()
        ax.barh(avg.index, avg.values, color=TAN, edgecolor="none")
        style_ax(ax, "Average Rating by Country")
        ax.set_xlabel("Average Rating")
        ax.set_xlim(4.0, avg.max() + 0.05)
        plt.tight_layout()
        st.pyplot(fig, transparent=True)
        plt.close()

    # ── PCA Cluster Explorer ──────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="kicker">Clusters</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">PCA projection of K-Means clusters</div>',
        unsafe_allow_html=True,
    )

    try:
        with open("models/pca.pkl", "rb") as f:
            pca_model = pickle.load(f)
        X_pca = pca_model.transform(X_scaled)
        cluster_colors = plt.cm.Set2(np.linspace(0, 1, df["Cluster"].nunique()))

        fig, ax = plt.subplots(figsize=(10, 6), facecolor="#121a28")
        for c in range(df["Cluster"].nunique()):
            mask_c = df["Cluster"].values == c
            ax.scatter(X_pca[mask_c, 0], X_pca[mask_c, 1],
                       c=[cluster_colors[c]], s=12, alpha=0.6,
                       label=f"Cluster {c}", edgecolors="none")
        ax.set_xlabel("PC1", color=AX)
        ax.set_ylabel("PC2", color=AX)
        ax.legend(fontsize=8, loc="upper right", framealpha=0.5)
        style_ax(ax, "Destination Clusters (PCA)")
        plt.tight_layout()
        st.pyplot(fig, transparent=True)
        plt.close()
    except Exception:
        pass

    st.markdown(
        '<div class="footer">Voyage · A data-driven travel companion</div>',
        unsafe_allow_html=True,
    )