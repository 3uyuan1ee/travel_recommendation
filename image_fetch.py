"""
image_fetch.py — Pure image resolution logic (no Streamlit).

Used by both app.py (at request time) and prewarm_images.py
(for offline batch prefetch).

Fallback chain for every location:
    1. Curated overrides (instant, no network)
    2. Wikipedia page image (via MediaWiki API)
    2b. Local-language Wikipedia (de, ja, ru, etc.)
    2c. Wikidata cross-language lookup
    3. Wikimedia Commons file search
    4. Unsplash (optional, free tier API key)
    5. Pexels     (optional, free tier API key)

Results are cached in cache/images.json (thread-safe). Negative
lookups (no image found) are cached with a timestamp and retried
after NEG_CACHE_DAYS days, so the cold start isn't re-run every time.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from functools import lru_cache
from pathlib import Path

import requests

# ─────────────────────────────────────────────────────────────────
# Optional API keys (both free to sign up for)
# ─────────────────────────────────────────────────────────────────
UNSPLASH_ACCESS_KEY = os.environ.get("UNSPLASH_ACCESS_KEY", "").strip()
PEXELS_API_KEY = os.environ.get("PEXELS_API_KEY", "").strip()

# ─────────────────────────────────────────────────────────────────
# Cache configuration
# ─────────────────────────────────────────────────────────────────
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)
IMG_CACHE_PATH = CACHE_DIR / "images.json"

# How long before we retry locations that failed to find an image
NEG_CACHE_DAYS = 7
NEG_CACHE_SECONDS = NEG_CACHE_DAYS * 86400

REQ_HEADERS = {
    "User-Agent": (
        "VoyageTravelRecommender/5.0 "
        "(educational student project; tourism recommender)"
    )
}

_cache_lock = threading.Lock()
_module_cache: dict = {}
_cache_loaded = False


# ─────────────────────────────────────────────────────────────────
# HTTP session (connection pooling — big win when fetching lots)
# ─────────────────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def _get_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(REQ_HEADERS)
    adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


# ─────────────────────────────────────────────────────────────────
# Cache load / save
# ─────────────────────────────────────────────────────────────────
def _purge_bad_entries(cache: dict) -> dict:
    """Drop entries whose image is a data: URI (placeholder)."""
    cleaned = {}
    for k, v in cache.items():
        if not isinstance(v, dict):
            continue
        img = v.get("image") or ""
        if img and img.startswith("data:"):
            continue
        cleaned[k] = v
    return cleaned


def _load_disk_cache() -> dict:
    if IMG_CACHE_PATH.exists():
        try:
            raw = json.loads(IMG_CACHE_PATH.read_text(encoding="utf-8"))
            return _purge_bad_entries(raw)
        except Exception:
            return {}
    return {}


def _save_disk_cache_unlocked(cache: dict) -> None:
    try:
        IMG_CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
    except Exception:
        pass


def init_cache() -> None:
    global _module_cache, _cache_loaded
    with _cache_lock:
        if not _cache_loaded:
            _module_cache = _load_disk_cache()
            _cache_loaded = True


def clear_cache() -> None:
    global _module_cache, _cache_loaded
    with _cache_lock:
        _module_cache = {}
        _cache_loaded = True
        try:
            if IMG_CACHE_PATH.exists():
                IMG_CACHE_PATH.unlink()
        except Exception:
            pass


def cache_stats() -> dict:
    """Summary of what's in the cache — used by prewarm script."""
    init_cache()
    with _cache_lock:
        total = len(_module_cache)
        with_image = sum(1 for v in _module_cache.values() if v.get("image"))
        by_source = {}
        for v in _module_cache.values():
            s = v.get("source") or "—"
            by_source[s] = by_source.get(s, 0) + 1
        return {
            "total_entries": total,
            "with_image": with_image,
            "without_image": total - with_image,
            "by_source": by_source,
        }


# ─────────────────────────────────────────────────────────────────
# Location name normalisation
# ─────────────────────────────────────────────────────────────────
_PAREN_RE = re.compile(r"\s*\([^)]*\)")

# Location-typed suffixes — cheap cleanup
_TYPE_SUFFIXES = (
    "section", "area", "region", "zone",
    "reserve", "sanctuary", "complex",
)
_TYPE_RE = re.compile(
    r"\s+(" + "|".join(_TYPE_SUFFIXES) + r")$", re.IGNORECASE
)

# Activity-typed suffixes — the ones causing your placeholders.
# Ordered longest-first so multi-word variants match before single words.
_ACTIVITY_SUFFIXES = (
    "rock climbing", "scuba diving", "cave diving", "plank walk",
    "wildlife tour", "glacier tour", "canoe trip", "jungle safari",
    "desert safari", "desert trek", "felucca cruise", "atv adventure",
    "zipline adventure", "muay thai experience",
    # single word — order matters (longer forms have been matched above)
    "trekking", "trek", "hiking", "hike", "climbing", "climb",
    "walking", "walk", "diving", "dive", "surfing", "skiing",
    "kayaking", "snorkeling", "tour", "cruise", "safari", "trail",
    "ride", "adventure", "experience", "expedition", "excursion",
    "visit", "toboggan",
)

# Geographic / descriptive suffixes — stripped after activity suffixes.
# Ordered longest-first so multi-word variants match before single words.
_GEO_SUFFIXES = (
    # two-word patterns first
    "national park", "historic centre", "old town", "city centre",
    "thermal pools", "historic city", "art island",
    # single word
    "beach", "bay", "island", "islands", "park", "district", "town",
    "centre", "centre", "street", "market", "square", "cathedral",
    "memorial", "forest", "village", "temple", "mosque", "church",
    "palace", "castle", "fortress", "monastery", "ruins", "museum",
    "gallery", "aquarium", "theatre", "theater", "garden", "lake",
    "river", "waterfall", "gorge", "valley", "mountain", "ridge",
    "cliffs", "peninsula", "harbour", "harbor", "port", "resort",
    "promenade", "pier", "quay", "boardwalk", "corniche",
)

# Country → ISO 639-1 language code for multi-language Wikipedia queries.
COUNTRY_LANG_MAP: dict[str, str] = {
    "china": "zh",
    "india": "hi",
    "usa": "en",
    "japan": "ja",
    "france": "fr",
    "italy": "it",
    "uk": "en",
    "spain": "es",
    "germany": "de",
    "russia": "ru",
    "brazil": "pt",
    "australia": "en",
    "thailand": "th",
    "south korea": "ko",
    "vietnam": "vi",
    "indonesia": "id",
    "greece": "el",
    "turkey": "tr",
    "egypt": "ar",
    "netherlands": "nl",
    "philippines": "en",
    "malaysia": "ms",
    "singapore": "en",
    "canada": "en",
    "peru": "es",
    "cambodia": "km",
    "jordan": "ar",
    "nepal": "ne",
    "morocco": "ar",
    "mexico": "es",
    "argentina": "es",
    "colombia": "es",
    "portugal": "pt",
    "croatia": "hr",
    "czech republic": "cs",
    "hungary": "hu",
    "poland": "pl",
    "sweden": "sv",
    "norway": "no",
    "denmark": "da",
    "finland": "fi",
    "austria": "de",
    "switzerland": "de",
    "belgium": "nl",
    "ireland": "en",
    "new zealand": "en",
    "south africa": "en",
    "israel": "he",
    "iceland": "is",
}


def normalize(name: str) -> str:
    """Cheap cleanup — used for display-quality lookup."""
    if not name:
        return ""
    name = _PAREN_RE.sub("", name)
    name = _TYPE_RE.sub("", name)
    return name.strip()


def base_name(name: str) -> str:
    """
    Aggressive cleanup — strips activity suffixes then geo suffixes.
    'Mount Huashan Plank Walk'       -> 'Mount Huashan'
    'Brighton Beach'                 -> 'Brighton'
    'Cairngorms National Park'       -> 'Cairngorms'
    'Nuremberg Old Town'             -> 'Nuremberg'
    """
    if not name:
        return ""
    s = normalize(name)
    # Phase 1: strip activity suffixes
    changed = True
    while changed and s:
        changed = False
        lower = s.lower()
        for suf in _ACTIVITY_SUFFIXES:
            if lower.endswith(" " + suf) or lower == suf:
                s = s[: -(len(suf) + 1)].strip() if lower != suf else ""
                changed = True
                break
    # Phase 2: strip geographic suffixes (with minimum-length guard)
    changed = True
    while changed and s:
        changed = False
        lower = s.lower()
        for suf in _GEO_SUFFIXES:
            if lower.endswith(" " + suf) or lower == suf:
                candidate = s[: -(len(suf) + 1)].strip() if lower != suf else ""
                if len(candidate) >= 4:
                    s = candidate
                    changed = True
                break
    return s.strip()


# ─────────────────────────────────────────────────────────────────
# Curated landmark images — bypass network for top-traffic locations.
# These URLs go directly to Wikimedia Commons (public domain / CC).
# Match is substring-based and case-insensitive.
# ─────────────────────────────────────────────────────────────────
LANDMARK_IMAGE_OVERRIDES: dict[str, str] = {
    # ── CHINA ──
    "great wall": "https://upload.wikimedia.org/wikipedia/commons/thumb/2/23/The_Great_Wall_of_China_at_Jinshanling-edit.jpg/1280px-The_Great_Wall_of_China_at_Jinshanling-edit.jpg",
    "badaling": "https://upload.wikimedia.org/wikipedia/commons/thumb/2/23/The_Great_Wall_of_China_at_Jinshanling-edit.jpg/1280px-The_Great_Wall_of_China_at_Jinshanling-edit.jpg",
    "mutianyu": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4a/The_Great_wall_-_by_Hao_Wei.jpg/1280px-The_Great_wall_-_by_Hao_Wei.jpg",
    "forbidden city": "https://cdn.britannica.com/03/198203-050-138BB1C3/entrance-Gate-of-Divine-Might-Beijing-Forbidden.jpg",
    "terracotta army": "https://www.chinaeducationaltours.com/media/image/2025-12/17659635619556.jpg",
    "west lake": "https://images.chinahighlights.com/allpicture/2015/05/86ca9d0f85624c5ebafbed0b_cut_800x500_117.jpg",
    "zhangjiajie": "https://static.dezeen.com/uploads/2016/08/zhangjiajie-grand-canyon-glass-bridge-haim-dotan_dezeen_2364_ss_1.jpg",
    "li river": "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c3/87318-Li-River.jpg/960px-87318-Li-River.jpg",
    "potala palace": "https://www.christravelblog.com/wp-content/uploads/2020/03/IMG_4452-china-tibet-potala-palace-lhasa-and-minor-temples-002.jpg",
    "mount huashan": "https://jetsetjansen.com/wp-content/uploads/2015/05/plank-walk-china-2.jpg",
    "huashan": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d9/Mount_Hua.jpg/1280px-Mount_Hua.jpg",
    "yangshuo": "https://www.climber.co.uk/images/Destinations/Henn-153-9890-Yangshuo-web.jpg",
    "longji rice terraces": "https://media.odynovotours.com/article/81000/longji-rice-terraces-6_78534.jpg",
    "longsheng": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b0/Longsheng_Rice_Terrace_2010.jpg/1280px-Longsheng_Rice_Terrace_2010.jpg",
    "tiger leaping gorge": "https://www.visityunnanchina.com/files/2022-02/Tiger_Leaping_Gorge_02.jpg",
    "yading": "https://www.sichuantravelguide.com/assets/images/destinations/daocheng/yading-park-121.jpg",
    "mount siguniang": "https://upload.wikimedia.org/wikipedia/commons/e/ed/Mount_Siguniang_2.jpg",
    "mount tai": "https://subsites.chinadaily.com.cn/shandong/taian/img/attachement/jpg/site1/20210512/286ed488c89622057a5e01.jpg",
    "mount emei": "https://news.cgtn.com/news/3d3d674d79516a4e32457a6333566d54/img/2f3c6a62440a4c68bf0f1bcb29412d34/2f3c6a62440a4c68bf0f1bcb29412d34.jpg",
    "mount kailash": "https://windhorsetour.com/wp-content/smush-webp/2020-04/pilgrims-to-mt-Kailash.png.webp",
    "changbai mountain": "https://www.chinaexploration.com/uploads/allimg/160225/12-160225103U9.jpg",
    "shanghai museum": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcQZ60lB1yz57Gx9EMm_v4l0yV4sxISWn4ue2A&s",
    "shanghai bund": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcTNHnHpyS_KHjivrTjXZdUFpNJhBam3oUOhxA&s",
    "hong kong": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcRlFhlIHF4QwA2K7i7SMTe5SYtbABet3uymEA&s",
    "national museum of china": "https://www.beijingwalking.com/wp-content/uploads/2024/01/National-museum-of-China.jpg",
    "798 art": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcSqMVbjF-z3QzspV_PMTpFU8N9IVMC82hA66A&s",
    "summer palace": "https://media.odynovotours.com/article/69000/summer-palace-5_67772.jpg",
    "temple of heaven": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcTRZkLtgLLrqS70nrFUg6mduUdAp5vB4E-HKw&s",
    "tiananmen": "https://upload.wikimedia.org/wikipedia/commons/thumb/f/fe/Tiananmen_Square_Panorama.jpg/1280px-Tiananmen_Square_Panorama.jpg",
    "ming tombs": "https://chinaexplorertour.com/wp-content/uploads/2025/09/733005478e3b4728b6890f6f626d34a5.jpg",
    "lama temple": "https://upload.wikimedia.org/wikipedia/commons/thumb/8/88/Lama_Temple_Beijing_2017.jpg/1280px-Lama_Temple_Beijing_2017.jpg",
    "nanjing road shanghai": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcQk47DfmIgmCLpdbXYYCwDc0aPKF--TkYMANA&s",
    "the bund": "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5b/Shanghai_-_Skyline_am_Abend_-_2014.jpg/1280px-Shanghai_-_Skyline_am_Abend_-_2014.jpg",
    "yu garden": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a1/YuyuanGarden.jpg/1280px-YuyuanGarden.jpg",
    "giant panda": "https://upload.wikimedia.org/wikipedia/commons/thumb/0/0f/Grosser_Panda.JPG/1280px-Grosser_Panda.JPG",
    "chengdu research base": "https://upload.wikimedia.org/wikipedia/commons/thumb/0/0f/Grosser_Panda.JPG/1280px-Grosser_Panda.JPG",
    "jiuzhaigou": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcRR3KT2fP1q47qHx0Q60VpjRZWzUt6QAQKxHQ&s",
    "huangshan": "https://www.huangshantourguide.com/public/upload/photo/sunrise-in-yellow-mountain/img_6_d20160419173309.jpg",
    "yellow mountain": "https://www.huangshantourguide.com/public/upload/photo/sunrise-in-yellow-mountain/img_6_d20160419173309.jpg",
    "lijiang": "https://www.yunnanexploration.com/wp-content/uploads/lijiang-dayan-old-town-28.png",
    "victoria peak": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4b/Hong_Kong_Skyline_Restitch_-_Dec_2007.jpg/1280px-Hong_Kong_Skyline_Restitch_-_Dec_2007.jpg",
    "suzhou museum": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcT6FXMZiezAwEtBv8jvb6qCzO3h6scf69bW5g&s",
    "mogao caves": "https://www.chinadailyhk.com/upload/main/image/2025/04/29/2ddea5debee31033f16647f338fe3961.jpg",
    "wulingyuan": "https://upload.wikimedia.org/wikipedia/commons/thumb/7/77/1_tianzishan_wulingyuan_zhangjiajie_2012.jpg/960px-1_tianzishan_wulingyuan_zhangjiajie_2012.jpg",
    "mount everest base camp china": "https://www.thechinaguide.com/uploads/edt/2/369ea96d28-mount-everest-north-base-camp.jpg",
    "kanas lake": "https://govt.chinadaily.com.cn/images/202604/01/69ccc5f0498e2316535c6b5c.jpeg",
    "zhangye danxia": "https://s3.amazonaws.com/www.explorersweb.com/wp-content/uploads/2021/02/23234228/7BDF3777-03F8-4CEC-BB4E-7B6EF92CBD99-1.jpeg",
    "pingyao ancient": "https://govt.chinadaily.com.cn/images/202202/21/62132dfd498e6a12d118af63.jpeg",
    "tianjin ancient": "https://govt.chinadaily.com.cn/images/201906/12/5d00c2e1498e079efefec83a.png",
    "chongqing jiefangbei": "https://www.chinaxiantour.com/media/2024/07/jiefangbei-night-view-head.webp",
    "chengdu jinli street": "https://www.easytourchina.com/images/Photo/jinli-old-street/p523_d20160303103619.jpg",
    "xi'an muslim quarter": "https://live.staticflickr.com/65535/48634139143_182c1d4d96_b.jpg",
    "guangzhou zhujiang new town": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcRe1TBeaRUG0CbIyvMdiYzDj5uEV-gz1Vo3gw&s",
    "wangfujing street": "https://thumbs.dreamstime.com/b/beijing-china-jan-wangfujing-shopping-street-dongcheng-district-middle-ming-dynasty-s-als-also-one-188233852.jpg?w=992",
    "shenzhen futian cbd": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcQZxBl9m8Es-eWiGQnVP2v4ZaZSzE6mBgtgaA&s",
    "sanya dadonghai": "https://www.chinadiscovery.com/assets/images/sanya/bays/dadonghai-bay/dadonghai-beach-768.jpg",
    "qingdao beach": "https://pagodaprojects.com/wp-content/uploads/no1bathing.jpg",
    "dalian tiger": "https://www.china-tour.cn/images/Dalian/Dalian.jpg",
    "weihai international beach": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcSFjEw43UywfUULNywo-VJUaGzv-gyqO4YEmg&s",
    "hailing island": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcTqxIIZI5DTc06Mi7U7tTvC7teixWEnHlbI-w&s",
    "shenzhen dameisha": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcRlKveyvK3brdNaMWztgnJqrsqO3bNtSqnrcQ&s",
    "beidaihe beach": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcQu_ZG3CCrlxJbnpu7H5t4ibJK3eQcog4cxjw&s",
    "sanya yalong bay": "https://www.westchinago.com/wp-content/uploads/2025/01/yalongbay-20250104i5.jpg",
    "xiamen gulangyu beach": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcR7cBpun-FvbGcoCakh_eAfJ8YHnYt1QcV00g&s",
    "xi'an city wall": "https://wildgreatwall.com/wp-content/uploads/2024/01/xian-city-wall-1.jpg",
    "confucius temple qufu": "https://www.chinadiscovery.com/assets/images/qufu/guide/qufu-confucius-temple.jpg",
    "shaolin temple": "https://www.shaolinacademy.net/wp-content/uploads/2023/10/shaolin-temple.jpeg",

    # ── INDIA ──
    "taj mahal": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/bd/Taj_Mahal%2C_Agra%2C_India_edit3.jpg/1280px-Taj_Mahal%2C_Agra%2C_India_edit3.jpg",
    "amber fort": "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7d/Amber_Fort_Rajasthan_India.jpg/1280px-Amber_Fort_Rajasthan_India.jpg",
    "hawa mahal": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a9/Hawa_Mahal_Jaipur.jpg/800px-Hawa_Mahal_Jaipur.jpg",
    "kerala backwaters": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b9/Kerala_backwaters.jpg/1280px-Kerala_backwaters.jpg",
    "ellora caves": "https://upload.wikimedia.org/wikipedia/commons/thumb/2/21/Kailasa_temple%2C_Ellora_caves_Maharashtra%2C_India.jpg/1280px-Kailasa_temple%2C_Ellora_caves_Maharashtra%2C_India.jpg",
    "golden temple": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b5/Golden_temple_amritsar_2007.jpg/1280px-Golden_temple_amritsar_2007.jpg",
    "harmandir sahib": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b5/Golden_temple_amritsar_2007.jpg/1280px-Golden_temple_amritsar_2007.jpg",
    "meenakshi temple": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/13/Madurai_Meenakshi_Temple_Gopurams.jpg/1280px-Madurai_Meenakshi_Temple_Gopurams.jpg",
    "connaught place": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d2/Connaught_Place%2C_New_Delhi.jpg/1280px-Connaught_Place%2C_New_Delhi.jpg",

    # ── USA ──
    "central park": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/18/Central_Park_New_York_City_New_York_19_-_May_2018.jpg/1280px-Central_Park_New_York_City_New_York_19_-_May_2018.jpg",
    "grand canyon": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/aa/2006-01-08_Video_over_the_Grand_Canyon.jpg/1280px-2006-01-08_Video_over_the_Grand_Canyon.jpg",
    "statue of liberty": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a1/Statue_of_Liberty_7.jpg/800px-Statue_of_Liberty_7.jpg",
    "yellowstone": "https://upload.wikimedia.org/wikipedia/commons/thumb/8/89/Yellowstone_np_grand_prismatic_spr.jpg/1280px-Yellowstone_np_grand_prismatic_spr.jpg",
    "yosemite": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/13/Tunnel_View%2C_Yosemite_Valley%2C_Yosemite_NP_-_Diliff.jpg/1280px-Tunnel_View%2C_Yosemite_Valley%2C_Yosemite_NP_-_Diliff.jpg",
    "niagara falls": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/af/Niagara_falls_1.jpg/1280px-Niagara_falls_1.jpg",
    "times square": "https://upload.wikimedia.org/wikipedia/commons/thumb/2/2d/1_times_square_night_2013.jpg/1280px-1_times_square_night_2013.jpg",
    "golden gate bridge": "https://upload.wikimedia.org/wikipedia/commons/thumb/0/0c/GoldenGateBridge-001.jpg/1280px-GoldenGateBridge-001.jpg",
    "las vegas strip": "https://upload.wikimedia.org/wikipedia/commons/thumb/2/2c/Las_Vegas_Strip_at_night%2C_2012.jpg/1280px-Las_Vegas_Strip_at_night%2C_2012.jpg",
    "kenai fjords": "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6e/Aialik_Glacier_in_Kenai_Fjords_NP.jpg/1280px-Aialik_Glacier_in_Kenai_Fjords_NP.jpg",


    # ── JAPAN ──
    "mount fuji": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1b/080103_hakkai_fuji.jpg/1280px-080103_hakkai_fuji.jpg",
    "fushimi inari": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/18/Fushimi_Inari_Taisha1.jpg/800px-Fushimi_Inari_Taisha1.jpg",
    "arashiyama bamboo": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e7/Arashiyama_Bamboo_Grove_in_Kyoto%2C_Japan.jpg/800px-Arashiyama_Bamboo_Grove_in_Kyoto%2C_Japan.jpg",
    "hiroshima peace memorial": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/af/Genbaku_Dome_Hiroshima.jpg/1280px-Genbaku_Dome_Hiroshima.jpg",
    "todai-ji": "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6d/T%C5%8Ddai-ji_Nandaimon_gate.jpg/1280px-T%C5%8Ddai-ji_Nandaimon_gate.jpg",
    "senso-ji": "https://upload.wikimedia.org/wikipedia/commons/thumb/6/60/Senso-ji%2C_Taito_Tokyo%2C_August_2024.jpg/1280px-Senso-ji%2C_Taito_Tokyo%2C_August_2024.jpg",
    "shibuya crossing": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ee/Shibuya_Crossing_Tokyo_Japan.jpg/1280px-Shibuya_Crossing_Tokyo_Japan.jpg",
    "yokohama minato mirai": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4c/Minato_Mirai_21%2C_Yokohama%2C_2016.jpg/1280px-Minato_Mirai_21%2C_Yokohama%2C_2016.jpg",
    "kamikochi": "https://upload.wikimedia.org/wikipedia/commons/thumb/2/20/Kamikochi_Kappabashi.jpg/1280px-Kamikochi_Kappabashi.jpg",

    # ── FRANCE ──
    "eiffel tower": "https://upload.wikimedia.org/wikipedia/commons/thumb/8/85/Tour_Eiffel_Wikimedia_Commons_%28cropped%29.jpg/800px-Tour_Eiffel_Wikimedia_Commons_%28cropped%29.jpg",
    "mont saint-michel": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/be/Mont_Saint_Michel_3%2C_Brittany%2C_France_-_July_2011.jpg/1280px-Mont_Saint_Michel_3%2C_Brittany%2C_France_-_July_2011.jpg",
    "palace of versailles": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4b/Chateau_Versailles_Galerie_des_Glaces.jpg/1280px-Chateau_Versailles_Galerie_des_Glaces.jpg",
    "notre-dame": "https://upload.wikimedia.org/wikipedia/commons/thumb/8/85/Notre-Dame_de_Paris%2C_4_October_2017.jpg/1280px-Notre-Dame_de_Paris%2C_4_October_2017.jpg",
    "champs-élysées": "https://upload.wikimedia.org/wikipedia/commons/thumb/2/22/Champs_Elysees_Paris_Wikimedia_Commons.jpg/1280px-Champs_Elysees_Paris_Wikimedia_Commons.jpg",
    "mont ventoux": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e5/Mont_Ventoux_from_mirabel-aux-baronnies.jpg/1280px-Mont_Ventoux_from_mirabel-aux-baronnies.jpg",
    "fontainebleau": "https://upload.wikimedia.org/wikipedia/commons/thumb/9/91/Ch%C3%A2teau_de_Fontainebleau_-_panoramio_%288%29.jpg/1280px-Ch%C3%A2teau_de_Fontainebleau_-_panoramio_%288%29.jpg",

    # ── ITALY ──
    "colosseum": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/de/Colosseo_2020.jpg/1280px-Colosseo_2020.jpg",
    "venice canals": "https://upload.wikimedia.org/wikipedia/commons/thumb/c/cb/Grand_Canal_from_Ponte_di_Rialto%2C_Venice_-_September_2017.jpg/1280px-Grand_Canal_from_Ponte_di_Rialto%2C_Venice_-_September_2017.jpg",
    "leaning tower of pisa": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/14/Leaning_tower_of_pisa_2.jpg/800px-Leaning_tower_of_pisa_2.jpg",
    "amalfi coast": "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6e/Amalfi_Coast_from_Valle_delle_Ferriere_trail.jpg/1280px-Amalfi_Coast_from_Valle_delle_Ferriere_trail.jpg",
    "cinque terre": "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5a/Vernazza_Cinque_Terre.jpg/1280px-Vernazza_Cinque_Terre.jpg",
    "lake garda": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1b/Lago_di_Garda_Sirmione_panorama.jpg/1280px-Lago_di_Garda_Sirmione_panorama.jpg",
    "st. mark's square": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/34/Piazza_San_Marco_with_the_Basilica_-_Venice_-_2016.jpg/1280px-Piazza_San_Marco_with_the_Basilica_-_Venice_-_2016.jpg",
    "florence historic": "https://upload.wikimedia.org/wikipedia/commons/thumb/0/09/Cityscape_of_Florence.jpg/1280px-Cityscape_of_Florence.jpg",

    # ── UK ──
    "stonehenge": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3c/Stonehenge2007_07_30.jpg/1280px-Stonehenge2007_07_30.jpg",
    "tower of london": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b5/Tower_of_London%2C_St_Thomas%27s_Tower_and_Traitors_Gate.jpg/1280px-Tower_of_London%2C_St_Thomas%27s_Tower_and_Traitors_Gate.jpg",
    "edinburgh castle": "https://upload.wikimedia.org/wikipedia/commons/thumb/f/fc/Edinburgh_Castle_from_the_North.jpg/1280px-Edinburgh_Castle_from_the_North.jpg",
    "oxford street": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/bc/Oxford_Street_December_2006.jpeg/1280px-Oxford_Street_December_2006.jpeg",
    "ben nevis": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e5/Ben_Nevis_2%2C_Scotland%2C_April_2006.jpg/1280px-Ben_Nevis_2%2C_Scotland%2C_April_2006.jpg",
    "snowdon": "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5c/Snowdon_from_Llyn_Llydaw.jpg/1280px-Snowdon_from_Llyn_Llydaw.jpg",
    "scottish highlands": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a5/Eilean_Donan_castle_-_95mm.jpg/1280px-Eilean_Donan_castle_-_95mm.jpg",

    # ── SPAIN ──
    "sagrada familia": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/be/Sagrada_Familia_01.jpg/800px-Sagrada_Familia_01.jpg",
    "alhambra": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/44/Alhambra_evening_panorama_Mirador_San_Nicolas_sRGB-1.jpg/1280px-Alhambra_evening_panorama_Mirador_San_Nicolas_sRGB-1.jpg",
    "las ramblas": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b1/Barcelona_La_Rambla_Mirador_de_Colom.jpg/1280px-Barcelona_La_Rambla_Mirador_de_Colom.jpg",
    "puerta del sol": "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c9/Real_Casa_de_Correos_%28Madrid%29_04.jpg/1280px-Real_Casa_de_Correos_%28Madrid%29_04.jpg",
    "picos de europa": "https://upload.wikimedia.org/wikipedia/commons/thumb/0/03/Picos_de_Europa_from_Fuente_D%C3%A9.jpg/1280px-Picos_de_Europa_from_Fuente_D%C3%A9.jpg",
    "caminito del rey": "https://upload.wikimedia.org/wikipedia/commons/thumb/6/68/Camino_del_Rey_-_panoramio.jpg/1280px-Camino_del_Rey_-_panoramio.jpg",

    # ── GREECE ──
    "acropolis": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/da/The_Parthenon_in_Athens.jpg/1280px-The_Parthenon_in_Athens.jpg",
    "santorini": "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8c/Santorini_Sunset_from_Oia_Castle_2012.jpg/1280px-Santorini_Sunset_from_Oia_Castle_2012.jpg",
    "mount olympus": "https://upload.wikimedia.org/wikipedia/commons/thumb/9/91/Mount-Olympus-from-Litochoro.jpg/1280px-Mount-Olympus-from-Litochoro.jpg",
    "plaka athens": "https://upload.wikimedia.org/wikipedia/commons/thumb/0/0b/Plaka_streets%2C_Athens_%28cropped%29.jpg/1280px-Plaka_streets%2C_Athens_%28cropped%29.jpg",
    "monastiraki": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e0/Monastiraki_square_Athens%2C_Oct_2022.jpg/1280px-Monastiraki_square_Athens%2C_Oct_2022.jpg",

    # ── EGYPT ──
    "pyramids of giza": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e3/Kheops-Pyramid.jpg/1280px-Kheops-Pyramid.jpg",
    "great pyramid of giza": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e3/Kheops-Pyramid.jpg/1280px-Kheops-Pyramid.jpg",
    "sphinx": "https://upload.wikimedia.org/wikipedia/commons/thumb/0/04/Great_Sphinx_of_Giza_-_20080716a.jpg/1280px-Great_Sphinx_of_Giza_-_20080716a.jpg",
    "valley of the kings": "https://upload.wikimedia.org/wikipedia/commons/thumb/9/97/Valley_of_the_Kings%2C_Luxor%2C_Egypt.jpg/1280px-Valley_of_the_Kings%2C_Luxor%2C_Egypt.jpg",
    "khan el-khalili": "https://upload.wikimedia.org/wikipedia/commons/thumb/5/5d/Khan_el-Khalili%2C_Cairo_7.jpg/1280px-Khan_el-Khalili%2C_Cairo_7.jpg",
    "nile": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b5/Feluccas_on_the_Nile_at_Aswan.jpg/1280px-Feluccas_on_the_Nile_at_Aswan.jpg",
    "sahara": "https://upload.wikimedia.org/wikipedia/commons/thumb/0/0b/Erg_Chigaga%2C_Morocco_%2820091902%29.jpg/1280px-Erg_Chigaga%2C_Morocco_%2820091902%29.jpg",

    # ── BRAZIL ──
    "christ the redeemer": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4f/Christ_the_Redeemer_-_Cristo_Redentor.jpg/800px-Christ_the_Redeemer_-_Cristo_Redentor.jpg",
    "iguazu": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/bd/Cataratas_do_Igua%C3%A7u_-_Iguazu_Falls.jpg/1280px-Cataratas_do_Igua%C3%A7u_-_Iguazu_Falls.jpg",
    "amazon rainforest": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/48/Amazon_rainforest.jpg/1280px-Amazon_rainforest.jpg",
    "copacabana": "https://upload.wikimedia.org/wikipedia/commons/thumb/6/67/Copacabana_Beach_Rio_de_Janeiro_Brazil_Panorama.jpg/1280px-Copacabana_Beach_Rio_de_Janeiro_Brazil_Panorama.jpg",
    "avenida paulista": "https://upload.wikimedia.org/wikipedia/commons/thumb/6/64/Av._Paulista.jpg/1280px-Av._Paulista.jpg",
    "ibirapuera": "https://upload.wikimedia.org/wikipedia/commons/thumb/c/cb/Ibirapuera_Park_S%C3%A3o_Paulo.jpg/1280px-Ibirapuera_Park_S%C3%A3o_Paulo.jpg",

    # ── AUSTRALIA ──
    "sydney opera house": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/40/Sydney_Opera_House_Exterior.jpg/1280px-Sydney_Opera_House_Exterior.jpg",
    "uluru": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcQzGOdW4Dd1TocoNF_xCFLUgVzfpUfD3elYXA&s",
    "great barrier reef": "https://schmidtocean.org/wp-content/uploads/GBR_lockthegate.jpg",
    "sydney harbour bridge": "https://bluemountainstours.com.au/wp-content/uploads/2025/10/Gallery-03.jpg",
    "darling harbour": "https://upload.wikimedia.org/wikipedia/commons/thumb/9/96/Darling_Harbour_at_Night_Panorama_Sydney_%284404844741%29.jpg/1280px-Darling_Harbour_at_Night_Panorama_Sydney_%284404844741%29.jpg",
    "queen victoria building": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a0/QVB_Sydney_08.jpg/1280px-QVB_Sydney_08.jpg",
    "kangaroo island": "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcS4Z2_yxPv3F-cB9Z3wPNT9NZwiWz-QLyBd1A&s",
    "whitsundays": "https://cdn.sailing-whitsundays.com/web/images/articles/124/milady_sep23_bb_900x600_6.jpg",
    "freycinet national park": "https://image-tc.galaxy.tf/wijpeg-164g0su4ebgd7kwbgpiyth75m/offer1-1.jpg?width=1920",
    "cairns": "https://assets.atdw-online.com.au/images/fd055befa455cbedf028240c092d93e3.jpeg?w=1200",
    "great ocean road": "https://www.vacationstravel.com/wp-content/uploads/2025/04/AdobeStock_267498806.jpg",
    "margaret river": "https://media.margaretriver.com/wp-content/uploads/2020/08/Big-Wave-Surfing-Mick-Corbett-3-creidt-Andrew-Semark-Photography.jpg",
    "blue mountains": "https://cdn.getyourguide.com/img/tour/172a98ee920deb9fd0a0fc2062e8a74d90cb6b9f90375a9aa30699645cb44d19.jpg/99.jpg",

    # ── PERU ──
    "machu picchu": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/eb/Machu_Picchu%2C_Peru.jpg/1280px-Machu_Picchu%2C_Peru.jpg",

    # ── CAMBODIA ──
    "angkor wat": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/be/Angkor_Wat%2C_Angkor%2C_Cambodia.jpg/1280px-Angkor_Wat%2C_Angkor%2C_Cambodia.jpg",

    # ── JORDAN ──
    "petra": "https://upload.wikimedia.org/wikipedia/commons/thumb/0/00/Petra_Jordan_BW_21.JPG/1280px-Petra_Jordan_BW_21.JPG",

    # ── TURKEY ──
    "hagia sophia": "https://upload.wikimedia.org/wikipedia/commons/thumb/2/22/Hagia_Sophia_Mars_2013.jpg/1280px-Hagia_Sophia_Mars_2013.jpg",
    "cappadocia": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/45/Cappadocia_Balloon_flight_06.jpg/1280px-Cappadocia_Balloon_flight_06.jpg",
    "istiklal": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/36/Istiklal_Avenue_Istanbul_Turkey.jpg/1280px-Istiklal_Avenue_Istanbul_Turkey.jpg",
    "grand bazaar": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ec/Interior_of_the_Grand_Bazaar_%28Kapal%C4%B1%C3%A7ar%C5%9F%C4%B1%29_in_Istanbul.jpg/1280px-Interior_of_the_Grand_Bazaar_%28Kapal%C4%B1%C3%A7ar%C5%9F%C4%B1%29_in_Istanbul.jpg",
    "taksim": "https://upload.wikimedia.org/wikipedia/commons/thumb/c/c8/Taksim_square.jpg/1280px-Taksim_square.jpg",
    "lycian way": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d9/Kaputas_Beach_-_Likya_Yolu.jpg/1280px-Kaputas_Beach_-_Likya_Yolu.jpg",

    # ── UAE (not in your dataset) ──

    # ── THAILAND ──
    "wat phra kaew": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/39/Wat_Phra_Kaew_in_Bangkok.jpg/1280px-Wat_Phra_Kaew_in_Bangkok.jpg",
    "phi phi": "https://upload.wikimedia.org/wikipedia/commons/thumb/9/98/Ko_Phi_Phi_Le_Island_2.jpg/1280px-Ko_Phi_Phi_Le_Island_2.jpg",
    "siam paragon": "https://upload.wikimedia.org/wikipedia/commons/thumb/9/95/Siam_Paragon_-_01.jpg/1280px-Siam_Paragon_-_01.jpg",
    "pattaya": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d9/Pattaya_beach_in_the_morning.jpg/1280px-Pattaya_beach_in_the_morning.jpg",
    "chatuchak": "https://upload.wikimedia.org/wikipedia/commons/thumb/f/f9/Chatuchak_Weekend_Market_0013.jpg/1280px-Chatuchak_Weekend_Market_0013.jpg",

    # ── INDONESIA ──
    "borobudur": "https://upload.wikimedia.org/wikipedia/commons/thumb/8/8c/Borobudur-Nothwest-view.jpg/1280px-Borobudur-Nothwest-view.jpg",
    "kuta beach": "https://upload.wikimedia.org/wikipedia/commons/thumb/5/54/Kuta_Beach_Bali_Sunset.jpg/1280px-Kuta_Beach_Bali_Sunset.jpg",

    # ── NEPAL (not in dataset but retained) ──

    # ── CANADA (not in dataset but retained) ──

    # ── GERMANY ──
    "alexanderplatz": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/bb/Berlin_Alexanderplatz_Fernsehturm.jpg/1280px-Berlin_Alexanderplatz_Fernsehturm.jpg",
    "zugspitze": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/40/Zugspitze_from_Eibsee.jpg/1280px-Zugspitze_from_Eibsee.jpg",
    "berchtesgaden": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dc/Koenigssee_Panorama.jpg/1280px-Koenigssee_Panorama.jpg",

    # ── NETHERLANDS ──
    "dam square": "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7e/DamAmsterdamNight.jpg/1280px-DamAmsterdamNight.jpg",

    # ── MALAYSIA ──
    "bukit bintang": "https://upload.wikimedia.org/wikipedia/commons/thumb/c/cc/Bukit_Bintang_Kuala_Lumpur_Malaysia.jpg/1280px-Bukit_Bintang_Kuala_Lumpur_Malaysia.jpg",

    # ── SINGAPORE ──
    "merlion": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e6/Merlion_Park_Singapore.jpg/1280px-Merlion_Park_Singapore.jpg",
    "orchard road": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a9/Orchard_Road_Singapore.jpg/1280px-Orchard_Road_Singapore.jpg",

    # ── SOUTH KOREA ──
    "myeongdong": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/df/Night_Scene_of_Myeongdong_Shopping_Street.jpg/1280px-Night_Scene_of_Myeongdong_Shopping_Street.jpg",
    "gangnam": "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7a/Gangnam_subway_station_exit_10.jpg/1280px-Gangnam_subway_station_exit_10.jpg",
    "hongdae": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/18/Hongdae_area.jpg/1280px-Hongdae_area.jpg",
    "jeju": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e6/Jeju_island_coastline.jpg/1280px-Jeju_island_coastline.jpg",

    # ── VIETNAM ──
    "ben thanh": "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7e/Ben_Thanh_Market%2C_Ho_Chi_Minh_City%2C_Vietnam.jpg/1280px-Ben_Thanh_Market%2C_Ho_Chi_Minh_City%2C_Vietnam.jpg",
    "ninh binh": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a6/Tam_Coc_-_panoramio_%289%29.jpg/1280px-Tam_Coc_-_panoramio_%289%29.jpg",

    # ── RUSSIA ──
    "gorky park": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b4/Gorky_Park_Moscow_summer_2014.jpg/1280px-Gorky_Park_Moscow_summer_2014.jpg",
    "arbat": "https://upload.wikimedia.org/wikipedia/commons/thumb/5/58/Arbat_Street_in_Moscow_%28summer%29.jpg/1280px-Arbat_Street_in_Moscow_%28summer%29.jpg",
    "tverskaya": "https://upload.wikimedia.org/wikipedia/commons/thumb/0/00/Tverskaya_Street_Moscow_2013.jpg/1280px-Tverskaya_Street_Moscow_2013.jpg",

    # ── PHILIPPINES ──
    "rizal park": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/32/Rizal_Park_aerial_view_2013.jpg/1280px-Rizal_Park_aerial_view_2013.jpg",
    "bonifacio global": "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ec/Bonifacio_Global_City_skyline_2019.jpg/1280px-Bonifacio_Global_City_skyline_2019.jpg",
    "bohol": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d3/Chocolate_Hills_overview.JPG/1280px-Chocolate_Hills_overview.JPG",
}


def _curated_image(location: str) -> str | None:
    """Look for a curated URL. Matches by exact key, then substring."""
    if not location:
        return None
    key_norm = normalize(location).lower().strip()
    key_base = base_name(location).lower().strip()
    key_raw = location.lower().strip()

    # Try exact first (fastest, most specific)
    for k in (key_raw, key_norm, key_base):
        if k and k in LANDMARK_IMAGE_OVERRIDES:
            return LANDMARK_IMAGE_OVERRIDES[k]

    # Then substring both ways
    for candidate in (key_raw, key_norm, key_base):
        if not candidate or len(candidate) < 4:
            continue
        for dict_key, url in LANDMARK_IMAGE_OVERRIDES.items():
            if dict_key in candidate or candidate in dict_key:
                return url
    return None


# ─────────────────────────────────────────────────────────────────
# Query builder — produces ordered list of search strings
# ─────────────────────────────────────────────────────────────────
def _build_queries(location: str, city: str, country: str) -> list[str]:
    """Return ordered list of progressively-broader queries to try."""
    raw = (location or "").strip()
    norm = normalize(location)
    base = base_name(location)
    city = (city or "").strip()
    country = (country or "").strip()

    candidates: list[str] = []
    for name in (norm, base, raw):
        if not name:
            continue
        candidates.append(name)
        if country:
            candidates.append(f"{name} {country}")
        if city and city.lower() != name.lower():
            candidates.append(f"{name} {city}")
    # Fallback: just the city
    if city and country:
        candidates.append(f"{city} {country}")

    # Dedupe, preserve order
    seen = set()
    out = []
    for q in candidates:
        q = q.strip()
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    return out


# ─────────────────────────────────────────────────────────────────
# Bad file tokens — filter out logos/flags/maps/diagrams
# ─────────────────────────────────────────────────────────────────
_BAD_FILE_TOKENS = (
    "_icon_", "_logo_", "_seal_", "_coat_of_arms_",
    "_flag_", "_map_of_", "_location_map_",
    "_emblem_", "_blason_", "_stamp_", "_locator_",
    "_diagram_", "_schema_",
)


# ─────────────────────────────────────────────────────────────────
# SOURCE: Wikipedia page images + intro extract
# ─────────────────────────────────────────────────────────────────
def _wiki_pageimage(queries: list[str]) -> dict | None:
    """Single-round MediaWiki query per candidate until we get a hit."""
    session = _get_session()
    for q in queries:
        try:
            r = session.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "format": "json",
                    "redirects": 1,
                    "prop": "pageimages|extracts|info",
                    "piprop": "original|thumbnail",
                    "pithumbsize": 1024,
                    "pilimit": 1,
                    "exintro": 1,
                    "explaintext": 1,
                    "exsentences": 2,
                    "inprop": "url",
                    "titles": q,
                },
                timeout=(2, 4),
            )
            if r.status_code != 200:
                continue
            pages = r.json().get("query", {}).get("pages", {})
            for p in pages.values():
                if p.get("missing") is not None:
                    continue
                img = ((p.get("original") or {}).get("source")
                       or (p.get("thumbnail") or {}).get("source"))
                if not img:
                    continue
                img_lower = img.lower()
                # Skip video/svg/sound and also filter out logos/flags/maps
                # which Wikipedia sometimes returns as the pageimage
                if img_lower.endswith((".ogv", ".webm", ".ogg", ".svg")):
                    continue
                if any(tok in img_lower for tok in _BAD_FILE_TOKENS):
                    continue
                return {
                    "image": img,
                    "extract": (p.get("extract") or "").strip(),
                    "url": p.get("fullurl", ""),
                }
        except Exception:
            continue
    return None


# ─────────────────────────────────────────────────────────────────
# SOURCE: Local-language Wikipedia page images
# ─────────────────────────────────────────────────────────────────
def _wiki_pageimage_lang(queries: list[str], lang: str = "en") -> dict | None:
    """MediaWiki query on a non-English Wikipedia subdomain."""
    if lang == "en":
        return None  # already handled by _wiki_pageimage
    session = _get_session()
    for q in queries:
        try:
            r = session.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "format": "json",
                    "redirects": 1,
                    "prop": "pageimages|extracts|info",
                    "piprop": "original|thumbnail",
                    "pithumbsize": 1024,
                    "pilimit": 1,
                    "exintro": 1,
                    "explaintext": 1,
                    "exsentences": 2,
                    "inprop": "url",
                    "titles": q,
                },
                timeout=(2, 4),
            )
            if r.status_code != 200:
                continue
            pages = r.json().get("query", {}).get("pages", {})
            for p in pages.values():
                if p.get("missing") is not None:
                    continue
                img = ((p.get("original") or {}).get("source")
                       or (p.get("thumbnail") or {}).get("source"))
                if not img:
                    continue
                img_lower = img.lower()
                if img_lower.endswith((".ogv", ".webm", ".ogg", ".svg")):
                    continue
                if any(tok in img_lower for tok in _BAD_FILE_TOKENS):
                    continue
                return {
                    "image": img,
                    "extract": (p.get("extract") or "").strip(),
                    "url": p.get("fullurl", ""),
                }
        except Exception:
            continue
    return None


# ─────────────────────────────────────────────────────────────────
# SOURCE: Cross-language lookup via Wikipedia langlinks
# ─────────────────────────────────────────────────────────────────
def _wikidata_crosslang(title: str, target_lang: str) -> dict | None:
    """
    Use Wikipedia langlinks to find the local-language page for an English
    title, then fetch the page image from that Wikipedia.
    Single API call via en.wikipedia langlinks property.
    """
    session = _get_session()
    try:
        r = session.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "format": "json",
                "redirects": 1,
                "prop": "langlinks|pageimages",
                "lllang": target_lang,
                "piprop": "original|thumbnail",
                "pithumbsize": 1024,
                "titles": title,
            },
            timeout=(2, 4),
        )
        if r.status_code != 200:
            return None
        data = r.json()
        pages = data.get("query", {}).get("pages", {})
        for p in pages.values():
            if p.get("missing") is not None:
                continue
            # Check if we already got an image from en.wikipedia
            img = ((p.get("original") or {}).get("source")
                   or (p.get("thumbnail") or {}).get("source"))
            if img:
                return {
                    "image": img,
                    "extract": "",
                    "url": p.get("fullurl", ""),
                }
            # Get the target language title
            langlinks = p.get("langlinks", [])
            if not langlinks:
                return None
            target_title = langlinks[0].get("*", "")
            if not target_title:
                return None
            # Fetch image from target-language Wikipedia
            return _wiki_pageimage_lang([target_title], lang=target_lang)
        return None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────
# SOURCE: Wikimedia Commons file search
# ─────────────────────────────────────────────────────────────────


def _commons_search(queries: list[str]) -> str | None:
    """Search Commons for a bitmap matching the location."""
    session = _get_session()
    for q in queries:
        try:
            r = session.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrsearch": f'filetype:bitmap "{q}"',
                    "gsrnamespace": 6,
                    "gsrlimit": 10,
                    "prop": "imageinfo",
                    "iiprop": "url|mime|size",
                    "iiurlwidth": 1024,
                },
                timeout=(2, 4),
            )
            if r.status_code != 200:
                continue
            pages = r.json().get("query", {}).get("pages", {})
            url = _pick_commons_image(pages)
            if url:
                return url
        except Exception:
            continue
    # Broader pass: unquoted search with just the first 2 queries
    for q in queries[:2]:
        try:
            r = session.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrsearch": f"filetype:bitmap {q}",
                    "gsrnamespace": 6,
                    "gsrlimit": 10,
                    "prop": "imageinfo",
                    "iiprop": "url|mime|size",
                    "iiurlwidth": 1024,
                },
                timeout=(2, 4),
            )
            if r.status_code != 200:
                continue
            pages = r.json().get("query", {}).get("pages", {})
            url = _pick_commons_image(pages)
            if url:
                return url
        except Exception:
            continue
    return None


def _pick_commons_image(pages: dict) -> str | None:
    """Pick the best image from a set of Commons search results."""
    ordered = sorted(pages.values(), key=lambda p: p.get("index", 999))
    for p in ordered:
        title = (p.get("title") or "").lower()
        if any(tok in title for tok in _BAD_FILE_TOKENS):
            continue
        info_list = p.get("imageinfo") or []
        if not info_list:
            continue
        info = info_list[0]
        if info.get("mime") not in ("image/jpeg", "image/png"):
            continue
        if info.get("width", 0) < 400:
            continue
        url = info.get("thumburl") or info.get("url")
        if url:
            return url
    return None


# ─────────────────────────────────────────────────────────────────
# SOURCE: Unsplash (optional)
# ─────────────────────────────────────────────────────────────────
def _unsplash(queries: list[str]) -> str | None:
    if not UNSPLASH_ACCESS_KEY:
        return None
    session = _get_session()
    for q in queries[:2]:  # Unsplash has strict rate limits, try fewer
        try:
            r = session.get(
                "https://api.unsplash.com/search/photos",
                params={"query": q, "per_page": 3,
                        "orientation": "landscape",
                        "content_filter": "high"},
                headers={"Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}"},
                timeout=(2, 4),
            )
            if r.status_code != 200:
                continue
            results = r.json().get("results", [])
            if results:
                return (results[0].get("urls") or {}).get("regular")
        except Exception:
            continue
    return None


# ─────────────────────────────────────────────────────────────────
# SOURCE: Pexels (optional)
# ─────────────────────────────────────────────────────────────────
def _pexels(queries: list[str]) -> str | None:
    if not PEXELS_API_KEY:
        return None
    session = _get_session()
    for q in queries[:2]:
        try:
            r = session.get(
                "https://api.pexels.com/v1/search",
                params={"query": q, "per_page": 3,
                        "orientation": "landscape"},
                headers={"Authorization": PEXELS_API_KEY},
                timeout=(2, 4),
            )
            if r.status_code != 200:
                continue
            photos = r.json().get("photos", [])
            if photos:
                return (photos[0].get("src") or {}).get("large")
        except Exception:
            continue
    return None


# ─────────────────────────────────────────────────────────────────
# Main resolver
# ─────────────────────────────────────────────────────────────────
def fetch_location_info(location: str, city: str, country: str,
                        force: bool = False) -> dict:
    """
    Resolve image/extract/url for a location using the full fallback chain.
    Caches both positive and negative results (negative expires in
    NEG_CACHE_DAYS to allow retries).

    Returns dict with keys: image (url|None), extract, url, source, ts.
    """
    init_cache()
    key = f"{location}|{city}|{country}".lower()
    now = time.time()

    if not force:
        with _cache_lock:
            hit = _module_cache.get(key)
        if hit:
            if hit.get("image"):
                return hit
            # Negative cached — retry only if expired
            ts = hit.get("ts", 0)
            if now - ts < NEG_CACHE_SECONDS:
                return hit

    queries = _build_queries(location, city, country)
    image_url: str | None = None
    extract = ""
    wiki_url = ""
    source = ""

    # 1) Curated — fastest, no network
    curated = _curated_image(location)
    if curated:
        image_url = curated
        source = "curated"

    # 2) Wikipedia — also gives us extract + canonical wiki URL,
    #    so we run it even if we already have a curated image
    wiki = _wiki_pageimage(queries)
    if wiki:
        extract = wiki.get("extract", "") or extract
        wiki_url = wiki.get("url", "") or wiki_url
        if not image_url and wiki.get("image"):
            image_url = wiki["image"]
            source = "wikipedia"

    # 2b) Local-language Wikipedia (if country has non-English language)
    if not image_url:
        lang = COUNTRY_LANG_MAP.get((country or "").lower(), "en")
        if lang != "en":
            lang_wiki = _wiki_pageimage_lang(queries, lang=lang)
            if lang_wiki:
                extract = lang_wiki.get("extract", "") or extract
                wiki_url = lang_wiki.get("url", "") or wiki_url
                if lang_wiki.get("image"):
                    image_url = lang_wiki["image"]
                    source = f"wikipedia-{lang}"

    # 2c) Wikidata cross-language lookup (fallback for hard-to-find pages)
    if not image_url:
        lang = COUNTRY_LANG_MAP.get((country or "").lower(), "en")
        if lang != "en":
            # Try with the first query (most specific)
            best_query = queries[0] if queries else location
            wd = _wikidata_crosslang(best_query, lang)
            if wd:
                extract = wd.get("extract", "") or extract
                wiki_url = wd.get("url", "") or wiki_url
                if wd.get("image"):
                    image_url = wd["image"]
                    source = f"wikidata-{lang}"

    # 3) Commons
    if not image_url:
        c = _commons_search(queries)
        if c:
            image_url = c
            source = "commons"

    # 4) Unsplash (optional)
    if not image_url:
        u = _unsplash(queries)
        if u:
            image_url = u
            source = "unsplash"

    # 5) Pexels (optional)
    if not image_url:
        p = _pexels(queries)
        if p:
            image_url = p
            source = "pexels"

    result = {
        "image": image_url,
        "extract": extract,
        "url": wiki_url,
        "source": source,
        "ts": now,
    }

    with _cache_lock:
        _module_cache[key] = result
        _save_disk_cache_unlocked(_module_cache)

    return result