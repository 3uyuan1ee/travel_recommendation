"""
precompute_geo.py — one-time batch geocoding script.

Run ONCE to add lat/lon columns to data/tourism_clustered.csv.
This eliminates live Nominatim calls at request time, making
map/search ~10× faster.

Usage:
    python precompute_geo.py

Safe to re-run: rows that already have valid lat/lon are skipped.
"""

import time
import sys
import pandas as pd

try:
    from geopy.geocoders import Nominatim
    from geopy.exc import GeocoderServiceError, GeocoderTimedOut
except ImportError:
    print("ERROR: geopy not installed. Run: pip install geopy")
    sys.exit(1)


CSV_PATH = "data/tourism_clustered.csv"
SLEEP_BETWEEN = 1.05  # Nominatim policy: ≤ 1 req/sec
USER_AGENT = "voyage-precompute-geo/1.0 (educational)"


def geocode_row(geo: Nominatim, location: str, city: str, country: str):
    """Try progressively broader queries; return (lat, lon) or (None, None)."""
    queries = [
        f"{location}, {city}, {country}",
        f"{location}, {country}",
        f"{city}, {country}",
    ]
    for q in queries:
        if not q.strip(", "):
            continue
        try:
            loc = geo.geocode(q, timeout=10)
            if loc:
                return loc.latitude, loc.longitude
        except (GeocoderServiceError, GeocoderTimedOut):
            time.sleep(2.0)
            continue
        except Exception:
            continue
    return None, None


def main():
    print(f"Loading {CSV_PATH} …")
    df = pd.read_csv(CSV_PATH)
    print(f"  {len(df):,} rows")

    if "lat" not in df.columns:
        df["lat"] = pd.NA
    if "lon" not in df.columns:
        df["lon"] = pd.NA

    todo_mask = df["lat"].isna() | df["lon"].isna()
    todo = df[todo_mask]
    print(f"  {len(todo):,} rows need geocoding (others already cached)\n")

    if len(todo) == 0:
        print("✓ All rows already have coordinates. Nothing to do.")
        return

    geo = Nominatim(user_agent=USER_AGENT)

    ok, fail = 0, 0
    t0 = time.time()
    try:
        for n, (idx, row) in enumerate(todo.iterrows(), 1):
            lat, lon = geocode_row(
                geo,
                str(row.get("Location", "")),
                str(row.get("City", "")),
                str(row.get("Country", "")),
            )
            if lat is not None:
                df.at[idx, "lat"] = lat
                df.at[idx, "lon"] = lon
                ok += 1
                status = f"✓ {lat:7.3f}, {lon:8.3f}"
            else:
                fail += 1
                status = "✗ no match"

            print(f"[{n:4d}/{len(todo)}] {row.get('Location','?'):38s} "
                  f"({row.get('Country','?'):16s}) {status}")

            # Save progress every 25 rows so a crash doesn't lose work
            if n % 25 == 0:
                df.to_csv(CSV_PATH, index=False)

            time.sleep(SLEEP_BETWEEN)
    except KeyboardInterrupt:
        print("\n⚠ Interrupted — saving progress …")

    df.to_csv(CSV_PATH, index=False)
    elapsed = time.time() - t0
    print(
        f"\n✓ Done.  success: {ok}  failed: {fail}  elapsed: {elapsed/60:.1f} min"
    )
    print(f"Wrote {CSV_PATH}")


if __name__ == "__main__":
    main()