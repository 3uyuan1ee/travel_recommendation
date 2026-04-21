"""
prewarm_images.py — One-time batch image prefetch.

Walks every (Location, City, Country) in data/tourism_clustered.csv and
populates cache/images.json. After this runs once, your app never has to
hit Wikipedia/Commons at request time — searches become instant.

Usage:
    python prewarm_images.py                # fetch everything not cached
    python prewarm_images.py --retry-failed # also re-try previous misses
    python prewarm_images.py --force        # wipe cache and start fresh

Typical runtime: ~5–10 minutes for 1,300 rows with 16 workers.
Progress is saved after every batch so Ctrl-C is safe.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import sys
import time
from pathlib import Path

import pandas as pd

import image_fetch as IF


CSV_PATH = "data/tourism_clustered.csv"
MAX_WORKERS = 16          # polite parallelism
CHECKPOINT_EVERY = 50     # save cache to disk every N items


def _bar(done: int, total: int, width: int = 32) -> str:
    frac = done / max(total, 1)
    filled = int(width * frac)
    return "[" + "█" * filled + "·" * (width - filled) + f"] {done}/{total} ({frac*100:.1f}%)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch prefetch location images.")
    parser.add_argument(
        "--retry-failed", action="store_true",
        help="Also re-try entries that previously failed (ignores negative cache TTL).",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Wipe the entire cache and start from scratch.",
    )
    args = parser.parse_args()

    if not Path(CSV_PATH).exists():
        print(f"ERROR: {CSV_PATH} not found. Run this from your project root.")
        return 1

    if args.force:
        print("--force: clearing existing cache …")
        IF.clear_cache()

    IF.init_cache()
    print(f"Loading {CSV_PATH} …")
    df = pd.read_csv(CSV_PATH)
    print(f"  {len(df):,} rows\n")

    # Build the work queue — skip rows that already have a cached image,
    # unless --retry-failed is set (in which case we retry misses too).
    tasks = []
    skipped_hit = 0
    skipped_negative = 0

    for _, row in df.iterrows():
        loc = str(row.get("Location", ""))
        city = str(row.get("City", ""))
        country = str(row.get("Country", ""))
        key = f"{loc}|{city}|{country}".lower()
        cached = IF._module_cache.get(key)
        if cached and cached.get("image"):
            skipped_hit += 1
            continue
        if cached and not args.retry_failed:
            # Previously failed and still within TTL — skip
            skipped_negative += 1
            continue
        tasks.append((loc, city, country))

    print(f"  ✓ already cached with image : {skipped_hit:>5}")
    print(f"  ⏭  cached miss (within TTL)  : {skipped_negative:>5}"
          f"   {'(use --retry-failed to retry)' if skipped_negative else ''}")
    print(f"  → to fetch                  : {len(tasks):>5}\n")

    if not tasks:
        print("Nothing to do. ✨")
        stats = IF.cache_stats()
        print(f"\nFinal cache: {stats['with_image']:,} with image, "
              f"{stats['without_image']:,} misses out of "
              f"{stats['total_entries']:,} total.")
        print("By source:", stats["by_source"])
        return 0

    t0 = time.time()
    done = 0
    hits = 0
    misses = 0
    by_source: dict[str, int] = {}

    def _work(task):
        loc, city, country = task
        info = IF.fetch_location_info(loc, city, country,
                                       force=args.retry_failed)
        return loc, info

    try:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=MAX_WORKERS
        ) as ex:
            futures = [ex.submit(_work, t) for t in tasks]
            for fut in concurrent.futures.as_completed(futures):
                done += 1
                try:
                    loc, info = fut.result()
                except Exception:
                    misses += 1
                    loc = "?"
                    info = {"image": None, "source": ""}

                if info.get("image"):
                    hits += 1
                    src = info.get("source") or "—"
                    by_source[src] = by_source.get(src, 0) + 1
                    flag = f"✓ {src:9s}"
                else:
                    misses += 1
                    flag = "✗ no match"

                # Progress + per-item log (compact)
                if done % 10 == 0 or done == len(tasks):
                    sys.stdout.write(
                        "\r" + _bar(done, len(tasks))
                        + f"   hits {hits}  misses {misses}   "
                    )
                    sys.stdout.flush()

                # Periodic checkpoint (save-to-disk happens inside
                # fetch_location_info already, but this is a nice sync point)
                if done % CHECKPOINT_EVERY == 0:
                    with IF._cache_lock:
                        IF._save_disk_cache_unlocked(IF._module_cache)

    except KeyboardInterrupt:
        print("\n⚠  interrupted — saving progress …")
        with IF._cache_lock:
            IF._save_disk_cache_unlocked(IF._module_cache)

    # Final save
    with IF._cache_lock:
        IF._save_disk_cache_unlocked(IF._module_cache)

    elapsed = time.time() - t0
    print("\n\n" + "═" * 60)
    print(f"  Done in {elapsed/60:.1f} min.")
    print(f"  hits:   {hits}")
    print(f"  misses: {misses}")
    if by_source:
        print("  by source:")
        for k, v in sorted(by_source.items(), key=lambda x: -x[1]):
            print(f"    {k:12s} {v}")
    stats = IF.cache_stats()
    print(f"\n  Cache now: {stats['with_image']:,} with image / "
          f"{stats['total_entries']:,} total entries")
    print("═" * 60)
    print("\n✨ Your app will now load images instantly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())