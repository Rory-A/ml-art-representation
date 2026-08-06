#!/usr/bin/env python3
"""
fetch_fullres.py

Re-fetches the 320 pinned works at full resolution from WikiArt, replacing the
256x256 thumbnails the static dataset stores. The SELECTION is unchanged: this
only swaps each thumbnail for the original-resolution source of the same work.

How it joins:
  * Each manifest work has a title (e.g. "Number 17") and artist.
  * For each artist we pull their full works list from WikiArt's all-works JSON
    feed (validated earlier), which gives every work's title and CDN image URL.
  * We match by NORMALISED title. The original is the CDN url with its size
    suffix (e.g. '!Large.jpg') stripped.

SKIP-AND-LIST policy (chosen deliberately):
  * Exactly one title match -> download.
  * Multiple matches (e.g. several "Untitled") -> try to disambiguate by year;
    if still ambiguous, SKIP and list. Never guess.
  * No match, or artist page not found -> SKIP and list, showing the closest
    available title to make manual resolution easy.
A wrong image is worse than a missing one, so confident matches only.

REQUIREMENTS:  pip install requests pillow datasets
"""

import argparse
import csv
import difflib
import io
import json
import os
import re
import sys
import time
import unicodedata

import requests
from PIL import Image

WIKIART = "https://www.wikiart.org"
ALLWORKS = WIKIART + "/en/{slug}/all-works?json=2&page={page}"
HEADERS = {
    "User-Agent": "ml-art-representation-research/1.0 (academic dataset curation)",
    "Connection": "close",  # fresh connection per request; shared sessions emptied bodies
}
PAUSE = 1.0
TIMEOUT = 30
RETRIES = 4


def norm(s):
    if s is None:
        return ""
    s = str(s).replace("-", " ").replace("_", " ")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    return " ".join(s.split())


def slugify(name):
    return "-".join(norm(name).split())


def year_of(s):
    m = re.search(r"(1[5-9]\d{2}|20\d{2})", str(s))
    return m.group(1) if m else None


def strip_size_suffix(url):
    """'.../foo.jpg!Large.jpg' -> '.../foo.jpg' (original upload)."""
    return url.split("!")[0]


def _get(url, want="json"):
    last = None
    for attempt in range(1, RETRIES + 1):
        try:
            with requests.Session() as s:
                r = s.get(url, headers=HEADERS, timeout=TIMEOUT)
                r.raise_for_status()
                if want == "bytes":
                    if not r.content:
                        raise ValueError("empty body")
                    return r.content
                if not r.text.strip():
                    return None  # empty page = end of feed
                return r.json()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed after {RETRIES} retries: {last}  ({url})")


def fetch_artist_works(slug):
    """All of an artist's works: list of {title, year, image, url}. [] if not found."""
    works = []
    page = 1
    while True:
        try:
            data = _get(ALLWORKS.format(slug=slug, page=page), want="json")
        except Exception:  # noqa: BLE001
            break
        if not data:
            break
        paintings = data.get("Paintings") if isinstance(data, dict) else None
        if not paintings:
            break
        for p in paintings:
            works.append({
                "title": p.get("title"),
                "year": p.get("year"),
                "image": p.get("image"),
                "url": p.get("paintingUrl"),
            })
        page += 1
        time.sleep(PAUSE)
    return works


def load_titles_for_manifest(rows):
    """If the manifest lacks a title column, join titles from the cached dataset
    by filename. Returns filename -> title."""
    try:
        from datasets import load_dataset
    except ImportError:
        print('Need titles but datasets not installed: pip install datasets')
        sys.exit(1)
    print("Manifest has no title column; joining titles from the dataset cache ...")
    want = {r["source_filename"] for r in rows}
    fmap = {}
    ds = load_dataset("Artificio/WikiArt", split="train")
    for ex in ds:
        fn = str(ex.get("filename"))
        if fn in want:
            fmap[fn] = ex.get("title")
            if len(fmap) == len(want):
                break
    return fmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/paintings-by-style-v2/manifest.csv")
    ap.add_argument("--out", default="data/paintings-by-style-v2-fullres")
    ap.add_argument("--report", default="fullres_fetch_report.csv")
    ap.add_argument("--min-short-side", type=int, default=0,
                    help="optional floor to flag fetched originals that are small")
    args = ap.parse_args()

    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    has_title = "title" in rows[0]
    fmap = {} if has_title else load_titles_for_manifest(rows)

    def title_of(r):
        return r["title"] if has_title else fmap.get(r["source_filename"])

    # Group by artist, preserving each row.
    by_artist = {}
    for r in rows:
        by_artist.setdefault(r["artist"], []).append(r)

    report = []
    n_ok = n_skip = 0

    for artist, arows in by_artist.items():
        sl = slugify(artist)
        print(f"\n=== {artist} ({sl}) ===")
        works = fetch_artist_works(sl)
        if not works:
            print(f"  artist page not found / empty. Skipping {len(arows)} works.")
            for r in arows:
                report.append({**_basereport(r, title_of(r)),
                               "status": "artist-not-found"})
                n_skip += 1
            continue

        # title_norm -> list of works
        index = {}
        for w in works:
            index.setdefault(norm(w["title"]), []).append(w)
        all_norm_titles = list(index.keys())
        print(f"  fetched {len(works)} works from WikiArt.")

        for r in arows:
            t = title_of(r)
            tn = norm(t)
            cands = index.get(tn, [])

            if len(cands) > 1:  # disambiguate by year
                wy = year_of(r.get("source_style")) or year_of(t)
                # year is not in manifest style; use manifest 'date' if present
                wy = year_of(r.get("date", "")) or wy
                yr_match = [w for w in cands if wy and year_of(w["year"]) == wy]
                if len(yr_match) == 1:
                    cands = yr_match
                else:
                    closest = ", ".join(w.get("year") or "?" for w in cands)
                    report.append({**_basereport(r, t),
                                   "status": "ambiguous",
                                   "note": f"{len(cands)} same-title works, years: {closest}"})
                    n_skip += 1
                    continue

            if len(cands) == 1:
                url = strip_size_suffix(cands[0]["image"])
                try:
                    data = _get(url, want="bytes")
                    with Image.open(io.BytesIO(data)) as im:
                        w_, h_ = im.size
                        fmt = (im.format or "JPEG").lower()
                    ext = ".jpg" if fmt in ("jpeg", "jpg") else f".{fmt}"
                    adir = os.path.join(args.out, r["movement"], slugify(artist))
                    os.makedirs(adir, exist_ok=True)
                    out_path = os.path.join(adir, f"{int(r['rank']):02d}{ext}")
                    with open(out_path, "wb") as fo:
                        fo.write(data)
                    small = (args.min_short_side and min(w_, h_) < args.min_short_side)
                    report.append({**_basereport(r, t), "status": "downloaded",
                                   "width": w_, "height": h_,
                                   "saved_path": out_path,
                                   "note": "small" if small else ""})
                    n_ok += 1
                    print(f"  ok  {t[:40]:<40} {w_}x{h_}")
                    time.sleep(PAUSE)
                except Exception as e:  # noqa: BLE001
                    report.append({**_basereport(r, t),
                                   "status": "download-failed", "note": str(e)})
                    n_skip += 1
            else:  # no match
                close = difflib.get_close_matches(tn, all_norm_titles, n=1, cutoff=0.6)
                closest = close[0] if close else ""
                report.append({**_basereport(r, t), "status": "miss",
                               "note": f"closest: {closest}"})
                n_skip += 1
                print(f"  MISS {str(t)[:40]:<40} closest: {closest}")

    # Write report
    cols = ["movement", "artist", "rank", "title", "status",
            "width", "height", "saved_path", "note"]
    with open(args.report, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for row in report:
            wr.writerow({c: row.get(c, "") for c in cols})

    print(f"\n=== summary ===")
    print(f"  downloaded: {n_ok} / {len(rows)}")
    print(f"  skipped:    {n_skip}")
    by_status = {}
    for row in report:
        by_status[row["status"]] = by_status.get(row["status"], 0) + 1
    for st, n in sorted(by_status.items()):
        print(f"    {st:<18} {n}")
    print(f"\n  report: {args.report}")
    print(f"  full-res images: {args.out}")
    print(f"  the 256 set and your old folders were left untouched.")


def _basereport(r, title):
    return {"movement": r["movement"], "artist": r["artist"],
            "rank": r["rank"], "title": title}


if __name__ == "__main__":
    sys.exit(main())