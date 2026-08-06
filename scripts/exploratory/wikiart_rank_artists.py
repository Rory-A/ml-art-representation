#!/usr/bin/env python3
"""
wikiart_rank_artists.py  (roster-gated, per-artist per-movement counts)

Final architecture, after the style feed proved to be capped at 3600 works and
to ignore its sort parameter. This version never touches that feed. Instead:

  1. ROSTER (the gate). For each movement, page the artists-by-art-movement
     endpoint to get the artists WikiArt actually files under that movement.
     This is members-only, so non-members (e.g. Victor Hugo under
     abstract-expressionism) never enter.

  2. PER-ARTIST, PER-MOVEMENT COUNT (the ranking). For each member, fetch their
     all-works text-list filtered to the movement (?select=<movement>) and count
     the painting rows. This is the artist's EXACT works in that one movement,
     uncapped, with no career-total distortion. Verified by hand: Jackson
     Pollock returns 90 abstract-expressionism rows out of 99 total works.

  3. Rank members by that movement-specific count, apply the >=10 floor, take the
     top N. Write per-movement csvs.

KNOWN FRAGILITY, guarded
------------------------
Step 2 counts a CSS class string ('painting-list-text-row') in rendered HTML. If
WikiArt renames that class, counts silently go to zero. Two guards:
  * A self-test on startup re-checks Pollock against the known value (~90) and
    refuses to run the full job if the parser is off. Skip with --no-selftest.
  * Any member whose movement count is 0 while their roster career total is > 0
    is flagged LOUDLY, since that is the signature of a broken selector rather
    than a genuine non-member.
"""

import argparse
import csv
import re
import sys
import time
from collections import namedtuple

import requests

MOVEMENTS = ["abstract-expressionism", "cubism", "impressionism", "surrealism"]

ROSTER_URL = ("https://www.wikiart.org/en/App/Search/Artists-by-Art-Movement"
              "?json=3&searchterm={movement}&layout=new&page={page}"
              "&resultType=masonry")
# The genuine per-artist, per-style filter. Confirmed: Picasso/cubism = 225,
# matching his profile, vs his 1288 career total. The ?select= query param was a
# decoy (silently ignored, returned the full catalogue). This path segment works.
BYSTYLE_URL = ("https://www.wikiart.org{artist_url}/by-Style/{movement}"
               "?json=2&layout=new&page={page}&resultType=masonry")

HEADERS = {
    "User-Agent": "ml-art-representation-research/1.0 (academic dataset curation)",
    "Connection": "close",
}
PAUSE = 1.0
TIMEOUT = 30
RETRIES = 4

# Ground-truth anchor for the self-test. Picasso is chosen deliberately: his
# cubism count (~225) is FAR below his career total (~1288), so a filter that
# silently returns the whole catalogue would fail this test loudly. Pollock was
# a bad anchor precisely because his style and career counts nearly coincide.
SELFTEST_ARTIST_URL = "/en/pablo-picasso"
SELFTEST_MOVEMENT = "cubism"
SELFTEST_EXPECTED = 225
SELFTEST_TOLERANCE = 8
SELFTEST_CAREER_CEILING = 600  # cubism count must be well under his ~1288 career

Member = namedtuple("Member", ["name", "artist_url", "career_total"])


def get(url):
    """GET on a fresh connection, with retries. Returns response text."""
    last = None
    for attempt in range(1, RETRIES + 1):
        try:
            with requests.Session() as s:
                r = s.get(url, headers=HEADERS, timeout=TIMEOUT)
                r.raise_for_status()
                if not r.text or not r.text.strip():
                    raise ValueError("empty body")
                return r.text
        except Exception as e:  # noqa: BLE001
            last = e
            wait = 2 ** attempt
            print(f"  [retry] attempt {attempt} failed ({e}); waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"failed after {RETRIES} retries: {last}  url={url}")


def parse_career_total(title):
    """'124 artworks' -> 124. Returns 0 if unparseable."""
    if not title:
        return 0
    m = re.search(r"(\d[\d,]*)", title)
    return int(m.group(1).replace(",", "")) if m else 0


ROSTER_PAGE_SIZE = 60  # WikiArt serves 60 artists per roster page


def fetch_roster(movement, debug=False):
    """Return [Member] for a movement.

    Pages until a SHORT or empty page arrives. We deliberately do NOT rely on
    CanLoadMoreArtists: it was observed returning False on page 1 even when a
    page 2 existed, which truncated every roster at 60. A page with fewer than
    ROSTER_PAGE_SIZE artists is the trustworthy end-of-list signal.
    """
    import json
    members = []
    seen = set()
    page = 1
    while True:
        text = get(ROSTER_URL.format(movement=movement, page=page))
        data = json.loads(text)
        artists = data.get("Artists") or []
        new_this_page = 0
        for a in artists:
            url = a.get("artistUrl")
            if not url or url in seen:
                continue
            seen.add(url)
            new_this_page += 1
            members.append(Member(
                name=a.get("title") or url,
                artist_url=url,
                career_total=parse_career_total(a.get("totalWorksTitle")),
            ))
        if debug:
            print(f"  [debug] {movement} roster page {page}: "
                  f"{len(artists)} artists ({new_this_page} new, "
                  f"total {len(members)})")
        # Stop on a short or empty page. A full 60 means another page may exist.
        # Also stop if a page added nothing new (guards against a page-ignoring
        # endpoint looping forever).
        if len(artists) < ROSTER_PAGE_SIZE or new_this_page == 0:
            break
        page += 1
        time.sleep(PAUSE)
    return members


def count_member(artist_url, movement):
    """True per-artist per-movement count.

    Pages the by-Style JSON feed until an EMPTY page. Critically:
      * page 1 is often short (~20) while later pages are full (60), so a short
        page is NOT the end -- only an empty page is.
      * CanLoadMoreArtists is unreliable here (False even mid-list), so we ignore
        it entirely.
    """
    import json
    total = 0
    page = 1
    while True:
        text = get(BYSTYLE_URL.format(artist_url=artist_url,
                                      movement=movement, page=page))
        paintings = json.loads(text).get("Paintings") or []
        if not paintings:
            break
        total += len(paintings)
        page += 1
        time.sleep(PAUSE)
    return total


def self_test():
    print("Running filter self-test against hand-verified values...")
    n = count_member(SELFTEST_ARTIST_URL, SELFTEST_MOVEMENT)
    lo = SELFTEST_EXPECTED - SELFTEST_TOLERANCE
    hi = SELFTEST_EXPECTED + SELFTEST_TOLERANCE
    print(f"  Picasso / cubism: counted {n}, expected ~{SELFTEST_EXPECTED}")
    if n >= SELFTEST_CAREER_CEILING:
        print(f"  SELF-TEST FAILED. Count {n} is near career-total territory, "
              f"which means the per-style filter is NOT filtering (the old "
              f"?select= bug). Aborting before this poisons the data.")
        sys.exit(1)
    if not (lo <= n <= hi):
        print("  SELF-TEST FAILED. The by-Style filter or paging may have "
              "changed. Inspect before trusting any counts. Aborting.")
        print("  (Re-run with --no-selftest to override, at your own risk.)")
        sys.exit(1)
    print("  self-test ok.\n")


def write_csv(movement, rows):
    """rows: list of (name, artist_url, movement_works, career_total)."""
    path = f"wikiart_counts_{movement}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["movement", "artist", "artist_url",
                    "movement_works", "career_total"])
        for name, url, mv, career in rows:
            w.writerow([movement, name, url, mv, career])
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-works", type=int, default=10)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--no-selftest", action="store_true")
    args = ap.parse_args()

    if not args.no_selftest:
        self_test()

    summary = []
    flagged = []  # (movement, name) zero-count-but-has-career-works

    for movement in MOVEMENTS:
        print(f"\n=== {movement} ===")
        members = fetch_roster(movement, debug=args.debug)
        print(f"  roster: {len(members)} members. Counting works per member...")

        rows = []
        for i, m in enumerate(members, 1):
            try:
                mv = count_member(m.artist_url, movement)
            except Exception as e:  # noqa: BLE001
                print(f"  [warn] {m.name} failed ({e}); recording -1")
                mv = -1
            if mv == 0 and m.career_total > 0:
                flagged.append((movement, m.name))
            rows.append((m.name, m.artist_url, mv, m.career_total))
            if args.debug:
                print(f"  [debug] ({i}/{len(members)}) {m.name}: {mv} "
                      f"(career {m.career_total})")
            time.sleep(PAUSE)

        rows.sort(key=lambda r: r[2], reverse=True)
        path = write_csv(movement, rows)

        over = [r for r in rows if r[2] >= args.min_works]
        summary.append((movement, len(members), len(over)))
        print(f"  wrote {path}")
        print(f"  members over the {args.min_works}-work floor: {len(over)}")
        print(f"  top {args.top} by works IN THIS MOVEMENT:")
        for rank, (name, url, mv, career) in enumerate(over[:args.top], 1):
            print(f"    {rank:>2}. {name:<28} {mv:>4} works  (career {career})")
        if len(over) < args.top:
            print(f"  WARNING: only {len(over)} clear the floor.")

    print("\n=== run summary ===")
    for movement, n_members, n_over in summary:
        print(f"  {movement:<26} roster={n_members:<4} over_floor={n_over}")
    if flagged:
        print(f"\n  {len(flagged)} member(s) had 0 movement-works but a positive "
              f"career total. This is the signature of a broken selector, NOT "
              f"necessarily a real zero. Check these before trusting them:")
        for movement, name in flagged:
            print(f"    {movement}: {name}")


if __name__ == "__main__":
    sys.exit(main())