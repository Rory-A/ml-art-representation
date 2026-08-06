#!/usr/bin/env python3
"""
wikiart_artist_lookup.py

Companion to wikiart_coverage_check.py. For a list of artist names, prints every
style they appear under in the dump, with counts. This disambiguates the three
cases behind a MISSING result:

  * matching miss  -> the artist IS there under a near-identical name
    (e.g. 'Willem de Kooning' vs how the dump spells it)
  * label mismatch -> the artist is there but their works are tagged under a
    DIFFERENT style (e.g. Delaunay under Orphism/Abstract Art, not Cubism)
  * true absence   -> the name returns nothing at all

It reads only the style + artist columns from the parquet shards, so it's quick
and never touches the image column. Same robust loader as the coverage script.

USAGE
-----
  python wikiart_artist_lookup.py --dataset Artificio/WikiArt \\
      "de Kooning" "Kline" "Motherwell" "Gottlieb" "Delaunay"

Substring match is case- and accent-insensitive, so "de kooning" finds both
Willem and Elaine and shows them separately, which is exactly what you want for
the de Kooning disambiguation.
"""

import argparse
import sys
import unicodedata
from collections import defaultdict, Counter


def norm(s):
    if s is None:
        return ""
    s = str(s).replace("-", " ").replace("_", " ")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(s.lower().split())


def pick_column(features, wanted):
    for name in features:
        if any(w in name.lower() for w in wanted):
            return name
    return None


def decode_value(features, col, value):
    feat = features[col]
    if hasattr(feat, "int2str") and isinstance(value, int):
        try:
            return feat.int2str(value)
        except Exception:  # noqa: BLE001
            return str(value)
    return str(value)


def load_style_artist(dataset, split, style_col, artist_col, features):
    """Yield (style_raw, artist_raw) reading only those two columns from parquet."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = []
    for g in (f"datasets/{dataset}/**/{split}*.parquet",
              f"datasets/{dataset}/**/*.parquet"):
        files = fs.glob(g)
        if files:
            break
    if not files:
        raise RuntimeError("no parquet shards found")
    for fp in files:
        with fs.open(fp) as fh:
            table = pq.read_table(fh, columns=[style_col, artist_col])
        styles = table.column(style_col).to_pylist()
        artists = table.column(artist_col).to_pylist()
        for s, a in zip(styles, artists):
            yield (decode_value(features, style_col, s),
                   decode_value(features, artist_col, a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("names", nargs="+", help="artist name fragments to look up")
    args = ap.parse_args()

    try:
        from datasets import load_dataset_builder
    except ImportError:
        print('Install first:  pip install "datasets>=2.0"')
        sys.exit(1)

    features = load_dataset_builder(args.dataset).info.features
    style_col = pick_column(features, ["style"]) or pick_column(features, ["genre"])
    artist_col = pick_column(features, ["artist", "author", "painter"])
    if not style_col or not artist_col:
        print("Could not find style/artist columns.")
        sys.exit(1)

    queries = [norm(n) for n in args.names]
    # full artist name (normalised) -> Counter(style_raw -> n), only for matches
    hits = defaultdict(Counter)
    matched_display = {}
    scanned = 0
    print(f"Scanning {args.dataset} for: {', '.join(args.names)}\n")
    for style_raw, artist_raw in load_style_artist(
            args.dataset, args.split, style_col, artist_col, features):
        scanned += 1
        a_n = norm(artist_raw)
        for q in queries:
            if q in a_n:
                hits[a_n][str(style_raw)] += 1
                matched_display.setdefault(a_n, str(artist_raw))
                break
    print(f"Scanned {scanned} rows.\n")

    if not hits:
        print("No artist matched any of those fragments. Likely true absences.")
        return

    # Group results under the query that found them, for readability.
    for q, original in zip(queries, args.names):
        matches = {a: c for a, c in hits.items() if q in a}
        print(f"=== '{original}' ===")
        if not matches:
            print("  no match -> true absence in this dump\n")
            continue
        for a_n, style_counts in sorted(matches.items()):
            total = sum(style_counts.values())
            print(f"  {matched_display[a_n]}  (total {total})")
            for style_raw, n in style_counts.most_common():
                print(f"      {style_raw:<26} {n}")
        print()


if __name__ == "__main__":
    sys.exit(main())