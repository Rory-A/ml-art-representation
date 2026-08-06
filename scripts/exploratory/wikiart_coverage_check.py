#!/usr/bin/env python3
"""
wikiart_coverage_check.py

Decides whether a static WikiArt dump can serve this project BEFORE you commit to
it. It answers two questions, per the plan:

  1. Does the dump expose Surrealism as a style? (The frozen 27-class benchmark
     does NOT; fuller dumps that keep raw style strings do.)
  2. For each of the four movements, how many images does the dump hold for each
     of your CANONICAL artists? Not just "is the artist present" but "are there
     >= 10 of their works labelled with this movement", which is what you
     actually need to build 8 artists x 10 paintings per movement.

Because these dumps assign ONE style per image, the per-(artist, style) counts
here are clean. The multi-tagging inflation that wrecked the live scrape is gone,
so this is also the honest, reproducible version of the count we were chasing.

WHAT IT DOES NOT DO
-------------------
It does not download images. It reads only the label columns (streaming), so it
is cheap. It can't run in every sandbox because it needs huggingface.co.

USAGE
-----
  pip install "datasets>=2.0"
  python wikiart_coverage_check.py --dataset Artificio/WikiArt
  python wikiart_coverage_check.py --dataset Dant33/Wikiart
  python wikiart_coverage_check.py --dataset huggan/wikiart --limit 5000   # quick look

Try a few dumps. The right one exposes Surrealism as a style AND keeps real
artist names (not collapsed to ~129 + 'Unknown'). If a dump shows most canonical
names missing and an 'Unknown' artist dominating, its artist labels are collapsed
and it's no good for artist-level selection, regardless of its style labels.
"""

import argparse
import sys
import unicodedata
from collections import Counter, defaultdict

# --- The canonical selection, per movement, as decided earlier. Edit freely. ---
CANON = {
    "abstract-expressionism": [
        "Jackson Pollock", "Willem de Kooning", "Mark Rothko", "Franz Kline",
        "Lee Krasner", "Arshile Gorky", "Robert Motherwell", "Adolph Gottlieb",
    ],
    "cubism": [
        "Pablo Picasso", "Georges Braque", "Juan Gris", "Jean Metzinger",
        "Albert Gleizes", "Fernand Leger", "Robert Delaunay", "Jacques Villon",
    ],
    "impressionism": [
        "Claude Monet", "Pierre-Auguste Renoir", "Edgar Degas",
        "Camille Pissarro", "Alfred Sisley", "Berthe Morisot",
        "Gustave Caillebotte", "Mary Cassatt",
    ],
    "surrealism": [
        "Salvador Dali", "Rene Magritte", "Max Ernst", "Joan Miro",
        "Yves Tanguy", "Paul Delvaux", "Andre Masson", "Leonora Carrington",
    ],
}

# Which dataset style string(s) make up each movement. Cubism merges the three
# Cubism sub-styles, matching the earlier broadening decision.
MOVEMENT_STYLES = {
    "abstract-expressionism": ["abstract expressionism"],
    "cubism": ["cubism", "analytical cubism", "synthetic cubism"],
    "impressionism": ["impressionism"],
    "surrealism": ["surrealism"],
}

MIN_PER_ARTIST = 10


def norm(s):
    """Lowercase, strip accents, collapse separators. 'Joan Miro'/'joan-miro' match."""
    if s is None:
        return ""
    s = str(s).replace("-", " ").replace("_", " ")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(s.lower().split())


def pick_column(features, wanted_substrings):
    """Find the column whose name contains any wanted substring."""
    for name in features:
        low = name.lower()
        if any(w in low for w in wanted_substrings):
            return name
    return None


def decode_value(features, col, value):
    """Decode a ClassLabel int to its string; pass strings through."""
    feat = features[col]
    if hasattr(feat, "int2str") and isinstance(value, int):
        try:
            return feat.int2str(value)
        except Exception:  # noqa: BLE001
            return str(value)
    return str(value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    help="HF dataset id, e.g. Artificio/WikiArt")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after N rows (0 = whole split)")
    args = ap.parse_args()

    try:
        from datasets import load_dataset_builder, load_dataset
    except ImportError:
        print("Install first:  pip install \"datasets>=2.0\"")
        sys.exit(1)

    # 1. Schema, cheaply, with no data download.
    print(f"Inspecting schema of {args.dataset} ...")
    try:
        builder = load_dataset_builder(args.dataset)
        features = builder.info.features
    except Exception as e:  # noqa: BLE001
        print(f"Could not read builder info ({e}).")
        sys.exit(1)

    print("\nColumns:")
    for name, feat in features.items():
        print(f"  {name}: {feat}")

    style_col = pick_column(features, ["style"]) or pick_column(features, ["genre"])
    artist_col = pick_column(features, ["artist", "author", "painter"])
    print(f"\nUsing style column:  {style_col}")
    print(f"Using artist column: {artist_col}")
    if not style_col or not artist_col:
        print("Could not identify both a style and an artist column. Inspect the "
              "schema above and set them by hand.")
        sys.exit(1)

    # 2. Read ONLY the style + artist columns straight from the parquet shards.
    #    This avoids the image column entirely, which is what timed out under
    #    streaming (lazy image range-reads over the HF CDN). Reading two string
    #    columns is tiny and robust.
    style_counter = Counter()
    per_style_artist = defaultdict(Counter)  # style_norm -> Counter(artist_norm)
    artist_display = {}
    rows = 0

    def tally(s_raw, a_raw):
        nonlocal rows
        s_n, a_n = norm(s_raw), norm(a_raw)
        style_counter[str(s_raw)] += 1
        per_style_artist[s_n][a_n] += 1
        artist_display.setdefault(a_n, str(a_raw))
        rows += 1

    read_ok = False
    try:
        # Resolve the dataset's parquet files and read just the two columns.
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
        globs = [
            f"datasets/{args.dataset}/**/{args.split}*.parquet",
            f"datasets/{args.dataset}/**/*.parquet",
        ]
        files = []
        for g in globs:
            files = fs.glob(g)
            if files:
                break
        if not files:
            raise RuntimeError("no parquet shards found via HfFileSystem glob")
        print(f"\nReading {len(files)} parquet shard(s), columns "
              f"[{style_col}, {artist_col}] only ...")
        for i, fp in enumerate(files, 1):
            with fs.open(fp) as fh:
                table = pq.read_table(fh, columns=[style_col, artist_col])
            styles = table.column(style_col).to_pylist()
            artists = table.column(artist_col).to_pylist()
            for s_raw, a_raw in zip(styles, artists):
                tally(decode_value(features, style_col, s_raw),
                      decode_value(features, artist_col, a_raw))
                if args.limit and rows >= args.limit:
                    break
            print(f"  shard {i}/{len(files)}: running total {rows} rows")
            if args.limit and rows >= args.limit:
                break
        read_ok = True
    except Exception as e:  # noqa: BLE001
        print(f"\nDirect parquet read failed ({e}).")
        print("Falling back to streaming with retries (slower)...")

    if not read_ok:
        import time
        for attempt in range(1, 6):
            try:
                ds = load_dataset(args.dataset, split=args.split, streaming=True)
                try:
                    ds = ds.select_columns([style_col, artist_col])
                except Exception:  # noqa: BLE001
                    pass
                style_counter.clear(); per_style_artist.clear()
                artist_display.clear(); rows = 0
                for ex in ds:
                    tally(decode_value(features, style_col, ex[style_col]),
                          decode_value(features, artist_col, ex[artist_col]))
                    if args.limit and rows >= args.limit:
                        break
                break
            except Exception as e:  # noqa: BLE001
                wait = 2 ** attempt
                print(f"  streaming attempt {attempt} failed ({e}); waiting {wait}s")
                time.sleep(wait)
        else:
            print("All streaming attempts failed. Try a stable connection, or "
                  "download once with: load_dataset(name) without streaming.")
            sys.exit(1)

    print(f"\nScanned {rows} rows.")

    # --- Q1: is Surrealism present as a style? ---
    style_norms = {norm(s) for s in style_counter}
    print("\n=== styles present (top 30 by count) ===")
    for s, n in style_counter.most_common(30):
        print(f"  {s:<28} {n}")
    print("\n=== movement style availability ===")
    for movement, styles in MOVEMENT_STYLES.items():
        present = [st for st in styles if st in style_norms]
        missing = [st for st in styles if st not in style_norms]
        flag = "" if present else "  <-- NOT IN THIS DUMP"
        print(f"  {movement:<26} present={present} missing={missing}{flag}")

    # Detect collapsed-artist dumps (e.g. 129 + 'Unknown').
    if "unknown" in artist_display or "unknown artist" in artist_display:
        unk = per_style_artist  # informational only
        print("\n  NOTE: an 'Unknown' artist label exists. If it dominates, this "
              "dump has collapsed artist labels and is unsuitable for "
              "artist-level selection.")

    # --- Q2: canonical artist coverage per movement, with counts ---
    print("\n=== canonical artist coverage (images per movement) ===")
    for movement, artists in CANON.items():
        styles = MOVEMENT_STYLES[movement]
        # Merge artist counts across this movement's style(s).
        merged = Counter()
        for st in styles:
            merged.update(per_style_artist.get(st, {}))
        print(f"\n  --- {movement} ---")
        for full in artists:
            key = norm(full)
            n = merged.get(key, 0)
            if n == 0:
                # try surname-only as a weak match to catch naming differences
                surname = key.split()[-1] if key.split() else key
                weak = {a: c for a, c in merged.items()
                        if a.split() and a.split()[-1] == surname}
                if weak:
                    a, c = max(weak.items(), key=lambda kv: kv[1])
                    print(f"    {full:<26} 0 exact  (weak surname match "
                          f"'{artist_display.get(a, a)}' = {c}, VERIFY)")
                else:
                    print(f"    {full:<26} MISSING")
            else:
                flag = "" if n >= MIN_PER_ARTIST else f"  <-- under {MIN_PER_ARTIST}"
                print(f"    {full:<26} {n} images{flag}")

    print("\nReading of results:")
    print("  - If Surrealism is missing above, this dump is the frozen 27-class")
    print("    benchmark; use a fuller dump or reconsider that movement.")
    print("  - If many canonical names are MISSING, artist labels are collapsed;")
    print("    that dump is fine for style but not for artist-level selection.")
    print("  - The right dump shows Surrealism present AND most canonical artists")
    print("    with >= 10 images in their movement.")


if __name__ == "__main__":
    sys.exit(main())