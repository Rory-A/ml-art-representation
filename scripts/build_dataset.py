#!/usr/bin/env python3
"""
build_dataset.py

Builds the final 320-image dataset from the static WikiArt release, fresh, into a
new directory. Does NOT touch any earlier hand-collected folders.

Per the agreed spec:
  * 4 movements x 8 artists x 10 works.
  * Artists chosen by canon (see dataset_selection_spec.md), not by count.
  * For each artist, works are pooled across the movement's label set, so an
    artist's Abstract Expressionism / Action Painting / Color Field works all
    count. Pooling is artist-gated, so no non-roster painters enter.
  * Selection above the floor is RANDOM, not resolution-ranked, so we don't
    bias toward famous/much-digitised works. But we first drop each artist's
    lowest-resolution band (the bottom 1-KEEP_TOP_FRACTION), then draw N
    uniformly at random with a fixed seed. The trim is skipped for an artist if
    it would leave fewer than N works. So resolution is a quality gate, not the
    selection criterion, and the draw is reproducible via --seed.
  * Abstract Expressionism 8th slot: Arshile Gorky if he yields 10 works at
    adequate resolution, otherwise Joan Mitchell.

Source: Artificio/WikiArt (single style per image, citable, reproducible).

REQUIREMENTS
  pip install "datasets>=2.0" pillow
  Disk: the dataset is cached locally by `datasets` on first run (several GB).
  This is a one-time download; re-runs read from cache and are fast.
"""

import argparse
import csv
import io
import os
import random
import sys
import unicodedata
from collections import defaultdict

from PIL import Image

OUTPUT_ROOT = "data/paintings-by-style-v2"
DATASET = "Artificio/WikiArt"
SPLIT = "train"
WORKS_PER_ARTIST = 10
MIN_SHORT_SIDE = 256       # hard floor: reject anything smaller as unusable
KEEP_TOP_FRACTION = 0.75   # above the floor, drop the lowest-res 25% before random draw
SEED = 42                  # fixes the random draw for reproducibility

# Movement -> the WikiArt style label(s) whose works count for that movement.
MOVEMENT_LABELS = {
    "abstract-expressionism": ["Abstract Expressionism", "Action painting",
                               "Color Field Painting"],
    "cubism": ["Cubism", "Analytical Cubism", "Synthetic Cubism"],
    "impressionism": ["Impressionism"],
    "surrealism": ["Surrealism"],
}

# Fixed rosters. Abstract Expressionism lists 7 fixed; the 8th is decided below.
ARTISTS = {
    "abstract-expressionism": ["Jackson Pollock", "Mark Rothko", "Lee Krasner",
                               "Franz Kline", "Barnett Newman", "Clyfford Still",
                               "Hans Hofmann"],
    "cubism": ["Pablo Picasso", "Juan Gris", "Fernand Leger", "Georges Braque",
               "Jean Metzinger", "Albert Gleizes", "Louis Marcoussis",
               "Jacques Villon"],
    "impressionism": ["Claude Monet", "Pierre-Auguste Renoir", "Edgar Degas",
                      "Alfred Sisley", "Camille Pissarro", "Mary Cassatt",
                      "Berthe Morisot", "Gustave Caillebotte"],
    "surrealism": ["Salvador Dali", "Rene Magritte", "Max Ernst", "Joan Miro",
                   "Paul Delvaux", "Andre Masson", "Leonora Carrington",
                   "Yves Tanguy"],
}
# Abstract Expressionism 8th slot: prefer the first; fall back to the second.
ABEX_CHOICE = ("Arshile Gorky", "Joan Mitchell")


def norm(s):
    if s is None:
        return ""
    s = str(s).replace("-", " ").replace("_", " ")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(s.lower().split())


def slug(s):
    return norm(s).replace(" ", "-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUTPUT_ROOT)
    ap.add_argument("--min-short-side", type=int, default=MIN_SHORT_SIDE)
    ap.add_argument("--per-artist", type=int, default=WORKS_PER_ARTIST)
    ap.add_argument("--seed", type=int, default=SEED,
                    help="seed for the random draw (reproducibility)")
    ap.add_argument("--keep-top-fraction", type=float, default=KEEP_TOP_FRACTION,
                    help="fraction of above-floor works kept before the draw; "
                         "the lowest-resolution remainder is dropped")
    ap.add_argument("--force", action="store_true",
                    help="write even if the output directory already exists")
    args = ap.parse_args()

    if os.path.exists(args.out) and os.listdir(args.out) and not args.force:
        print(f"Output dir {args.out} exists and is non-empty. Use --force to "
              f"write into it, or pick a different --out. Refusing to mix.")
        sys.exit(1)

    try:
        from datasets import load_dataset, Image as HFImage
    except ImportError:
        print('Install first:  pip install "datasets>=2.0" pillow')
        sys.exit(1)

    # Build the set of (artist_norm -> movement) and (movement -> style_norms).
    # Include BOTH Abex candidates during scanning; decide afterwards.
    movement_styles = {m: {norm(s) for s in labels}
                       for m, labels in MOVEMENT_LABELS.items()}
    artist_movement = {}
    abex_candidates = [norm(a) for a in ABEX_CHOICE]
    for movement, names in ARTISTS.items():
        for n in names:
            artist_movement[norm(n)] = movement
    for cand in abex_candidates:
        artist_movement[cand] = "abstract-expressionism"
    artist_display = {}  # norm -> original cased name, learned from data

    print(f"Loading {DATASET} (first run downloads + caches, be patient) ...")
    ds = load_dataset(DATASET, split=SPLIT)
    # Access image bytes without auto-decoding, so we can read header-only sizes
    # cheaply and save the ORIGINAL bytes losslessly.
    ds = ds.cast_column("image", HFImage(decode=False))

    # Identify the artist/style column names.
    cols = ds.column_names
    style_col = "style" if "style" in cols else ("genre" if "genre" in cols else None)
    artist_col = "artist" if "artist" in cols else None
    if not style_col or not artist_col:
        print(f"Could not find style/artist columns in {cols}.")
        sys.exit(1)

    wanted_artists = set(artist_movement)

    def keep(ex):
        return norm(ex[artist_col]) in wanted_artists

    print("Filtering to roster artists ...")
    sub = ds.filter(keep)
    print(f"  {len(sub)} candidate rows across all roster artists.")

    # PASS 1: header-only sizes. Record candidates per artist (within the right
    # style set for that artist's movement). No pixel decode, no big memory.
    # cand[(artist_norm)] = list of (short_side, w, h, row_idx, filename, style)
    cands = defaultdict(list)
    seen_keys = defaultdict(set)  # artist_norm -> set of dedupe keys
    for idx in range(len(sub)):
        ex = sub[idx]
        a_n = norm(ex[artist_col])
        movement = artist_movement.get(a_n)
        if movement is None:
            continue
        s_n = norm(ex[style_col])
        if s_n not in movement_styles[movement]:
            continue
        artist_display.setdefault(a_n, str(ex[artist_col]))
        img_field = ex["image"]
        data = img_field.get("bytes") if isinstance(img_field, dict) else None
        if not data:
            continue
        fname = (img_field.get("path") if isinstance(img_field, dict) else None) \
            or ex.get("filename") or f"row{idx}"
        # dedupe: same work can appear under two style tags
        key = (fname, len(data))
        if key in seen_keys[a_n]:
            continue
        try:
            with Image.open(io.BytesIO(data)) as im:
                w, h = im.size
        except Exception:  # noqa: BLE001
            continue
        short = min(w, h)
        if short < args.min_short_side:
            continue
        seen_keys[a_n].add(key)
        cands[a_n].append((short, w, h, idx, fname, str(ex[style_col])))
        if idx and idx % 500 == 0:
            print(f"  scanned {idx}/{len(sub)} ...")

    # Decide the Abstract Expressionism 8th slot.
    gorky, mitchell = abex_candidates
    if len(cands.get(gorky, [])) >= args.per_artist:
        chosen8 = gorky
        print(f"\nAbEx 8th slot: {ABEX_CHOICE[0]} (has "
              f"{len(cands[gorky])} works >= {args.min_short_side}px). Keeping him.")
    else:
        chosen8 = mitchell
        print(f"\nAbEx 8th slot: {ABEX_CHOICE[0]} only had "
              f"{len(cands.get(gorky, []))} works >= {args.min_short_side}px "
              f"(< {args.per_artist}). Falling back to {ABEX_CHOICE[1]} "
              f"({len(cands.get(mitchell, []))} works).")

    # Final roster, in movement order.
    final = {m: list(names) for m, names in ARTISTS.items()}
    final["abstract-expressionism"] = ARTISTS["abstract-expressionism"] + [
        ABEX_CHOICE[0] if chosen8 == gorky else ABEX_CHOICE[1]]

    # PASS 2: for each final artist, take the highest-res N works, save bytes.
    os.makedirs(args.out, exist_ok=True)
    manifest = []
    shortfalls = []
    for movement, names in final.items():
        for name in names:
            a_n = norm(name)
            eligible = cands.get(a_n, [])  # all already clear the hard floor
            # Drop the lowest-resolution band, but never below the target count.
            by_res = sorted(eligible, key=lambda t: (-t[0], t[4]))  # high res first
            keep_n = max(args.per_artist,
                         int(len(by_res) * args.keep_top_fraction))
            pool = by_res[:keep_n]
            # Uniform random draw from the acceptable pool, seeded per artist so
            # editing one roster slot does not reshuffle the others.
            if len(pool) <= args.per_artist:
                picks = pool
            else:
                rng = random.Random(f"{args.seed}:{a_n}")
                picks = rng.sample(pool, args.per_artist)
            if len(picks) < args.per_artist:
                shortfalls.append((movement, name, len(picks)))
            # Save in a stable filename order for tidy 01..10 numbering.
            picks = sorted(picks, key=lambda t: t[4])
            adir = os.path.join(args.out, movement, slug(name))
            os.makedirs(adir, exist_ok=True)
            for rank, (short, w, h, idx, fname, style) in enumerate(picks, 1):
                data = sub[idx]["image"]["bytes"]
                ext = os.path.splitext(fname)[1].lower()
                if ext not in (".jpg", ".jpeg", ".png", ".webp"):
                    ext = ".jpg"
                out_path = os.path.join(adir, f"{rank:02d}{ext}")
                with open(out_path, "wb") as f:
                    f.write(data)
                manifest.append({
                    "movement": movement, "artist": name, "rank": rank,
                    "width": w, "height": h, "short_side": short,
                    "source_style": style, "source_filename": fname,
                    "saved_path": out_path,
                })

    man_path = os.path.join(args.out, "manifest.csv")
    with open(man_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        wr.writeheader()
        wr.writerows(manifest)

    # Summary.
    print("\n=== summary ===")
    for movement, names in final.items():
        got = defaultdict(int)
        res = defaultdict(list)
        for row in manifest:
            if row["movement"] == movement:
                got[row["artist"]] += 1
                res[row["artist"]].append(row["short_side"])
        print(f"\n{movement}")
        for name in names:
            r = res.get(name, [])
            span = f"{min(r)}-{max(r)}px" if r else "-"
            print(f"  {name:<26} {got.get(name,0)}/{args.per_artist}  ({span})")
    if shortfalls:
        print("\nSHORTFALLS (fewer than the target, decide swap or lower floor):")
        for movement, name, n in shortfalls:
            print(f"  {movement}: {name} -> {n}")
    print(f"\nWrote {len(manifest)} images and {man_path}")
    print(f"Output root: {args.out} (your old folders were left untouched)")


if __name__ == "__main__":
    sys.exit(main())