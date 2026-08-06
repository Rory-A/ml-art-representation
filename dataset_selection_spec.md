# Dataset selection specification

Reproducibility record for the 320-image style dataset at
`data/paintings-by-style-v2`, built by `scripts/build_dataset.py`.

This document records the selection criterion, the rosters, the procedure,
and the decisions taken where the criterion did not settle the answer on its
own. It is the reference for the Data section of the accompanying paper.

## Source

`Artificio/WikiArt` on Hugging Face, `train` split. A static, versioned
snapshot of WikiArt rather than the live site.

Two reasons for a frozen release over live scraping. The set cannot drift
between experiments, and this release assigns a single style label per work,
which avoids the multi-tagging inflation of the live site where one work,
Picasso's especially, may carry several movement tags at once.

Live scraping was built and tested before being rejected. The findings are
recorded under *Rejected approaches* below.

## Shape

Four movements, eight artists per movement, ten works per artist. 320 images.

Balanced by construction. Because the central experiment holds out whole
artists, the number of artists per class governs the strength of the
generalisation estimate, and equal per-artist counts remove a potential
artist-frequency imbalance.

## Artist selection criterion

Each movement is represented by the eight artists most strongly associated
with it in standard art-historical references, filtered to those present on
the movement's roster in this release with at least ten qualifying works.

The criterion is cited rather than each artist, since the uncontested core of
each movement follows from any standard reference. Work count is used only as
an inclusion filter, never as a ranking.

### Rosters

**Abstract Expressionism.** Jackson Pollock, Mark Rothko, Lee Krasner, Franz
Kline, Barnett Newman, Clyfford Still, Hans Hofmann, Arshile Gorky.

**Cubism.** Pablo Picasso, Juan Gris, Fernand Leger, Georges Braque, Jean
Metzinger, Albert Gleizes, Louis Marcoussis, Jacques Villon.

**Impressionism.** Claude Monet, Pierre-Auguste Renoir, Edgar Degas, Alfred
Sisley, Camille Pissarro, Mary Cassatt, Berthe Morisot, Gustave Caillebotte.

**Surrealism.** Salvador Dali, Rene Magritte, Max Ernst, Joan Miro, Paul
Delvaux, Andre Masson, Leonora Carrington, Yves Tanguy.

The Abstract Expressionism eighth slot is resolved at build time. Arshile
Gorky is taken if he yields ten works above the resolution floor, otherwise
Joan Mitchell. On the release used, Gorky cleared the floor and was kept.

## Label sets and artist gating

Two of the four movements are umbrellas that this release shards into
sub-styles, so labels are pooled for those two and single labels used for the
other two.

| Movement | Labels pooled |
|---|---|
| Abstract Expressionism | Abstract Expressionism, Action painting, Color Field Painting |
| Cubism | Cubism, Analytical Cubism, Synthetic Cubism |
| Impressionism | Impressionism |
| Surrealism | Surrealism |

Pooling is **artist-gated**. Selection is by named artist first, so pooling
Color Field into Abstract Expressionism recovers first-generation figures such
as Newman and Still without admitting the second-generation post-painterly
painters who carry the same tag. The same gating makes the Cubism merge safe.

This is the dataset's one structural asymmetry, and it is noted as a
limitation in the paper. Artist-gating makes class membership partly
artist-defined in a study that aims to separate style from artist identity.

## Work selection procedure

For each artist, from works tagged with any label in that artist's movement
label set:

1. Discard anything whose short side is below 256 pixels. Hard floor.
2. Drop the lowest-resolution quarter of what remains, skipped for an artist
   where that would leave fewer than ten works.
3. Draw ten uniformly at random from the remaining pool, seeded per artist as
   `"{seed}:{normalised artist name}"` with a default seed of 42.

Per-artist seeding means editing one roster slot does not reshuffle the
others.

Resolution acts as a quality gate, not a selection criterion, so the subset is
not biased toward an artist's most famous or most digitised works. In practice
this release stores uniformly sized thumbnails, so the floor and the trim had
no effect and the step reduced to a uniform random draw over each artist's
eligible works.

Deduplication during the scan is by `(source filename, byte length)`, which
catches the same work appearing under two style tags.

## Margin decisions

Four decisions where the canon is contested, or a source constraint forced a
non-obvious choice.

**(i) Kahlo excluded from Surrealism.** Although Breton championed her, Kahlo
rejected the label and is widely read as closer to folk or magic realism.
Tanguy, Delvaux, Masson and Carrington were selected instead, keeping the
class to undisputed members.

**(ii) Three canonical Abstract Expressionists replaced.** De Kooning,
Motherwell and Gottlieb are absent from this release. Newman, Still and
Hofmann were substituted, all first-generation New York School figures.

**(iii) Abstract Expressionism pools three sub-styles.** Artist-gated, so no
second-generation post-painterly painters enter.

**(iv) Cubism pools three sub-styles, with Delaunay dropped.** Robert
Delaunay's work is tagged Orphism, a distinct movement. Louis Marcoussis
replaces him.

## Rejected approaches

**Count-based artist ranking.** An automatic ranking of each movement's roster
members by tagged-work count was implemented against the live WikiArt API and
then rejected on the merits. Tagged-work count tracks digitisation volume
rather than art-historical centrality. It placed Sam Francis above Pollock and
admitted Matisse to Impressionism. The exploratory scripts remain under
`scripts/exploratory/`, since the experiment is the justification for using
canon rather than counts.

Getting a trustworthy count from the live site took several attempts, and the
failures are worth recording. The style feed proved to be capped at 3,600 works
and to ignore its sort parameter, so it was abandoned entirely. The `?select=`
query parameter, which appeared to filter an artist's works by movement, was
silently ignored and returned the full career catalogue. Roster pagination
truncated every movement at 60 artists, because the API's own
`CanLoadMoreArtists` flag returned false on page one even when a second page
existed, so termination had to be driven by short or empty pages instead.

The architecture that did work paged the artists-by-art-movement endpoint for
members-only rosters, then counted each member's works through the
`/by-Style/{movement}` path segment, which returns genuine movement-specific
counts rather than career totals. This was checked by hand against Picasso,
225 Cubism works against a 1,288 career total, and Pollock, 90 of 99. It also
carried a startup self-test, since the count depends on a CSS class name in
rendered HTML that WikiArt could rename at any time.

Live scraping was set aside despite that endpoint working, because the live
site multi-tags one work under several movements, which inflates counts and
makes per-movement membership ambiguous. The static release assigns a single
style per work and removes the problem at source.

**Full-resolution re-fetch.** An attempt to recover originals from the WikiArt
CDN by title matching succeeded for 235 of 320 works, roughly 73 percent,
failing mostly on title-encoding mismatches and on distinct works sharing a
title. It was abandoned in favour of clean single-source provenance from one
release. `scripts/exploratory/fetch_fullres.py` is retained.

## What the images actually are

Every image in the release is a 256 by 256 thumbnail produced by anisotropic
resizing. This is a non-uniform squeeze that distorts aspect ratio but crops no
content, so framing, composition and figure-to-ground boundaries are retained.
The distortion is uniform across movements and encoders. It does mean the
images are not quite what the encoders saw at pretraining time.

This was verified by inspection. An earlier assumption that the images were
centre-crops was wrong and would have changed how formal-property results
should be read.

## Integrity checks

**Near-duplicates.** All 320 images were embedded with CLIP ViT-B/32 and every
pair scored by cosine similarity. No pair reached the 0.95 flagging threshold.
The closest pair, two works by Miro at 0.949, and the next band at 0.93 to
0.94 covering Gorky, Rothko and Pollock, were inspected and confirmed
distinct. The highest similarities fall between distinct works by the same
artist rather than between repeated reproductions. See
`scripts/detect_near_duplicates.py`.

**Content hashes.** `data/paintings-by-style-v2/checksums.txt` holds a SHA-256
for every image. No image can change silently between experiments.

## Reproducing the exact set

Two routes.

The set is pinned by the `source_filename` column in
`data/paintings-by-style-v2/manifest.csv`, which is the release's own image
identifier, and verified by the SHA-256 hashes in `checksums.txt`. This
identifies the exact 320 works without re-running anything.

Alternatively, rerunning `scripts/build_dataset.py` against the same release
with the default seed of 42 regenerates the set from scratch.

Reconstruction depends on this Hugging Face release, not on the live
`wikiart.org` site, for the reasons under *Rejected approaches*.

## Known limitation

"Most strongly associated with the movement" is not a neutral criterion. It
reflects which artists were historically collected, exhibited and digitised,
and WikiArt inherits that skew. These choices participate in it. Excluding
Kahlo, for instance, removes one of the few non-Western-centred figures in the
pool on grounds of contested membership. The selection captures the
conventional canon of each movement rather than an objective or complete
membership.
