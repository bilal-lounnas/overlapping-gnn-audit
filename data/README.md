# Data

`python -I data/download.py` fetches the raw files; `python -I data/preprocess.py` builds `data/processed/` and `report.json`. Hashes are in `data/raw/manifest.json` and the report. The raw files are redistributed by their authors; check their terms before republishing them.

| Name | Nodes | Edges | Communities | Nodes in 2+ | Source |
|---|---|---|---|---|---|
| fb_348 | 224 | 3,192 | 14 | 83.0% | NOCD repository |
| fb_414 | 150 | 1,693 | 7 | 22.7% | NOCD repository |
| fb_686 | 168 | 1,656 | 14 | 80.4% | NOCD repository |
| fb_698 | 61 | 270 | 13 | 36.1% | NOCD repository |
| fb_1684 | 786 | 14,024 | 17 | 0.8% | NOCD repository |
| fb_1912 | 747 | 30,025 | 46 | 34.7% | NOCD repository |
| mag_cs | 21,957 | 96,750 | 18 | 27.5% | NOCD repository |
| mag_chem | 35,409 | 157,358 | 14 | 25.0% | NOCD repository |
| mag_med | 63,282 | 810,314 | 17 | 36.5% | NOCD repository |
| mag_eng | 14,927 | 49,305 | 16 | 27.2% | NOCD repository |
| dblp_top5000 | 93,432 | 335,520 | 4,961 | 14.7% | SNAP |
| amazon_top5000 | 16,716 | 48,739 | 1,517 | 37.6% | SNAP |

## Rules

Undirected, no self-loops or repeated edges. Nodes without edges are removed (2 to 9 in each ego-net, none elsewhere). SNAP graphs are induced subgraphs on the nodes of the top-5,000 communities, after removing duplicate communities; communities with fewer than 3 remaining nodes are dropped. Pickled fields in the raw files are never loaded.

## Findings to keep in mind

- **Nine of ten NOCD datasets match Table 3 of the NOCD paper** within rounding. `fb_686` has 1,656 edges against a printed "1.6K"; all other counts match, so truncation instead of rounding is the likely cause.
- `fb_698` has one community with no members left after isolated nodes are removed, and `fb_1912` and `fb_1684` have communities of 1 and 2 nodes. Evaluation must state how these are treated.
- `fb_1684` hardly overlaps (0.8% of nodes in two or more communities), so it says little about overlap.
- Some nodes of the ego-nets have no label at all.
- Amazon: 3,483 of the 5,000 listed communities are exact duplicates; 1,517 remain. Both SNAP subgraphs have many components (392 and 1,106). They are selected through the communities, which favours dense, well-labelled regions.
- Labels are metadata (circles, fields of study, venues, product categories), not verified structural communities.
