# ke-market-structure

**How concentrated is the Nairobi property market as it is actually published — and what does the listing data itself say about the agencies holding it?**

Everything here comes from public Property24 pages, collected 26 November 2026: the Nairobi agency directory (453 agencies), the listing counters on 440 agency profiles (156,709 live listings), and a listing-level audit of the five largest agencies (621 listings, 78 photo clusters). No private data, no scraping behind a login, no estimates invented to fill a gap — where a number is modelled rather than measured, it says so.

```bash
python -m ke_market.cli report            # the findings
python -m ke_market.cli report --check    # fail if results/FINDINGS.md is stale
python -m ke_market.cli clusters          # every photo cluster, flagged or not
python -m ke_market.cli json              # machine-readable summary
```

Standard library only. `pytest` and `ruff` for development.

## Findings

Full report: [`results/FINDINGS.md`](results/FINDINGS.md). Generated from `data/` and checked in CI — `--check` fails the build if the committed report drifts.

### 1. Ten agencies hold half the market, and the HHI says "unconcentrated"

| Measure | Value |
|---|---|
| Agencies listed on the platform | 453 |
| Captured (pagination cap) | 440 |
| With at least one live listing | **235** |
| Total live listings | 156,709 |
| Median listings per agency | **2** |
| Top 10 share | **50.8%** |
| Top 40 share | **86.7%** |
| Gini (all 440) | 0.88 |
| HHI (the 235 with listings) | **0.030 — unconcentrated** |

Both of the quotable summary statistics are traps, in opposite directions:

- **HHI 0.03 looks like a competitive market.** It is computed over the 235 agencies that actually hold listings, which is the population HHI is defined on — and with 235 live agencies HHI *cannot* be high (perfect equality would give 0.004). Anyone quoting "HHI 0.03, unconcentrated, there is room" is describing a market where the top 40 hold 86.7% of everything.
- **Gini 0.88 looks like an oligopoly.** It is high because 205 agencies hold nothing at all, and Gini counts each of them as a share of the whole. A market of 235 perfectly equal agencies plus 205 dormant ones scores **0.47** on Gini with no concentration whatsoever.

The honest description is a **heavy head and a flat middle**: 106 agencies hold 100+ listings each, and the 195 agencies below the top 40 share 13.3% between them — **0.07% each**. A new entrant competes with a long tail, not with a peer group.

### 2. Half the agencies on the platform are dormant

| Agencies | Share |
|---|---|
| 0 live listings | 205 (46.6%, 95% CI [42.0, 51.4]) |
| 1–9 live listings | 49 (11.1%) |
| ≥100 live listings | 106 (24.1%) |
| ≥1,000 live listings | 39 (8.9%) |

A top-10 share cannot show this. A market where ten firms hold half and *nine-tenths of the rest are empty* is a different business from one where ten firms hold half and the rest are merely small, and only the tail tells you which.

### 3. The agencies with the most inventory say the least about themselves

| Measure | Value |
|---|---|
| Agencies with an About blurb | 205 of 440 (46.6%) |
| **Top-100 agencies with an About blurb** | **0** |
| Blurbs mentioning a phone number | 7 |
| Blurbs mentioning any URL | 4 |
| Blurbs mentioning WhatsApp | 1 |

**None of the top 100 agencies has an About blurb**, while 205 of 440 overall do. The marketing presence is entirely in the long tail — the inverse of what "the big firms invest more in marketing" would predict. The firms with the most inventory write the least.

### 4. One photo, prices that differ by 18.6×

| Agency | Sampled | Reuse of a photo | Top area | Area share |
|---|---|---|---|---|
| Petersons | 126 | **59%** | Lavington | 57% |
| Jigatimu | 126 | **50%** | Westlands | 52% |
| Spacetech | 126 | 16% | Diani | 13% |
| KenyaRealHomes | 126 | 9% | Westlands | 17% |
| Peaceful | 117 | 5% | Kileleshwa | 17% |

Photo reuse ranges from 5% to 59% across five agencies sampling the same 126 listings — a **12× spread** that no market average would show. 4 of 621 sampled listings carry no price at all.

Of the 78 photo clusters (one photo, several listings), **9 have a price spread the property type cannot explain** — 40 listings. The largest is a single photo used for five Malindi plots priced **KES 3.5M to KES 65M**. The threshold is a named judgement, applied per property type: **3× for land** (different plots reusing an estate photo is normal) and **1.5× for flats** (the same building cannot move a 2-bedroom in Kileleshwa from 4.4M to 17M). Whether it is lazy listing or something worse, a buyer cannot tell, and the platform does not make them.

## What this does not show

- **This is what Property24 publishes, not the Nairobi property market.** Agencies that never list on the platform — most of the high-street business — are invisible here.
- **Gini and HHI are computed on a reconstructed distribution.** The full 156,709-row listing set is not public, so per-agency counts are modelled from the published top-10 and top-40 shares and the reported dormant block. The model is asserted to reproduce both shares and the total within 1% (a test fails if it stops doing so). Treat the indices as *consistent with* the published counters, not measured on raw data.
- **The listing audit is 5 agencies**, chosen because they are the largest: 621 listings out of 156,709. Nothing here generalises to an average agency.
- **The pagination cap is a real limit**: 453 agencies are listed and 440 were reached, so every share is a share of 440.
- **The plausibility thresholds are judgements**, named in code and tested at the boundary. A flagged cluster may have an innocent explanation; the point is that the listing does not provide one.

## How it is built

```
src/ke_market/load.py      three datasets, with the two-table CSV read by column position
src/ke_market/stats.py     bootstrap CI, permutation test, Benjamini-Hochberg, Gini, HHI
src/ke_market/analysis.py  the reconstruction, the four findings, the markdown report
src/ke_market/cli.py       report / clusters / json, plus --check
tests/test_market.py       22 tests
data/agencies.csv          platform counters
data/listing_audit.csv     the listing audit, and the photo clusters in a second block
```

Two things the tests exist to prevent:

- **The two-table CSV.** `listing_audit.csv` holds two tables with different headers. `DictReader` keeps the first header for the whole file, so reading the cluster block by column *name* silently puts `"agency"` into the listings column. It is read by position after its boundary row, and a test asserts the first cluster's five values exactly.
- **The reconstruction drifting.** `build()` raises if the modelled distribution does not have the published number of live agencies or does not sum to the published total within 1%. A silent change there would alter Gini and HHI while every test stayed green.

## Reproducing

```bash
git clone https://github.com/Lennykipchumba33/ke-market-structure && cd ke-market-structure
python -m pytest -q
python -m ke_market.cli report --check   # the committed findings are a fresh run
```

Every interval uses seed `2026`, so the same seed gives byte-identical output on any machine — which is what `--check` relies on.
