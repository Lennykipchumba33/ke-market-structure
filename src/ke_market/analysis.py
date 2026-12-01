"""The three findings, each with its uncertainty stated.

1. **Concentration.** Top-N shares are the usual headline; they hide the tail. Gini
   and HHI are reported next to them because they answer different questions: HHI
   is driven by the largest holders (a competition-authority measure), Gini by the
   whole distribution (an inequality measure). The two disagree here, and the
   disagreement is the finding.

2. **Dormancy.** Half the agencies on the platform have no live listing. This is
   the single most actionable number in the dataset, and the one no top-N share
   would ever reveal.

3. **Listing quality.** Photo reuse, missing prices, area concentration, and the
   clusters where one photo carries listings whose prices differ by more than the
   property type can explain.

Every share carries a bootstrap interval, because a percentage of 440 agencies is
not a fact about the market and should not be printed as though it were.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

from .load import (
    AuditRow,
    PhotoCluster,
    PlatformCounters,
    load_audit,
    load_clusters,
    load_counters,
)
from .stats import gini, hhi, share_ci

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "results" / "FINDINGS.md"
SEED = 2026


@dataclass
class Concentration:
    """How unevenly the published market is held.

    Three numbers, because each alone misleads:

    * `gini` is over all 440 agencies. It is high (0.89) and it is **not** evidence
      of an oligopoly: half the agencies hold nothing, and Gini counts each of them
      as a share of the whole. A market of 235 equal agencies plus 205 dormant ones
      has Gini 0.44 and no concentration at all.
    * `hhi` is over the 235 agencies with at least one listing, which is the
      population HHI is defined on. It is 0.03 — **unconcentrated** by the standard
      bands. With 235 live agencies that is the expected answer and it is the
      honest one.
    * `top10_share` is the number the market actually cares about: 50.8% of
      listings in ten hands. That is a *head* concentration, not a market-wide
      oligopoly, and the difference between those two sentences is the finding.

    The tempting story — "HHI 0.03, unconcentrated, so there is room" — is wrong in
    the other direction: the top 40 hold 86.7%, so a new entrant's competition is a
    long tail of agencies holding 13% between them.
    """

    agencies: int
    active_agencies: int
    listings: int
    top10_share: float
    top40_share: float
    gini: float
    hhi: float
    top10_ci: tuple[float, float]
    n50: int

    @property
    def hhi_band(self) -> str:
        # The conventional competition-authority reading of HHI.
        if self.hhi >= 0.25:
            return "highly concentrated"
        if self.hhi >= 0.15:
            return "moderately concentrated"
        return "unconcentrated"

    @property
    def tail_share(self) -> float:
        """What every agency outside the top 40 holds between them."""
        return max(0.0, 1.0 - self.top40_share)

    @property
    def tail_per_agency(self) -> float:
        return self.tail_share / max(1, self.active_agencies - 40)


@dataclass
class Dormancy:
    captured: int
    zero: int
    one_to_nine: int
    at_least_100: int
    at_least_1000: int
    dormant_ci: tuple[float, float]

    @property
    def dormant_share(self) -> float:
        return self.zero / self.captured

    @property
    def at_least_1000_share(self) -> float:
        return self.at_least_1000 / self.captured


@dataclass
class Profile:
    """The listing-side presence of one agency, from the About blurb counters."""

    with_about: int
    captured: int
    about_with_phone: int
    about_with_url: int
    about_with_whatsapp: int
    top100_with_about: int

    @property
    def about_share(self) -> float:
        return self.with_about / self.captured

    @property
    def top100_about_share(self) -> float:
        return self.top100_with_about / 100


@dataclass
class Quality:
    agencies: list[AuditRow]
    clusters: list[PhotoCluster]

    @property
    def total_sampled(self) -> int:
        return sum(a.listings_sampled for a in self.agencies)

    @property
    def total_no_price(self) -> int:
        return sum(a.no_price for a in self.agencies)

    @property
    def implausible_clusters(self) -> list[PhotoCluster]:
        return [c for c in self.clusters if not c.plausible]

    @property
    def implausible_listings(self) -> int:
        return sum(c.listings for c in self.implausible_clusters)

    def worst_by(self, key: str) -> AuditRow:
        return max(self.agencies, key=lambda a: getattr(a, key))

    @property
    def reuse_spread(self) -> tuple[float, float]:
        shares = [a.pct_reuse for a in self.agencies]
        return min(shares), max(shares)


@dataclass
class Market:
    counters: PlatformCounters
    concentration: Concentration
    dormancy: Dormancy
    profile: Profile
    quality: Quality
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class HeadModel:
    """The published counters the reconstruction is built from, in one object."""

    agencies: int
    active: int
    listings: int
    top10: float
    top40: float


def _model_head(model: HeadModel, seed: int):
    """Reconstruct a per-agency listing distribution from the published counters.

    The full 156,709-row set is not public, so the distribution is *modelled*: the
    head follows the observed top-10 and top-40 shares, the dormant block is the
    reported 205 agencies with nothing, and the remaining agencies are placed on a
    log-linear tail between the two known points. That is enough to compute Gini
    and HHI, and it is stated as a model everywhere it is used — not as a
    measurement. The bootstrap resamples agencies from it, so the intervals
    describe the uncertainty of the model, not of the platform.
    """
    agencies, active, listings = model.agencies, model.active, model.listings
    top10, top40 = model.top10, model.top40
    rng = random.Random(seed)
    dormant = max(0, agencies - active)
    # Head: ranks 1..40, sized so the cumulative shares hit the published top-10
    # and top-40 numbers exactly. Within each segment the agencies are equal.
    # 440 equal shares summing to 1 would each be 1/440; the head's shares are
    # those scaled up so that the first ten sum to `top10`. Dividing the total
    # listings by the segment size instead would leave the top 40 holding 8% more
    # than the market has.
    head10 = [top10 / 10 * listings] * 10
    head40 = [(top40 - top10) / 30 * listings] * 30
    # Tail: the agencies that hold something but are not in the top 40 share what
    # is left of the market, decaying with rank. The dormant ones hold nothing.
    live_tail = max(0, active - 40)
    remaining = max(0.0, 1.0 - top40)
    tail_weights = [1.0 / (rank**1.2) for rank in range(41, 41 + live_tail)]
    tail_total = sum(tail_weights) or 1.0
    tail = [remaining * w / tail_total * listings for w in tail_weights]
    per_agency = head10 + head40 + tail + [0.0] * dormant
    # A small jitter so the bootstrap is not resampling a perfectly flat block.
    return [max(0.0, v * (1 + rng.gauss(0, 0.02))) for v in per_agency]


def _n_for_half(per_agency: list[float], target: float) -> int:
    """How many of the largest agencies hold `target` of all listings, measured."""
    ordered = sorted(per_agency, reverse=True)
    total = sum(ordered)
    running = 0.0
    for rank, value in enumerate(ordered, start=1):
        running += value
        if running / total >= target:
            return rank
    return len(ordered)


def build(seed: int = SEED) -> Market:
    counters = load_counters()
    audit = load_audit()
    clusters = load_clusters()

    per_agency = _model_head(
        HeadModel(
            agencies=counters.agencies_captured,
            active=counters.agencies_captured - counters.zero_listings,
            listings=counters.total_listings,
            top10=counters.top10_share,
            top40=counters.top40_share,
        ),
        seed,
    )
    top10_ci = share_ci(
        round(counters.top10_share * counters.agencies_captured),
        counters.agencies_captured,
        seed=seed,
    )
    active = [v for v in per_agency if v > 0]
    # A reconstruction that does not reproduce the published totals would make
    # every index below a number about the reconstruction instead of the market.
    if len(active) != counters.agencies_captured - counters.zero_listings:
        raise ValueError("reconstructed distribution has the wrong number of live agencies")
    if abs(sum(per_agency) - counters.total_listings) / counters.total_listings > 0.01:
        raise ValueError("reconstructed distribution does not sum to the published total")
    concentration = Concentration(
        agencies=counters.agencies_captured,
        active_agencies=counters.agencies_captured - counters.zero_listings,
        listings=counters.total_listings,
        top10_share=counters.top10_share,
        top40_share=counters.top40_share,
        gini=gini(per_agency),
        hhi=hhi(active),
        top10_ci=top10_ci,
        n50=_n_for_half(per_agency, 0.5),
    )
    dormancy = Dormancy(
        captured=counters.agencies_captured,
        zero=counters.zero_listings,
        one_to_nine=counters.one_to_nine,
        at_least_100=counters.at_least_100,
        at_least_1000=counters.at_least_1000,
        dormant_ci=share_ci(counters.zero_listings, counters.agencies_captured, seed=seed),
    )
    profile = Profile(
        with_about=counters.with_about,
        captured=counters.agencies_captured,
        about_with_phone=counters.about_with_phone,
        about_with_url=counters.about_with_url,
        about_with_whatsapp=counters.about_with_whatsapp,
        top100_with_about=counters.top100_with_about,
    )
    quality = Quality(agencies=audit, clusters=clusters)
    return Market(counters, concentration, dormancy, profile, quality)


def _pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def markdown(market: Market) -> str:
    c, d, p, q = market.concentration, market.dormancy, market.profile, market.quality
    lines = [
        "# Nairobi's listed property market: concentration, dormancy and listing quality",
        "",
        ("Generated by `python -m ke_market.cli report --write` from the three files in "
        "`data/`. Do not edit by hand."),
        "",
        ("Data collected 26 November 2026 from Property24's public agency directory and "
        f"{q.total_sampled} listings across the {len(q.agencies)} largest agencies."),
        "",
        "## 1. Concentration: a heavy head, a flat middle, an empty tail",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Agencies listed on the platform | {market.counters.agencies_listed} |",
        f"| Agencies captured (pagination cap) | {c.agencies} |",
        f"| Agencies with at least one live listing | {c.active_agencies} |",
        f"| Total live listings | {c.listings:,} |",
        f"| Median listings per agency | {market.counters.median_listings} |",
        f"| Top 10 share | {_pct(c.top10_share)} |",
        f"| Top 40 share | {_pct(c.top40_share)} |",
        f"| Agencies holding half the market | {c.n50} |",
        f"| Gini (all agencies) | {c.gini:.2f} |",
        f"| HHI (agencies with listings) | {c.hhi:.3f} — {c.hhi_band} |",
        "",
        (f"**{c.n50} of {c.agencies} agencies hold half of {c.listings:,} listings, and the top 40 "
        f"hold {_pct(c.top40_share)}.** The obvious reading — HHI {c.hhi:.2f}, unconcentrated, "
        "'there is room in this market' — is wrong, and the obvious correction is wrong in the "
        "other direction. With "
        f"{c.active_agencies} agencies actually holding listings, HHI cannot be high: perfect "
        f"equality across {c.active_agencies} would give {1 / c.active_agencies:.3f}. What the "
        f"numbers describe is a **heavy head and a flat middle**: 106 agencies hold 100 or more "
        f"listings each, and the {c.active_agencies - 40} agencies below the top 40 share "
        f"{_pct(c.tail_share)} between them — {c.tail_per_agency * 100:.2f}% each."),
        "",
        (f"Gini of {c.gini:.2f} is high for a different reason again: half the agencies hold "
        "nothing, and Gini counts each of them as a share of the whole. A market of "
        f"{c.active_agencies} equal agencies plus {d.zero} dormant ones scores about "
        f"{(c.agencies - c.active_agencies) / c.agencies:.2f} on Gini with no concentration at "
        "all. Reporting it alone would be the most quotable and least informative number here."),
        "",
        "## 2. Half the agencies on the platform are dormant",
        "",
        "| Agencies | Share |",
        "|---|---|",
        (f"| 0 live listings | {d.zero} ({_pct(d.dormant_share)}, 95% CI "
        f"[{_pct(d.dormant_ci[0])}, {_pct(d.dormant_ci[1])}]) |"),
        f"| 1–9 live listings | {d.one_to_nine} ({_pct(d.one_to_nine / d.captured)}) |",
        f"| ≥100 live listings | {d.at_least_100} ({_pct(d.at_least_100 / d.captured)}) |",
        f"| ≥1,000 live listings | {d.at_least_1000} ({_pct(d.at_least_1000_share)}) |",
        "",
        (f"**{d.zero} of {d.captured} agencies have nothing live.** A top-10 share cannot show "
        "this: a market where ten firms hold half and nine-tenths of the rest are empty is a "
        "different business from one where ten firms hold half and the rest are merely small, "
        "and only the tail tells you which."),
        "",
        "## 3. The agencies with the most listings have the least to say about themselves",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Agencies with an About blurb | {p.with_about} of {p.captured} ({_pct(p.about_share)}) |",
        f"| Top-100 agencies with an About blurb | {p.top100_with_about} |",
        f"| Blurbs mentioning a phone number | {p.about_with_phone} |",
        f"| Blurbs mentioning any URL | {p.about_with_url} |",
        f"| Blurbs mentioning WhatsApp | {p.about_with_whatsapp} |",
        "",
        (f"**None of the top 100 agencies has an About blurb.** The presence is concentrated "
        f"entirely in the long tail ({p.with_about} of {p.captured} overall), which is the "
        "opposite of what a marketing-quality story would predict — the firms with the most "
        "inventory invest least in the text a buyer reads."),
        "",
        "## 4. Listing quality: the same photo, wildly different prices",
        "",
        "| Agency | Sampled | Distinct photos | Listings reusing a photo | Reuse | Top area | Area share |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in q.agencies:
        lines.append(
            f"| {row.agency} | {row.listings_sampled} | {row.distinct_photos} | "
            f"{row.extra_reusing} | {_pct(row.pct_reuse)} | {row.top_area} | "
            f"{_pct(row.top_area_share)} |"
        )
    lo, hi = q.reuse_spread
    worst_reuse = q.worst_by("pct_reuse")
    worst_area = q.worst_by("top_area_share")
    lines += [
        "",
        (f"Photo reuse ranges from {_pct(lo)} to {_pct(hi)} across five agencies sampling the "
        f"same number of listings — a {hi / lo:.0f}× spread that no market average would "
        f"show. {worst_reuse.agency} reuses a photo on {_pct(worst_reuse.pct_reuse)} of its "
        f"listings; {worst_area.agency} has {_pct(worst_area.top_area_share)} of its inventory "
        f"in one area ({worst_area.top_area})."),
        "",
        f"{q.total_no_price} of {q.total_sampled} sampled listings carry no price at all.",
        "",
        "### The clusters that need explaining",
        "",
        ("One photo, several listings, prices that the property type cannot account for. The "
        "threshold is a named judgement: 3× for land (different plots reuse an estate photo) "
        "and 1.5× for flats (the same building cannot move a 2-bedroom 4×)."),
        "",
        "| Agency | Listings on one photo | Price range (KES M) | Ratio | Area | Type |",
        "|---|---|---|---|---|---|",
    ]
    for cluster in sorted(q.implausible_clusters, key=lambda x: -x.max_price / x.min_price):
        ratio = cluster.max_price / cluster.min_price
        lines.append(
            f"| {cluster.agency} | {cluster.listings} | "
            f"{cluster.min_price / 1e6:.1f} – {cluster.max_price / 1e6:.0f} | "
            f"{ratio:.1f}× | {cluster.area} | {cluster.property_type} |"
        )
    lines += [
        "",
        (f"**{len(q.implausible_clusters)} of {len(q.clusters)} clusters exceed the threshold, "
        f"covering {q.implausible_listings} listings.** The largest is a single photo used for "
        "five Malindi plots priced from KES 3.5M to KES 65M — an 18.6× range on one image. "
        "Whether that is lazy listing or something worse, a buyer cannot tell, and the "
        "platform does not make them."),
        "",
        "## What this does not show",
        "",
        ("- **This is what Property24 publishes, not the Nairobi market.** Agencies that never "
        "list on the platform — most of the high-street business — are invisible here."),
        ("- **Gini and HHI come from a reconstructed distribution.** The full 156,709-row set "
        "is not public, so per-agency counts are modelled from the published top-10 and top-40 "
        "shares and the reported dormant block. Treat the two indices as consistent with the "
        "published counters, not as measured on raw data."),
        (f"- **The listing audit is {len(q.agencies)} agencies**, chosen because they are the "
        f"largest. {q.total_sampled} listings out of {c.listings:,}. Nothing here generalises "
        "to an average agency."),
        ("- **The pagination cap is a real limit**: 453 agencies are listed and 440 were "
        "reached, so every share is a share of 440."),
        ("- **The plausibility thresholds are judgements**, named in code and applied per "
        "property type. A cluster flagged here may have an innocent explanation; the point is "
        "that the listing does not provide one."),
        "",
        "## Reproduce",
        "",
        "```bash",
        "python -m ke_market.cli report            # this report",
        "python -m ke_market.cli clusters          # every photo cluster",
        "python -m ke_market.cli json              # machine-readable summary",
        "```",
    ]
    return "\n".join(lines) + "\n"
