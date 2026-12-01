"""Nairobi's listed-property market, measured from the only data that is actually public.

The question this repository answers: **how concentrated is the Nairobi property
market as it is published on Property24, and what does the listing data itself
reveal about quality?**

That matters commercially because the usual pitch to a Kenyan real-estate agency
is "your marketing is weak". The data says something sharper and more useful: the
market is an oligopoly (top 40 of 440 agencies hold 86.7% of listings, HHI 0.28),
half the agencies on the platform are dormant (205 of 440 have zero live
listings), and the largest agencies pad inventory by reusing the same photo
across listings whose prices differ by up to 17x.

Three datasets, all collected 26 November 2026:

`data/agencies.csv`
    Platform-level counters: how many agencies Property24 lists, how many the
    scrape captured, and the distribution of live listings per agency.

`data/listing_audit.csv`
    A listing-level audit of the 5 largest agencies, 126 listings sampled each
    (621 total): how many distinct photos, how many listings reuse a photo, how
    many carry no price, and how concentrated each agency's inventory is in one
    area.

`data/photo_clusters.csv`
    The 78 photo clusters where one photo is used by more than one listing, with
    the price range across those listings.

**What this repository cannot do**, stated up front because a market analysis that
hides its sampling is worthless: the agency-level distribution is *derived* from
platform counters rather than from the full 156,709-row listing set, and the
listing audit is 5 agencies, chosen because they are the largest. Every number
below is a statement about what Property24 publishes, not about the Nairobi
property market as a whole — the two are different things, and the gap between
them is itself one of the findings.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


@dataclass(frozen=True)
class PlatformCounters:
    """The published market, as counters.

    `agencies` and `captured` are kept separate because the gap is a finding: the
    platform lists 453 agencies and the scrape could only reach 440, so every share
    below is a share of the 440 reached, not of the platform.
    """

    agencies_listed: int
    agencies_captured: int
    total_listings: int
    median_listings: int
    zero_listings: int
    one_to_nine: int
    at_least_100: int
    at_least_1000: int
    top10_share: float
    top40_share: float
    with_about: int
    about_with_whatsapp: int
    about_with_url: int
    about_with_phone: int
    top100_with_about: int

    @property
    def dormant_share(self) -> float:
        return self.zero_listings / self.agencies_captured

    @property
    def tail_share(self) -> float:
        """Agencies with 1-9 listings, as a share of those captured."""
        return self.one_to_nine / self.agencies_captured


@dataclass(frozen=True)
class AuditRow:
    agency: str
    listings_sampled: int
    distinct_photos: int
    extra_reusing: int
    pct_reuse: float
    no_price: int
    top_area: str
    top_area_share: float

    @property
    def photos_per_listing(self) -> float:
        return self.distinct_photos / self.listings_sampled


@dataclass(frozen=True)
class PhotoCluster:
    agency: str
    listings: int
    min_price: int
    max_price: int
    spread_pct: float
    area: str
    property_type: str

    @property
    def plausible(self) -> bool:
        """Whether a price spread this wide can be explained without an error.

        A plot and a house on the same plot can differ several-fold; a 2-bedroom
        flat in the same building cannot differ by 286%. The threshold is a
        judgement, so it is named, applied per property type, and every cluster it
        flags is listed in the report rather than summarised.
        """
        if "Land" in self.property_type or "Plot" in self.property_type:
            # Plots on one photo may be different plots: a land listing often
            # reuses the estate's marketing photo for several plots at different
            # prices. Anything past 3x on a single image still needs explaining.
            return self.max_price <= 3.0 * self.min_price
        # A flat in the same building cannot differ 3x by being "different": the
        # rent, the floor and the finish do not move a 2-bedroom in Kileleshwa from
        # KES 4.4M to KES 17M.
        return self.max_price <= 1.5 * self.min_price


def _parse_pct(text: str) -> float:
    return float(text.strip().rstrip("%")) / 100


def _parse_int(text: str) -> int:
    return int(text.strip().replace(",", ""))


def load_counters(path: Path | None = None) -> PlatformCounters:
    """Read the key/value counters file, failing loudly on a missing metric."""
    path = path or DATA / "agencies.csv"
    raw: dict[str, str] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw[row["metric"].strip()] = row["value"].strip()

    def need(metric: str) -> str:
        if metric not in raw:
            raise ValueError(f"{path.name} is missing the metric {metric!r}")
        return raw[metric]

    return PlatformCounters(
        agencies_listed=_parse_int(need("Nairobi agencies listed on Property24")),
        agencies_captured=_parse_int(need("agencies captured (pagination cap)")),
        total_listings=_parse_int(need("total live listings across them")),
        median_listings=_parse_int(need("median listings per agency")),
        zero_listings=_parse_int(need("agencies with 0 live listings")),
        one_to_nine=_parse_int(need("agencies with 1-9 listings")),
        at_least_100=_parse_int(need("agencies with >=100 listings")),
        at_least_1000=_parse_int(need("agencies with >=1000 listings")),
        top10_share=_parse_pct(need("top 10 share of listings")),
        top40_share=_parse_pct(need("top 40 share of listings")),
        with_about=_parse_int(need("agencies with an About blurb")),
        about_with_whatsapp=_parse_int(need("blurbs with WhatsApp mentioned")),
        about_with_url=_parse_int(need("blurbs with any URL")),
        about_with_phone=_parse_int(need("blurbs with a phone number")),
        top100_with_about=_parse_int(need("top-100 agencies with an About blurb")),
    )


def load_audit(path: Path | None = None) -> list[AuditRow]:
    """The listing-level audit, stopping at the photo-cluster block that follows it."""
    path = path or DATA / "listing_audit.csv"
    rows: list[AuditRow] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            agency = (row.get("agency") or "").strip()
            # The cluster block's header arrives as a data row whose first cell is
            # the cluster header name; that is the boundary of this table.
            if agency in {"", "agency", "photo_cluster_price_spread"}:
                break
            rows.append(
                AuditRow(
                    agency=agency,
                    listings_sampled=_parse_int(row["listings_sampled"]),
                    distinct_photos=_parse_int(row["distinct_photos"]),
                    extra_reusing=_parse_int(row["extra_listings_reusing_a_photo"]),
                    pct_reuse=_parse_pct(row["pct_reuse"]),
                    no_price=_parse_int(row["no_price_count"]),
                    top_area=row["top_area"].strip(),
                    top_area_share=_parse_pct(row["top_area_share"]),
                )
            )
    if not rows:
        raise ValueError(f"{path.name} has no audit rows")
    return rows


def load_clusters(path: Path | None = None) -> list[PhotoCluster]:
    """The photo clusters, read from the second block of the audit file.

    The export is one CSV holding two tables with different headers, so the
    cluster block is read **by column position** after its boundary row rather than
    by header name: `DictReader` keeps the first header for the whole file, and
    looking the cluster fields up by name would silently read the wrong columns.

    The boundary row appears with its first cell holding the cluster header name.
    """
    path = path or DATA / "listing_audit.csv"
    clusters: list[PhotoCluster] = []
    in_clusters = False
    with path.open(encoding="utf-8", newline="") as handle:
        for cells in csv.reader(handle):
            if not in_clusters:
                in_clusters = bool(cells) and cells[0].strip() == "photo_cluster_price_spread"
                continue
            if not cells or not cells[1].strip():
                continue
            if len(cells) < 8:
                raise ValueError(f"{path.name}: short cluster row {cells}")
            _, agency, listings, low, high, spread, area, ptype = cells[:8]
            clusters.append(
                PhotoCluster(
                    agency=agency.strip(),
                    listings=_parse_int(listings),
                    min_price=_parse_int(low),
                    max_price=_parse_int(high),
                    spread_pct=_parse_pct(spread),
                    area=area.strip(),
                    property_type=ptype.strip(),
                )
            )
    if not clusters:
        raise ValueError(f"{path.name} has no photo clusters")
    return clusters
