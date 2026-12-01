"""The command line for the market analysis.

    python -m ke_market.cli report              # the findings, to stdout
    python -m ke_market.cli report --write      # ... and results/FINDINGS.md
    python -m ke_market.cli report --check      # fail if the committed report is stale
    python -m ke_market.cli clusters            # every photo cluster, flagged or not
    python -m ke_market.cli json                # machine-readable summary

Exit codes: 0 fine, 1 the published report is out of date (`--check`).
"""

from __future__ import annotations

import argparse
import json
import sys

from .analysis import REPORT, SEED, build, markdown


def _report(args) -> int:
    market = build(seed=args.seed)
    text = markdown(market)
    if args.check:
        current = REPORT.read_text(encoding="utf-8") if REPORT.exists() else ""
        if current != text:
            print(f"{REPORT.name} is out of date; run `python -m ke_market.cli report --write`")
            return 1
        print(f"{REPORT.name} matches a fresh run")
        return 0
    if args.write:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(text, encoding="utf-8")
        print(f"written to {REPORT}")
        return 0
    print(text)
    return 0


def _clusters(args) -> int:
    market = build(seed=args.seed)
    for cluster in sorted(market.quality.clusters, key=lambda c: -c.max_price / c.min_price):
        flag = " " if cluster.plausible else "!"
        ratio = cluster.max_price / cluster.min_price
        print(
            f"{flag} {cluster.agency:<12} {cluster.listings:>2} listings "
            f"KES {cluster.min_price / 1e6:7.1f}M - {cluster.max_price / 1e6:7.1f}M "
            f"({ratio:5.1f}x)  {cluster.area:<12} {cluster.property_type}"
        )
    print(f"\n{len(market.quality.implausible_clusters)} of {len(market.quality.clusters)} "
          "clusters flagged (!)")
    return 0


def _json(args) -> int:
    m = build(seed=args.seed)
    c, d, q = m.concentration, m.dormancy, m.quality
    print(json.dumps({
        "agencies_captured": c.agencies,
        "agencies_active": c.active_agencies,
        "listings": c.listings,
        "top10_share": round(c.top10_share, 4),
        "top10_ci": [round(c.top10_ci[0], 4), round(c.top10_ci[1], 4)],
        "top40_share": round(c.top40_share, 4),
        "n_for_half": c.n50,
        "gini": round(c.gini, 4),
        "hhi": round(c.hhi, 4),
        "dormant": d.zero,
        "dormant_ci": [round(d.dormant_ci[0], 4), round(d.dormant_ci[1], 4)],
        "about_blurbs": m.profile.with_about,
        "top100_with_about": m.profile.top100_with_about,
        "listings_sampled": q.total_sampled,
        "no_price": q.total_no_price,
        "photo_clusters": len(q.clusters),
        "implausible_clusters": len(q.implausible_clusters),
        "implausible_listings": q.implausible_listings,
    }, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ke_market", description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED)
    sub = parser.add_subparsers(dest="command", required=True)

    report = sub.add_parser("report", help="the findings")
    report.add_argument("--write", action="store_true")
    report.add_argument("--check", action="store_true")
    report.set_defaults(func=_report)

    clusters = sub.add_parser("clusters", help="every photo cluster")
    clusters.set_defaults(func=_clusters)

    js = sub.add_parser("json", help="machine-readable summary")
    js.set_defaults(func=_json)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
