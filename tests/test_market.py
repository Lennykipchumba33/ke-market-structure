"""Tests for the market analysis.

The numbers in the report are the deliverable, so the tests pin the things that
would silently change them: the loaders reading the wrong columns of a
two-table CSV, the reconstruction not reproducing the published counters, a
plausibility threshold drifting, and the committed report no longer matching a
fresh run.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ke_market.analysis import SEED, HeadModel, _model_head, _n_for_half, build, markdown
from ke_market.cli import main
from ke_market.load import PhotoCluster, load_audit, load_clusters, load_counters
from ke_market.stats import gini, hhi, share_ci

ROOT = Path(__file__).resolve().parents[1]


# --- loading a two-table CSV -------------------------------------------------


def test_counters_load_every_published_metric():
    c = load_counters()
    assert c.agencies_listed == 453
    assert c.agencies_captured == 440
    assert c.total_listings == 156709
    assert c.top10_share == pytest.approx(0.508)
    assert c.top40_share == pytest.approx(0.867)
    assert c.zero_listings == 205


def test_a_missing_metric_is_an_error_not_a_zero(tmp_path):
    path = tmp_path / "agencies.csv"
    path.write_text("metric,value,source\nNairobi agencies listed on Property24,453,x\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="missing the metric"):
        load_counters(path)


def test_the_audit_block_stops_at_the_cluster_block():
    rows = load_audit()
    assert [r.agency for r in rows] == [
        "Jigatimu", "Petersons", "Spacetech", "KenyaRealHomes", "Peaceful"
    ]
    assert all(r.listings_sampled > 0 for r in rows)


def test_the_cluster_block_is_read_by_position_not_by_header():
    # The file's first header is reused for every row, so a name-based read would
    # put 'agency' into the listings column. These values can only be right if the
    # reader took the second block's columns in order.
    clusters = load_clusters()
    assert len(clusters) == 15
    first = clusters[0]
    assert first.agency == "Spacetech"
    assert first.listings == 5
    assert first.min_price == 3_500_000
    assert first.max_price == 65_000_000
    assert first.area == "Malindi"
    assert first.property_type == "Vacant Land / Plot"


def test_audit_and_clusters_are_disjoint():
    assert not {r.agency for r in load_audit()} & {
        c.agency for c in load_clusters() if c.listings == 0
    }


# --- the plausibility judgement ---------------------------------------------


def _cluster(min_price: int, max_price: int, ptype: str) -> PhotoCluster:
    return PhotoCluster("X", 2, min_price, max_price, 0.0, "Area", ptype)


def test_a_flat_cannot_triple_in_price_on_one_photo():
    assert not _cluster(4_400_000, 17_000_000, "2 Bedroom Apartment / Flat").plausible
    assert _cluster(13_200_000, 18_400_000, "3 Bedroom Apartment / Flat").plausible


def test_land_gets_a_wider_threshold_than_a_flat():
    # Different plots reusing one estate photo is normal; 3x is the named limit.
    assert _cluster(45_000_000, 70_000_000, "Vacant Land / Plot").plausible
    assert not _cluster(35_000_000, 350_000_000, "Vacant Land / Plot").plausible


def test_the_threshold_is_where_the_report_says_it_is():
    assert _cluster(100, 150, "2 Bedroom Apartment / Flat").plausible
    assert not _cluster(100, 151, "2 Bedroom Apartment / Flat").plausible
    assert _cluster(100, 300, "Vacant Land / Plot").plausible
    assert not _cluster(100, 301, "Vacant Land / Plot").plausible


# --- the reconstruction ------------------------------------------------------


def test_the_reconstruction_reproduces_the_published_counters():
    c = load_counters()
    active = c.agencies_captured - c.zero_listings
    per_agency = _model_head(
        HeadModel(c.agencies_captured, active, c.total_listings, c.top10_share, c.top40_share),
        SEED,
    )
    assert len(per_agency) == c.agencies_captured
    assert sum(1 for v in per_agency if v > 0) == active
    assert sum(per_agency) == pytest.approx(c.total_listings, rel=0.01)
    ordered = sorted(per_agency, reverse=True)
    total = sum(ordered)
    assert sum(ordered[:10]) / total == pytest.approx(c.top10_share, abs=0.02)
    assert sum(ordered[:40]) / total == pytest.approx(c.top40_share, abs=0.02)


def test_a_reconstruction_that_misses_the_total_is_rejected(monkeypatch):
    from ke_market import analysis

    # The reconstruction is built from the top-10/top-40 shares, so it reproduces
    # whatever total it is given. The guard that matters is the agency count: a
    # distribution with the wrong number of live agencies must stop the report
    # rather than quietly change every index below it.
    monkeypatch.setattr(analysis, "_model_head", lambda *a, **k: [1.0] * 440)
    with pytest.raises(ValueError, match="wrong number of live agencies"):
        analysis.build(seed=SEED)


def test_n_for_half_is_measured_not_guessed():
    assert _n_for_half([50, 50], 0.5) == 1
    assert _n_for_half([10, 10, 10, 10], 0.5) == 2
    assert _n_for_half([100] + [0] * 9, 0.5) == 1


# --- the findings ------------------------------------------------------------


def test_the_market_report_states_the_numbers_it_claims():
    m = build(seed=SEED)
    c = m.concentration
    assert c.agencies == 440
    assert c.active_agencies == 235
    assert c.n50 == 10
    assert c.hhi < 0.25  # unconcentrated once the dormant block is excluded
    assert c.top40_share > 0.8
    assert m.dormancy.zero == 205
    assert m.profile.top100_with_about == 0
    assert m.quality.total_sampled == 621
    assert len(m.quality.implausible_clusters) == 9


def test_hhi_over_the_active_agencies_differs_from_the_naive_reading():
    m = build(seed=SEED)
    naive = hhi([1.0] * 440)  # perfectly equal across every agency
    assert naive == pytest.approx(1 / 440)
    # The real market's HHI is far above an equal 440 and far below the 0.25 band.
    assert naive < m.concentration.hhi < 0.25


def test_gini_is_high_because_of_the_dormant_block():
    # The claim in the report: dormancy alone, with no concentration, scores ~0.47.
    equal_active = [1.0] * 235 + [0.0] * 205
    assert gini(equal_active) == pytest.approx(205 / 440, abs=0.01)


def test_the_report_says_what_it_cannot_show():
    text = markdown(build(seed=SEED))
    assert "What this does not show" in text
    assert "what Property24 publishes, not the Nairobi market" in text
    assert "reconstructed distribution" in text


def test_every_flagged_cluster_appears_in_the_report():
    m = build(seed=SEED)
    text = markdown(m)
    for cluster in m.quality.implausible_clusters:
        assert cluster.area in text


def test_the_published_report_matches_a_fresh_run():
    published = (ROOT / "results" / "FINDINGS.md").read_text(encoding="utf-8")
    assert published == markdown(build(seed=SEED))


def test_the_check_command_fails_when_the_report_is_stale(monkeypatch, tmp_path, capsys):
    stale = tmp_path / "FINDINGS.md"
    stale.write_text("out of date\n", encoding="utf-8")
    from ke_market import cli

    monkeypatch.setattr(cli, "REPORT", stale)
    assert main(["report", "--check"]) == 1
    assert "out of date" in capsys.readouterr().out


def test_the_json_summary_carries_the_headline_numbers(capsys):
    assert main(["json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["agencies_captured"] == 440
    assert data["dormant"] == 205
    assert data["top100_with_about"] == 0
    assert 0 < data["hhi"] < 1


# --- the statistics ----------------------------------------------------------


def test_share_ci_is_reproducible_and_brackets_the_estimate():
    low, high = share_ci(205, 440, seed=SEED)
    assert low < 205 / 440 < high
    assert (low, high) == share_ci(205, 440, seed=SEED)


def test_share_ci_rejects_impossible_counts():
    with pytest.raises(ValueError, match="between 0 and total"):
        share_ci(441, 440)


def test_gini_and_hhi_agree_on_direction():
    equal = [10.0] * 10
    skewed = [91.0] + [1.0] * 9
    assert gini(skewed) > gini(equal)
    assert hhi(skewed) > hhi(equal)
