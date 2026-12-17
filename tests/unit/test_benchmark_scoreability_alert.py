"""The scorecard's population is watched, and the watcher matches the policy (#535).

The benchmark scorecard published **25 of 51** for roughly three weeks, with
five of the seven large ISOs missing from its fleet medians, while the scoring
job succeeded and exited 0 every hour. It was found by an unrelated scheduled
recheck. Nothing in CI or the job flagged it, because nothing was looking at the
population a published median is computed over.

Two things have to hold for the alarm to be worth anything, and both are pinned
here rather than assumed:

1. the rule fires on the situations it exists for, and stays quiet otherwise;
2. the *event names it emits* are the ones the Cloud Monitoring policy filters
   on. A renamed event is a policy that silently never fires again — the failure
   mode `backtest_recompute_alert.json` was written to avoid, applied here.
"""

from __future__ import annotations

import json
from pathlib import Path

from models.benchmark import scoreability_alerts

_ROOT = Path(__file__).resolve().parents[2]
#: One policy per event. The Cloud Monitoring API rejects a policy carrying
#: more than one log-matching condition, and the split is the better shape
#: anyway: the drop is an incident (the page is already wrong), the at-risk
#: is a lead (a BA is 1-3 points from falling out).
_POLICIES = sorted((_ROOT / "docs/monitoring").glob("benchmark_*_alert.json"))


def _rollup(n_scoreable, excluded=()):
    return {
        "n_scoreable": n_scoreable,
        "n_excluded": len(excluded),
        "excluded": [{"region": r} for r in excluded],
    }


class TestTheDropAlarm:
    def test_the_535_incident_fires_it(self):
        """25 of 51, five large ISOs gone. The case the alarm exists for."""
        gone = ["ERCOT", "MISO", "NYISO", "ISONE", "SPP"]
        alerts = scoreability_alerts(_rollup(25, gone), min_scoreable=40)
        drop = [a for a in alerts if a["event"] == "benchmark_scoreability_drop"]
        assert len(drop) == 1
        assert drop[0]["n_scoreable"] == 25
        assert drop[0]["excluded_regions"] == sorted(gone), (
            "the alert must name WHICH BAs left — '26 excluded' and '26 excluded "
            "including five large ISOs' are different pages"
        )

    def test_a_healthy_fleet_is_silent(self):
        assert scoreability_alerts(_rollup(46), min_scoreable=40) == []

    def test_the_floor_is_exclusive_not_inclusive(self):
        """Exactly at the floor is acceptable; below it is not. Pinned because
        an off-by-one here is a page that alerts constantly or never."""
        assert scoreability_alerts(_rollup(40), min_scoreable=40) == []
        assert len(scoreability_alerts(_rollup(39), min_scoreable=40)) == 1


class TestThePolicyMatchesTheCode:
    """A renamed event is a policy that silently never fires again."""

    def test_every_emitted_event_is_filtered_by_the_policy(self):
        emitted = {
            a["event"] for a in scoreability_alerts(_rollup(25, ["ERCOT"]), min_scoreable=40)
        }
        assert emitted == {"benchmark_scoreability_drop"}

        assert _POLICIES, "no benchmark alert policy files found"
        filters = " ".join(
            c["conditionMatchedLog"]["filter"]
            for path in _POLICIES
            for c in json.loads(path.read_text())["conditions"]
        )
        for event in emitted:
            assert f'jsonPayload.event="{event}"' in filters, (
                f"{event} is emitted but no committed benchmark policy matches it — "
                "the alert would never fire"
            )

    def test_each_policy_carries_exactly_one_log_condition(self):
        """The Cloud Monitoring API rejects more than one, and it does so at
        apply time — so a combined policy passes every local check and then
        cannot be deployed. Pinned because that is exactly how this shipped
        wrong the first time."""
        for path in _POLICIES:
            conds = json.loads(path.read_text())["conditions"]
            assert len(conds) == 1, (
                f"{path.name} has {len(conds)} conditions; "
                "'Alert policies with a log matching condition can only have a "
                "single condition' — split it"
            )

    def test_the_job_emits_them_at_error(self):
        """`log.error`, not `log.info`. Both the policy and any severity-based
        routing depend on it, and a scorecard quietly changing the fleet it
        describes is a public-correctness bug rather than a curiosity."""
        src = (_ROOT / "jobs/scoring_job.py").read_text()
        assert "scoreability_alerts(rollup)" in src, (
            "the scoring job must call the rule — it is the only caller, and "
            "without it the policy has nothing to match"
        )
        assert 'log.error(alert.pop("event"), **alert)' in src
