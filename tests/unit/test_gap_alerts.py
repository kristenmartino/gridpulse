"""A forecast-gap notification is sent when a BA's state changes, once (#587).

In the production logs of 2026-12-09 to 12-16 the per-run event fired 121 times
for two outages. The requirement is wider than "fewer": an outage, its
worsening, the exclusion it causes and its recovery are different news, a
historical gap is none, and an older hole must never hide a new outage.

Tick sequences go through the real ``scoreability`` wherever the claim is about
the gate, so these do not only test payload dicts the author imagined.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from config import BENCHMARK_DF_GAP_WARN_HOURS as WARN
from models.benchmark import MAX_DF_GAP_HOURS as GATE
from models.benchmark import scoreability
from models.gap_alerts import gap_transitions, summarize_state
from tests.unit.test_benchmark import _Rec

_POLICY = (
    Path(__file__).resolve().parents[2] / "docs/monitoring/benchmark_df_gap_at_risk_alert.json"
)
_START = datetime(2026, 12, 1, tzinfo=UTC)


def _ts(hour: float) -> str:
    return (_START + timedelta(hours=hour)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _payload(region="SC", *, trailing, longest=None, published=0, reason=None):
    """``published`` is the hour offset of the newest published forecast."""
    longest = trailing if longest is None else longest
    if reason is None and longest is not None and longest > GATE:
        reason = "df-feed-gap"
    return {
        "region": region,
        "scoreable": reason is None,
        "reason": reason,
        "df_stale_hours": trailing,
        "df_longest_gap_hours": longest,
        "df_last_published_at": None if published is None else _ts(published),
    }


def _run(ticks, state=None):
    """Feed payload lists through consecutive runs; return what was sent."""
    sent = []
    state = {} if state is None else state
    for i, payloads in enumerate(ticks):
        events, state = gap_transitions(state, payloads)
        sent += [(i, e["region"], e["transition"]) for e in events]
    return sent, state


class TestOneOutage:
    def test_its_whole_life_is_four_notifications(self):
        dark = [[_payload(trailing=float(h))] for h in range(0, 300)]
        back = [[_payload(trailing=0.0, longest=299.0, published=300 + h)] for h in range(100)]
        sent, state = _run(dark + back)
        assert sent == [
            (120, "SC", "opened"),
            (144, "SC", "worsening"),
            (169, "SC", "excluded"),
            (300, "SC", "recovered"),
        ]
        assert summarize_state(state) == {"open": [], "historical": ["SC"], "excluded": ["SC"]}

    def test_the_warning_precedes_the_exclusion_through_the_real_gate(self):
        """Grow a hole one hour per run through ``scoreability`` itself."""

        def payload(gap):
            records = [_Rec(_ts(h), 900.0, 1000.0) for h in range(200)]
            records += [_Rec(_ts(h), float("nan"), 1000.0) for h in range(200, 200 + gap)]
            return {"region": "SC", **scoreability(records, "clean")}

        sent, _ = _run([[payload(gap)] for gap in range(int(GATE) + 30)])
        assert [t for _, _, t in sent] == ["opened", "worsening", "excluded"]
        opened, _, excluded = (tick for tick, _, _ in sent)
        assert excluded - opened >= 24, "under a day of lead time is too short to act on"

    def test_a_missed_run_still_reports_the_furthest_state(self):
        sent, _ = _run([[_payload(trailing=h)] for h in (100.0, 130.0, 160.0, 175.0)])
        assert [t for _, _, t in sent] == ["opened", "worsening", "excluded"]
        sent, _ = _run([[_payload(trailing=h)] for h in (100.0, 180.0)])
        assert [t for _, _, t in sent] == ["excluded"]

    def test_the_hole_ageing_out_ends_the_exclusion_silently(self):
        state = _run([[_payload(trailing=float(h))] for h in (100, 170)])[1]
        sent, state = _run(
            [
                [_payload(trailing=0.0, longest=170.0, published=171)],
                [_payload(trailing=0.0, longest=90.0, published=700)],
            ],
            state,
        )
        assert sent == [(0, "SC", "recovered")]
        assert state == {}


class TestHistoricalGaps:
    def test_a_closed_hole_never_notifies(self):
        """PSCO, 2026-12-16: trailing 0, longest 132, alerting every hour."""
        sent, state = _run(
            [[_payload("PSCO", trailing=0.0, longest=132.0, published=h)] for h in range(50)]
        )
        assert sent == []
        assert summarize_state(state)["historical"] == ["PSCO"]

    def test_a_new_outage_behind_an_older_hole_notifies(self):
        old = [[_payload("PSCO", trailing=0.0, longest=132.0)]]
        new = [[_payload("PSCO", trailing=float(h), longest=132.0)] for h in range(1, 131)]
        sent, _ = _run(old + new)
        assert sent == [(120, "PSCO", "opened")]

    def test_a_new_outage_in_an_already_excluded_ba_notifies(self):
        """The hole keeping the BA out is closed and the feed has died again. The
        stateless rule skipped every unscored BA, so this was silent."""
        old = [[_payload(trailing=0.0, longest=296.0)]]
        new = [[_payload(trailing=float(h), longest=296.0)] for h in range(1, 200)]
        state = {"SC": {"status": "historical", "excluded": True, "severity": 0}}
        sent, _ = _run(old + new, state)
        assert sent == [
            (120, "SC", "opened"),
            (144, "SC", "worsening"),
            (169, "SC", "worsening"),
        ]

    def test_an_outage_in_a_ba_short_on_paired_hours_notifies(self):
        """A dying feed can drop a BA below the paired-hours minimum first."""
        sent, _ = _run([[_payload(trailing=125.0, reason="insufficient-paired-hours")]])
        assert sent == [(0, "SC", "opened")]

    def test_a_broken_feed_ba_is_not_watched(self):
        assert _run([[_payload(trailing=400.0, reason="broken-feed")]]) == ([], {})


class TestRecoveryNeedsEvidence:
    def _open(self):
        return _run([[_payload(trailing=130.0, published=10)]])[1]

    def test_a_missing_payload_keeps_the_outage(self):
        sent, state = _run([[], [], [_payload(trailing=133.0, published=10)]], self._open())
        assert sent == []
        assert state["SC"]["status"] == "open"

    def test_a_smaller_gap_without_a_new_forecast_is_not_recovery(self):
        sent, state = _run([[_payload(trailing=5.0, published=10)]], self._open())
        assert sent == []
        assert state["SC"]["status"] == "open"

    def test_a_partial_backfill_is_not_recovery(self):
        """Later hours arrived but the feed is still 100h dark."""
        sent, state = _run([[_payload(trailing=100.0, published=40)]], self._open())
        assert sent == []
        assert state["SC"]["status"] == "open"

    def test_an_exclusion_is_reported_even_while_recovery_is_unproven(self):
        sent, state = _run([[_payload(trailing=100.0, longest=170.0, published=40)]], self._open())
        assert sent == [(0, "SC", "excluded")]
        assert state["SC"]["status"] == "open"

    def test_an_unknown_trailing_gap_is_not_recovery(self):
        sent, state = _run([[_payload(trailing=None, longest=130.0, published=10)]], self._open())
        assert sent == []
        assert state["SC"]["status"] == "open"

    def test_nothing_published_in_the_whole_window_is_the_worst_outage(self):
        """``scoreability`` reports None for both gaps here, which must not read
        as "no gap"."""
        records = [_Rec(_ts(h), float("nan"), 1000.0) for h in range(300)]
        dead = {"region": "SC", **scoreability(records, "clean")}
        assert dead["df_longest_gap_hours"] is None
        sent, state = _run([[dead], [dead]])
        assert sent == [(0, "SC", "excluded")]
        assert state["SC"]["status"] == "open"


class TestWithoutStoredState:
    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            (_payload(trailing=125.0), ["opened"]),
            (_payload(trailing=170.0), ["excluded"]),
            (_payload(trailing=296.0), []),
            (_payload(trailing=0.0, longest=296.0), []),
            (_payload(trailing=130.0, longest=296.0), ["opened"]),
            (_payload(trailing=0.0, longest=132.0), []),
        ],
        ids=[
            "open",
            "just-excluded",
            "long-excluded",
            "excluded-closed",
            "new-outage-old-hole",
            "historical",
        ],
    )
    def test_only_what_can_be_new_notifies(self, payload, expected):
        events, state = gap_transitions(None, [payload])
        assert [e["transition"] for e in events] == expected
        assert "SC" in state, "whatever was found must be on record for the next run"
        assert gap_transitions(state, [payload])[0] == [], "and must not repeat"

    def test_an_empty_state_is_not_a_missing_one(self):
        """``{}`` means nothing was open, so a long gap there IS news."""
        events, _ = gap_transitions({}, [_payload(trailing=296.0)])
        assert [e["transition"] for e in events] == ["excluded"]


def test_bas_are_independent():
    ticks = [
        [_payload("SC", trailing=120.0 + h), _payload("PSCO", trailing=100.0 + h)]
        for h in range(25)
    ]
    sent, _ = _run(ticks)
    assert sent == [(0, "SC", "opened"), (20, "PSCO", "opened"), (24, "SC", "worsening")]


def test_the_band_is_wider_than_a_payload_can_go_stale():
    """Payloads are read back from Redis, so what is compared can lag by
    ``REDIS_TTL``. If that exceeded the band, an outage could go from under the
    warn line to excluded with no run in between to warn on."""
    from jobs.phases import REDIS_TTL

    assert GATE - WARN > REDIS_TTL / 3600.0


class _Redis:
    """Records writes; ``fail`` makes reads raise the way an outage does."""

    def __init__(self, stored=None, fail=False):
        self.stored, self.fail, self.writes, self.reads = stored, fail, [], 0

    def get(self, key):
        from data.redis_client import RedisReadError

        self.reads += 1
        if self.fail:
            raise RedisReadError("down")
        return self.stored

    def set(self, key, value, ttl):
        self.writes.append((key, ttl))
        # Through JSON, because production state is.
        self.stored = json.loads(json.dumps(value))
        return True


class TestTheJobStep:
    def _notify(self, monkeypatch, redis, payloads):
        import data.redis_client as rc
        from jobs import phases

        logged = []

        class _Log:
            def __getattr__(self, level):
                return lambda event, **kw: logged.append((level, event, kw))

        monkeypatch.setattr(rc, "redis_get_strict", redis.get)
        monkeypatch.setattr(rc, "redis_set", redis.set)
        monkeypatch.setattr(phases, "log", _Log())
        phases.notify_df_gap_transitions(payloads)
        assert redis.reads, "the fake Redis was never used"
        return logged

    def test_state_survives_between_runs(self, monkeypatch):
        redis = _Redis()
        payloads = [_payload(trailing=125.0)]
        first = self._notify(monkeypatch, redis, payloads)
        second = self._notify(monkeypatch, redis, payloads)
        assert [e for lvl, e, _ in first if lvl == "error"] == ["benchmark_df_gap_at_risk"]
        assert [e for lvl, e, _ in second if lvl == "error"] == []
        assert redis.writes[0][1] > 30 * 24 * 3600, "state must outlive the 30-day window"

    def test_unreadable_state_alerts_and_is_not_overwritten(self, monkeypatch):
        redis = _Redis(fail=True)
        logged = self._notify(monkeypatch, redis, [_payload(trailing=125.0)])
        assert ("error", "benchmark_df_gap_at_risk") in [(lvl, e) for lvl, e, _ in logged]
        assert redis.writes == []

    def test_a_crash_is_reported_under_an_event_the_policy_matches(self, monkeypatch):
        logged = self._notify(monkeypatch, _Redis(), [None])
        assert [e for lvl, e, _ in logged if lvl == "error"] == ["benchmark_df_gap_notify_failed"]

    def test_the_scoring_job_calls_it(self):
        src = (Path(__file__).resolve().parents[2] / "jobs/scoring_job.py").read_text()
        assert "phases.notify_df_gap_transitions(payloads)" in src


class TestThePolicy:
    def test_every_event_is_matched_and_every_label_is_present(self):
        """A renamed event, or a label the entry lacks, is a silent policy."""
        sent = []
        state: dict = {}
        for payload in (
            _payload(trailing=130.0),
            _payload(trailing=175.0),
            _payload(trailing=0.0, longest=175.0, published=200),
        ):
            events, state = gap_transitions(state, [payload])
            sent += events
        condition = json.loads(_POLICY.read_text())["conditions"][0]["conditionMatchedLog"]
        assert {e["event"] for e in sent} == {
            "benchmark_df_gap_at_risk",
            "benchmark_df_gap_excluded",
            "benchmark_df_gap_recovered",
        }
        for event in sent:
            assert f'jsonPayload.event="{event["event"]}"' in condition["filter"]
            for label, extractor in condition["labelExtractors"].items():
                assert extractor == f"EXTRACT(jsonPayload.{label})"
                assert event[label]

    def test_the_per_run_state_line_does_not_notify(self):
        condition = json.loads(_POLICY.read_text())["conditions"][0]["conditionMatchedLog"]
        assert '"benchmark_df_gap_state"' not in condition["filter"]
