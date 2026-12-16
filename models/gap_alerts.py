"""Which day-ahead forecast gaps are news, per balancing authority (#587).

The gate in :mod:`models.benchmark` answers "is this BA scoreable now?". This
module answers "has anything changed since we last told someone?". It is pure:
the scoring job owns the Redis read and write.

## What has to be told apart

A BA's longest gap stays in the 30-day window for up to 30 days after its feed
recovers, so the gap's length alone cannot say whether anything is wrong now.
The **trailing** gap (``df_stale_hours``) can: it counts hours since the newest
published forecast, and a new outage raises it from zero whatever older hole the
window still holds.

================  =====================================================  =======
transition        when                                                   alerts
================  =====================================================  =======
``opened``        the trailing gap reaches the warn line                 yes
``worsening``     each further 24h of the same outage before the gate,   yes
                  or an already-excluded BA's new outage passing it
``excluded``      the gate starts excluding the BA                       yes
``recovered``     the feed is publishing current hours again             yes
(historical)      a closed hole is still in the window                   no
================  =====================================================  =======

Measured on the logs of 2026-12-09 to 12-16: the per-run event fired 121 times
for two outages (SC 49, PSCO 72).

## An already-excluded BA is still watched

A BA held out by an old, closed hole can go dark again, and that second outage
restarts the clock on its return. The previous rule skipped every unscored BA,
so that outage was silent. So was one in a BA excluded for too few paired hours,
which a dying feed can itself cause before the gap reaches the warn line.
``broken-feed`` BAs stay unwatched: they are excluded for what they publish, not
for whether they publish.

## Unknown is neither recovery nor an all-clear

* A BA missing from this run's payloads keeps its stored state.
* Recovery needs a *newer* published forecast and a trailing gap back under
  ``RECOVERED_BELOW_HOURS``. A gap that shrank without a new forecast is a change
  in the window, not in the feed, and a partial backfill is not a live feed.
* With no stored state (first run, flushed or unreadable Redis) an open outage
  alerts again. Duplicates are the cheap error here. The exception is a BA that
  has been past the gate for over a day, which cannot be a new exclusion; it is
  recorded quietly.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from models.benchmark import EXCLUDE_BROKEN_FEED, EXCLUDE_DF_FEED_GAP, MAX_DF_GAP_HOURS

#: Hours between reminders while an outage runs towards the gate. With the 120h
#: warn line and the 168h gate that is one reminder, at 144h.
WORSENING_STEP_HOURS = 24.0

#: With no stored state, an exclusion at most this far past the gate is treated
#: as new. Past it, the BA was already out on the previous day's runs.
NEW_EXCLUSION_HOURS = 24.0

#: An outage is over only once the trailing gap is back inside what a live feed
#: shows. A late partial backfill can shrink a 144h outage to 100h with the feed
#: still dark, and calling that a recovery would be false. 48h is the fleet's
#: routine whole-day range (``config.BENCHMARK_DF_GAP_WARN_HOURS``).
RECOVERED_BELOW_HOURS = 48.0

OPEN = "open"
HISTORICAL = "historical"


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _published_after(current: str | None, previous: str | None) -> bool:
    """Whether ``current`` is a later publication than ``previous``."""
    if current is None:
        return False
    if previous is None:
        return True
    try:
        return datetime.fromisoformat(current) > datetime.fromisoformat(previous)
    except (TypeError, ValueError):
        return current != previous


def _severity(trailing: float | None, warn: float) -> int:
    """How far along an outage is: 1 at the warn line, +1 per step, top past the gate.

    ``None`` means nothing was published in the whole window, the far end of the
    same scale.
    """
    top = 1
    level = warn + WORSENING_STEP_HOURS
    while level < MAX_DF_GAP_HOURS:
        top += 1
        level += WORSENING_STEP_HOURS
    if trailing is None or trailing > MAX_DF_GAP_HOURS:
        return top + 1
    return min(top, 1 + max(0, int((trailing - warn) // WORSENING_STEP_HOURS)))


def gap_transitions(
    previous: dict[str, dict[str, Any]] | None,
    region_payloads: list[dict[str, Any]],
    *,
    gap_warn_hours: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Compare this run's gaps with what was last reported.

    Args:
        previous: ``{region: state}`` this function returned last run, or
            ``None`` when there is none or it could not be read. An empty dict
            is different: it means nothing was open.
        region_payloads: per-BA benchmark payloads, as read back from Redis.
        gap_warn_hours: override for ``BENCHMARK_DF_GAP_WARN_HOURS``.

    Returns:
        ``(events, state)``: the alertable events, and the state to store. BAs
        with no gap worth remembering are absent from ``state``.
    """
    from config import BENCHMARK_DF_GAP_WARN_HOURS

    warn = BENCHMARK_DF_GAP_WARN_HOURS if gap_warn_hours is None else gap_warn_hours
    known = previous or {}
    events: list[dict[str, Any]] = []
    # Start from the old state so a BA with no payload this run keeps its entry.
    state = {region: dict(entry) for region, entry in known.items()}

    for p in region_payloads:
        region = p.get("region")
        reason = p.get("reason")
        if not region or reason == EXCLUDE_BROKEN_FEED:
            continue

        trailing = _number(p.get("df_stale_hours"))
        longest = _number(p.get("df_longest_gap_hours"))
        excluded = reason == EXCLUDE_DF_FEED_GAP
        if trailing is None and longest is None and not excluded:
            continue  # no vintage records at all: nothing was measured
        if trailing is None and longest is not None:
            # The hole is measured but whether it is still open is not. Missing
            # evidence is not recovery, so treat it as open.
            trailing = longest

        before = known.get(region) or {}
        was_open = before.get("status") == OPEN
        was_excluded = bool(before.get("excluded"))
        published = p.get("df_last_published_at")
        is_open = trailing is None or trailing >= warn
        severity = _severity(trailing, warn) if is_open else 0
        republished = _published_after(published, before.get("last_published_at"))

        already_reported = False
        if previous is None and excluded:
            # Nothing says whether this exclusion is new, except its age. Only a
            # feed that passed the gate within the last day can be; a closed hole
            # or an older outage was already keeping the BA out.
            past_gate = trailing is None or trailing > MAX_DF_GAP_HOURS
            fresh = trailing is not None and trailing <= MAX_DF_GAP_HOURS + NEW_EXCLUSION_HOURS
            was_excluded = not (past_gate and fresh)
            already_reported = past_gate and not fresh

        if was_open and not is_open:
            if not republished or trailing >= RECOVERED_BELOW_HOURS:
                # Neither over nor past the line: keep the outage on record, but
                # never let that hide a change in who is published.
                if excluded and not was_excluded:
                    events.append(
                        {
                            "event": "benchmark_df_gap_excluded",
                            "transition": "excluded",
                            **_fields(p, warn),
                        }
                    )
                state[region] = {**before, "excluded": excluded}
                continue
            events.append(
                {
                    "event": "benchmark_df_gap_recovered",
                    "transition": "recovered",
                    "outage_hours": before.get("trailing_hours"),
                    **_fields(p, warn),
                }
            )

        if excluded and not was_excluded:
            events.append(
                {
                    "event": "benchmark_df_gap_excluded",
                    "transition": "excluded",
                    **_fields(p, warn),
                }
            )
        elif is_open and not already_reported:
            transition = None
            if not was_open or republished:
                transition = "opened"
            elif severity > before.get("severity", 0):
                transition = "worsening"
            if transition:
                events.append(
                    {
                        "event": "benchmark_df_gap_at_risk",
                        "transition": transition,
                        **_fields(p, warn),
                    }
                )

        if is_open or excluded or (longest is not None and longest >= warn):
            state[region] = {
                "status": OPEN if is_open else HISTORICAL,
                "excluded": excluded,
                "severity": severity,
                "trailing_hours": trailing,
                "longest_gap_hours": longest,
                "last_published_at": published,
            }
        else:
            state.pop(region, None)

    return events, state


def _fields(payload: dict[str, Any], warn: float) -> dict[str, Any]:
    """What every transition carries. The policy extracts ``region``."""
    return {
        "region": payload.get("region"),
        # Whether the BA is on the scorecard now, and if not, why. An outage in
        # an already-excluded BA changes when it returns, not who is published.
        "scored": bool(payload.get("scoreable")),
        "exclusion_reason": payload.get("reason"),
        # Trailing beside longest: equal means the hole is the current outage,
        # smaller means an older hole is also in the window.
        "df_stale_hours": payload.get("df_stale_hours"),
        "df_longest_gap_hours": payload.get("df_longest_gap_hours"),
        "df_longest_gap_end": payload.get("df_longest_gap_end"),
        "df_last_published_at": payload.get("df_last_published_at"),
        "warn_above": warn,
        "gate_gap_hours": MAX_DF_GAP_HOURS,
        "df_coverage": payload.get("df_coverage"),
        "df_asissued_coverage": payload.get("df_asissued_coverage"),
    }


def summarize_state(state: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """Region lists for the per-run INFO line, where historical gaps are visible."""
    return {
        "open": sorted(r for r, s in state.items() if s.get("status") == OPEN),
        "historical": sorted(r for r, s in state.items() if s.get("status") == HISTORICAL),
        "excluded": sorted(r for r, s in state.items() if s.get("excluded")),
    }
