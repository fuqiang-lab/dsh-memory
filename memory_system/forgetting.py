"""Forgetting speed, as a persisted setting rather than a config edit.

The decay constant ``L2Config.base_stability_hours`` decides how long a memory
stays retrievable without being touched. Changing it used to mean editing config
or the code, which put the most consequential knob in the system out of reach of
the person whose memory it is. It now lives in ``meta`` under
:data:`META_KEY`, is applied when the system opens, and is settable at runtime
from the settings page.

What this deliberately does **not** do
-------------------------------------
It does not revive archived memories. Slowing forgetting changes how fast a
memory fades from *now*; it does not rewrite the history of how fast it already
faded. ``R = exp(-Δt/S)`` still measures Δt from the last access, so a memory
archived months ago stays archived until something touches it. That separation
matters: "make forgetting slower" and "un-archive everything" are different
promises, and conflating them would let a settings slider silently resurrect
content a user had stopped seeing.

Scope
-----
Bounds are enforced here rather than only in the UI, because the bridge is also
reachable from a model tool payload: an unbounded value would either make
everything effectively immortal (``S`` huge) or expire the whole store on the
next maintenance pass (``S`` tiny).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

META_KEY = "forgetting.stability_days"

#: One day to one year. Below a day the store re-archives continuously; above a
#: year ``exp(−Δt/S)`` never crosses the active threshold and the decay model
#: stops doing anything, which is the same as disabling it without saying so.
MIN_DAYS = 1.0
MAX_DAYS = 365.0
DEFAULT_DAYS = 15.0

HOURS_PER_DAY = 24.0


@dataclass(slots=True)
class ForgettingSettings:
    """Current forgetting configuration, with where it came from."""

    days: float
    default_days: float = DEFAULT_DAYS
    min_days: float = MIN_DAYS
    max_days: float = MAX_DAYS
    # True when a value is stored in the database (as opposed to the default).
    overridden: bool = False

    @property
    def hours(self) -> float:
        return self.days * HOURS_PER_DAY

    def to_dict(self) -> dict[str, Any]:
        return {
            "days": round(self.days, 3),
            "hours": round(self.hours, 3),
            "default_days": self.default_days,
            "min_days": self.min_days,
            "max_days": self.max_days,
            "overridden": self.overridden,
        }


def coerce_days(value: Any, *, default: float = DEFAULT_DAYS) -> float:
    """Clamp an arbitrary input onto ``[MIN_DAYS, MAX_DAYS]``.

    Unparseable input falls back to ``default`` instead of raising: a bad slider
    value should not make the settings endpoint fail, and the caller can tell
    from the returned value that nothing was applied.
    """
    try:
        days = float(value)
    except (TypeError, ValueError):
        return default
    if days != days or days in (float("inf"), float("-inf")):  # NaN / infinity
        return default
    return max(MIN_DAYS, min(MAX_DAYS, days))


def read_days(store: Any) -> ForgettingSettings:
    """The stored setting, or the default when nothing was saved."""
    raw = store.get_meta(META_KEY)
    if raw is None:
        return ForgettingSettings(days=DEFAULT_DAYS, overridden=False)
    return ForgettingSettings(days=coerce_days(raw), overridden=True)


def write_days(store: Any, value: Any) -> ForgettingSettings:
    """Persist a new forgetting speed and return what was actually stored."""
    days = coerce_days(value)
    store.set_meta(META_KEY, repr(days))
    return ForgettingSettings(days=days, overridden=True)


def clear_days(store: Any) -> ForgettingSettings:
    """Drop the override so the code default applies again."""
    store.execute("DELETE FROM meta WHERE key = ?", (META_KEY,))
    return ForgettingSettings(days=DEFAULT_DAYS, overridden=False)


def apply(config: Any, days: float) -> Any:
    """Return a config whose decay constant matches ``days``.

    Only ``base_stability_hours`` is touched: the thresholds that *interpret*
    retention (``active_threshold``, ``dormant_threshold``) are the meaning of
    "faded", not the speed of fading, and changing them alongside the speed would
    make one slider silently redefine the state machine.
    """
    return config.with_(
        l2=dataclasses.replace(config.l2, base_stability_hours=days * HOURS_PER_DAY)
    )