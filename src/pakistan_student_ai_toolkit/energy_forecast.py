"""Load-shedding and energy-cost forecaster, from scratch.

Learns hour-of-day outage patterns and daily electricity use from a log
the user keeps themselves (CSV), using per-hour exponential smoothing.
It does not know, and does not claim to know, any utility's official
schedule: it only extrapolates the pattern in the user's own log, with
an uncertainty range and a confidence label based on how many days of
log were supplied.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

DISCLAIMER = (
    "Forecast from your own log only, not an official utility schedule. "
    "Load shedding changes with demand, faults and policy, so treat this "
    "as a planning aid for study and charging, and check your distribution "
    "company for official timings. Energy cost uses the flat tariff you "
    "entered; real bills include slabs, taxes and fixed charges."
)

ALPHA = 0.4  # exponential-smoothing weight on the most recent day


@dataclass(frozen=True)
class HourForecast:
    hour: int
    outage_minutes: float
    low_minutes: float
    high_minutes: float
    observations: int


@dataclass(frozen=True)
class EnergyForecast:
    days_logged: int
    forecast_date: str | None
    confidence: str  # "low", "medium" or "higher"
    hours: tuple[HourForecast, ...]
    total_outage_minutes: float
    total_low_minutes: float
    total_high_minutes: float
    riskiest_hours: tuple[int, ...]
    forecast_kwh: float | None
    kwh_low: float | None
    kwh_high: float | None
    tariff_per_kwh: float | None
    forecast_cost: float | None
    cost_low: float | None
    cost_high: float | None
    explanation: str
    disclaimer: str = DISCLAIMER


def _smooth(values: list[float], alpha: float = ALPHA) -> float:
    level = values[0]
    for value in values[1:]:
        level = alpha * value + (1 - alpha) * level
    return level


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def load_energy_csv(path: str | Path) -> list[dict]:
    """Load a log CSV with header date,hour,outage_minutes[,kwh].

    One row per hour observed. ``kwh`` (electricity used that hour) is
    optional; leave the cell empty when unknown.
    """
    rows: list[dict] = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = {f.strip().lower() for f in (reader.fieldnames or [])}
        if not {"date", "hour", "outage_minutes"} <= fields:
            raise ValueError(
                "CSV header must include date,hour,outage_minutes "
                "(kwh optional)")
        for line, raw in enumerate(reader, start=2):
            row = {(k or "").strip().lower(): (v or "").strip()
                   for k, v in raw.items()}
            if not any(row.values()):
                continue
            try:
                day = date.fromisoformat(row["date"])
                hour = int(row["hour"])
                outage = float(row["outage_minutes"])
                kwh = float(row["kwh"]) if row.get("kwh") else None
            except (KeyError, ValueError) as error:
                raise ValueError(f"bad CSV row at line {line}: {error}") from error
            if not 0 <= hour <= 23:
                raise ValueError(f"hour out of range 0-23 at line {line}")
            if not 0 <= outage <= 60:
                raise ValueError(
                    f"outage_minutes must be 0-60 at line {line}")
            if kwh is not None and kwh < 0:
                raise ValueError(f"kwh cannot be negative at line {line}")
            rows.append({"date": day, "hour": hour,
                         "outage_minutes": outage, "kwh": kwh})
    if not rows:
        raise ValueError("CSV contains no data rows")
    return rows


def forecast_energy(rows: list[dict],
                    tariff_per_kwh: float | None = None) -> EnergyForecast:
    """Forecast tomorrow's outage pattern and energy use from a log."""
    if not rows:
        raise ValueError("no log rows supplied; keep a log first")
    if tariff_per_kwh is not None and tariff_per_kwh < 0:
        raise ValueError("tariff per kWh cannot be negative")

    days = sorted({r["date"] for r in rows})
    days_logged = len(days)
    confidence = ("low" if days_logged < 7
                  else "medium" if days_logged < 14 else "higher")

    by_hour: dict[int, list[tuple[date, float]]] = {}
    daily_kwh: dict[date, float] = {}
    kwh_days: set[date] = set()
    for r in rows:
        by_hour.setdefault(r["hour"], []).append((r["date"], r["outage_minutes"]))
        if r.get("kwh") is not None:
            daily_kwh[r["date"]] = daily_kwh.get(r["date"], 0.0) + r["kwh"]
            kwh_days.add(r["date"])

    tomorrow = days[-1] + timedelta(days=1)
    weekend = tomorrow.weekday() >= 5
    used_fallback = False
    hours: list[HourForecast] = []
    for hour in range(24):
        entries = sorted(by_hour.get(hour, []))
        if not entries:
            continue
        if days_logged >= 14:
            matching = [(d, v) for d, v in entries if (d.weekday() >= 5) == weekend]
            if matching:
                entries = matching
            else:
                used_fallback = True
        values = [v for _, v in entries]
        point = _smooth(values)
        spread = _std(values)
        # With very few days the spread understates uncertainty; widen it.
        if days_logged < 7:
            spread = max(spread, 10.0)
        hours.append(HourForecast(
            hour=hour,
            outage_minutes=round(point, 1),
            low_minutes=round(max(0.0, point - spread), 1),
            high_minutes=round(min(60.0, point + spread), 1),
            observations=len(values),
        ))

    total = sum(h.outage_minutes for h in hours)
    total_low = sum(h.low_minutes for h in hours)
    total_high = sum(h.high_minutes for h in hours)
    riskiest = tuple(h.hour for h in sorted(
        hours, key=lambda h: (-h.outage_minutes, h.hour))[:3]
        if h.outage_minutes > 0)

    forecast_kwh = kwh_low = kwh_high = None
    forecast_cost = cost_low = cost_high = None
    if len(kwh_days) >= 2:
        totals = [daily_kwh[d] for d in sorted(kwh_days)]
        forecast_kwh = _smooth(totals)
        spread = _std(totals)
        if days_logged < 7:
            spread = max(spread, 0.2 * forecast_kwh)
        kwh_low = max(0.0, forecast_kwh - spread)
        kwh_high = forecast_kwh + spread
        if tariff_per_kwh is not None:
            forecast_cost = forecast_kwh * tariff_per_kwh
            cost_low = kwh_low * tariff_per_kwh
            cost_high = kwh_high * tariff_per_kwh
        forecast_kwh = round(forecast_kwh, 2)
        kwh_low, kwh_high = round(kwh_low, 2), round(kwh_high, 2)
        if forecast_cost is not None:
            forecast_cost = round(forecast_cost, 2)
            cost_low, cost_high = round(cost_low, 2), round(cost_high, 2)

    forecast_date = tomorrow.isoformat()
    if days_logged < 14:
        pattern = "With fewer than 14 days logged, all days share one outage pattern. "
    else:
        day_type = "weekend" if weekend else "weekday"
        pattern = f"Hourly estimates use {day_type} observations. "
        if used_fallback:
            pattern += "Hours without matching observations use all logged days. "
    risk_text = (", ".join(f"{h:02d}:00" for h in riskiest)
                 if riskiest else "none in your log")
    explanation = (
        f"Based on {days_logged} day(s) of your own log "
        f"({confidence} confidence), expect about {total:.0f} minutes of "
        f"outage on {forecast_date} (rough range {total_low:.0f}-"
        f"{total_high:.0f} minutes), concentrated around {risk_text}. "
        + ("Keep logging: under a week of data, this is a rough pattern, "
           "not a schedule. " if confidence == "low" else "")
        + pattern
        + "Plan charging and offline study around the riskiest hours."
    )

    return EnergyForecast(
        days_logged=days_logged,
        forecast_date=forecast_date,
        confidence=confidence,
        hours=tuple(hours),
        total_outage_minutes=round(total, 1),
        total_low_minutes=round(total_low, 1),
        total_high_minutes=round(total_high, 1),
        riskiest_hours=riskiest,
        forecast_kwh=forecast_kwh,
        kwh_low=kwh_low,
        kwh_high=kwh_high,
        tariff_per_kwh=tariff_per_kwh,
        forecast_cost=forecast_cost,
        cost_low=cost_low,
        cost_high=cost_high,
        explanation=explanation,
    )
