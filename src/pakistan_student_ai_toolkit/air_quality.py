"""Air-quality alert classifier for students and outdoor workers.

Smog and PM2.5 episodes hit cities such as Lahore, Islamabad and Karachi,
and students often do not know whether today is a normal day, a mask day or
an indoor-study day. This module classifies a reading the user enters
locally (or a CSV they exported from a free public source) into the public
US EPA AQI-style bands, using a small decision tree implemented from
scratch. It never fetches data, never diagnoses anything, and says plainly
when a field is missing.

Bands follow the US EPA PM2.5 breakpoints as revised in 2024 and the
long-standing EPA PM10 breakpoints. Concentrations are 24-hour averages in
micrograms per cubic metre (ug/m3), the basis those breakpoints assume.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

DISCLAIMER = (
    "General information only, not medical advice and not an official "
    "alert. Bands use US EPA AQI breakpoints for 24-hour average PM2.5 "
    "and PM10; your local authority may use different thresholds. Follow "
    "official local guidance, and seek medical help if you feel unwell."
)

# (upper bound inclusive, band name, AQI low, AQI high, guidance)
_PM25_BANDS = (
    (9.0, "Good", 0, 50,
     "Normal day. Outdoor classes, walks and sports are fine for most people."),
    (35.4, "Moderate", 51, 100,
     "Mostly normal day. If you are unusually sensitive to air pollution, "
     "consider shortening long outdoor exertion."),
    (55.4, "Unhealthy for Sensitive Groups", 101, 150,
     "Sensitive groups should reduce long or heavy outdoor exertion. "
     "A well-fitting mask helps on the commute; prefer indoor study."),
    (125.4, "Unhealthy", 151, 200,
     "Reduce long or heavy outdoor exertion. Wear a well-fitting mask "
     "outdoors, keep windows closed, and study indoors where you can."),
    (225.4, "Very Unhealthy", 201, 300,
     "Avoid outdoor exertion. Stay indoors where possible, keep windows "
     "closed, and use a mask for any essential trip outside."),
    (float("inf"), "Hazardous", 301, 500,
     "Stay indoors and avoid all outdoor exertion. Postpone outdoor "
     "plans; only go out if essential, with a well-fitting mask."),
)

_PM10_BANDS = (
    (54.0, "Good", 0, 50,
     "Normal day. Outdoor classes, walks and sports are fine for most people."),
    (154.0, "Moderate", 51, 100,
     "Mostly normal day. If you are unusually sensitive to air pollution, "
     "consider shortening long outdoor exertion."),
    (254.0, "Unhealthy for Sensitive Groups", 101, 150,
     "Sensitive groups should reduce long or heavy outdoor exertion. "
     "A well-fitting mask helps on the commute; prefer indoor study."),
    (354.0, "Unhealthy", 151, 200,
     "Reduce long or heavy outdoor exertion. Wear a well-fitting mask "
     "outdoors, keep windows closed, and study indoors where you can."),
    (424.0, "Very Unhealthy", 201, 300,
     "Avoid outdoor exertion. Stay indoors where possible, keep windows "
     "closed, and use a mask for any essential trip outside."),
    (float("inf"), "Hazardous", 301, 500,
     "Stay indoors and avoid all outdoor exertion. Postpone outdoor "
     "plans; only go out if essential, with a well-fitting mask."),
)


@dataclass(frozen=True)
class _Node:
    """One decision-tree node: split on a threshold, or a leaf band index."""

    feature: str | None
    threshold: float | None
    left: "_Node | None" = None   # value <= threshold
    right: "_Node | None" = None  # value > threshold
    band_index: int | None = None


def _build_tree(feature: str, bands) -> _Node:
    """Build a balanced threshold tree over the band upper bounds."""
    def build(low: int, high: int) -> _Node:
        if low == high:
            return _Node(None, None, band_index=low)
        mid = (low + high) // 2
        return _Node(
            feature,
            bands[mid][0],
            left=build(low, mid),
            right=build(mid + 1, high),
        )
    return build(0, len(bands) - 1)


_PM25_TREE = _build_tree("pm25", _PM25_BANDS)
_PM10_TREE = _build_tree("pm10", _PM10_BANDS)


def _walk_tree(node: _Node, value: float) -> int:
    while node.band_index is None:
        node = node.left if value <= node.threshold else node.right
    return node.band_index


@dataclass(frozen=True)
class AirQualityResult:
    band: str
    aqi_low: int
    aqi_high: int
    dominant_pollutant: str
    pm25: float | None
    pm10: float | None
    guidance: str
    caveats: tuple[str, ...]
    disclaimer: str = DISCLAIMER


def _validate(name: str, value, low: float, high: float):
    if value is None:
        return None
    value = float(value)
    if not (low <= value <= high):
        raise ValueError(f"{name} must be between {low:g} and {high:g}, got {value:g}")
    return value


def classify_air_quality(pm25=None, pm10=None, humidity=None, wind_kmh=None) -> AirQualityResult:
    """Classify one reading into a public AQI-style band.

    At least one of ``pm25`` / ``pm10`` (ug/m3, 24-hour average) is
    required. Humidity (%) and wind (km/h) never change the band; they
    only add plain-language context notes, because the published bands
    are defined on pollutant concentration alone.
    """
    pm25 = _validate("pm25", pm25, 0, 2000)
    pm10 = _validate("pm10", pm10, 0, 2000)
    humidity = _validate("humidity", humidity, 0, 100)
    wind_kmh = _validate("wind_kmh", wind_kmh, 0, 300)
    if pm25 is None and pm10 is None:
        raise ValueError("give at least one of pm25 or pm10 (ug/m3)")

    candidates = []
    if pm25 is not None:
        idx = _walk_tree(_PM25_TREE, pm25)
        candidates.append((idx, "PM2.5", _PM25_BANDS[idx]))
    if pm10 is not None:
        idx = _walk_tree(_PM10_TREE, pm10)
        candidates.append((idx, "PM10", _PM10_BANDS[idx]))
    # The worse (higher) sub-band wins, as in the official AQI.
    _, dominant, (upper, band, aqi_low, aqi_high, guidance) = max(
        candidates, key=lambda c: c[0])

    caveats = []
    if pm25 is None:
        caveats.append(
            "PM2.5 was not provided, so this band is based on PM10 alone; "
            "fine-particle pollution could make the true band worse.")
    if pm10 is None:
        caveats.append(
            "PM10 was not provided, so this band is based on PM2.5 alone; "
            "coarse dust could make the true band worse.")
    if humidity is not None and humidity >= 80:
        caveats.append(
            "Humidity is high, which can make smog look and feel worse and "
            "can inflate some low-cost sensor readings.")
    if wind_kmh is not None and wind_kmh < 5:
        caveats.append(
            "Wind is very light, so pollution is likely to linger rather "
            "than disperse.")
    elif wind_kmh is not None and wind_kmh >= 25:
        caveats.append(
            "Wind is fairly strong, which often helps disperse pollution, "
            "but the band above is still based on the reading you entered.")

    return AirQualityResult(
        band=band,
        aqi_low=aqi_low,
        aqi_high=aqi_high,
        dominant_pollutant=dominant,
        pm25=pm25,
        pm10=pm10,
        guidance=guidance,
        caveats=tuple(caveats),
    )


def load_readings_csv(path) -> list[dict]:
    """Load readings from a CSV with header date,pm25,pm10,humidity,wind_kmh.

    Empty cells become None. ``date`` is kept as a label only.
    """
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "pm25" not in reader.fieldnames:
            raise ValueError(
                "CSV needs a header row including at least pm25 "
                "(date,pm25,pm10,humidity,wind_kmh)")
        for line, row in enumerate(reader, start=2):
            parsed = {"date": (row.get("date") or "").strip() or f"row {line}"}
            for field in ("pm25", "pm10", "humidity", "wind_kmh"):
                raw = (row.get(field) or "").strip()
                if not raw:
                    parsed[field] = None
                    continue
                try:
                    parsed[field] = float(raw)
                except ValueError:
                    raise ValueError(
                        f"line {line}: {field} value {raw!r} is not a number") from None
            rows.append(parsed)
    if not rows:
        raise ValueError("CSV contains no readings")
    return rows
