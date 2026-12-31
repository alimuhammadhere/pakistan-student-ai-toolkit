import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pakistan_student_ai_toolkit.air_quality import (
    classify_air_quality,
    load_readings_csv,
)

EXAMPLE_CSV = Path(__file__).resolve().parents[1] / "examples" / "air-quality-example.csv"


class TestAirQualityBands(unittest.TestCase):
    def test_pm25_boundary_values(self):
        cases = [
            (0, "Good"), (9.0, "Good"), (9.1, "Moderate"), (35.4, "Moderate"),
            (35.5, "Unhealthy for Sensitive Groups"),
            (55.4, "Unhealthy for Sensitive Groups"),
            (55.5, "Unhealthy"), (125.4, "Unhealthy"),
            (125.5, "Very Unhealthy"), (225.4, "Very Unhealthy"),
            (225.5, "Hazardous"), (400, "Hazardous"),
        ]
        for value, band in cases:
            with self.subTest(pm25=value):
                self.assertEqual(classify_air_quality(pm25=value).band, band)

    def test_pm10_boundary_values(self):
        cases = [
            (54, "Good"), (55, "Moderate"), (154, "Moderate"),
            (155, "Unhealthy for Sensitive Groups"), (254, "Unhealthy for Sensitive Groups"),
            (255, "Unhealthy"), (354, "Unhealthy"),
            (355, "Very Unhealthy"), (424, "Very Unhealthy"),
            (425, "Hazardous"),
        ]
        for value, band in cases:
            with self.subTest(pm10=value):
                self.assertEqual(classify_air_quality(pm10=value).band, band)

    def test_worse_pollutant_wins(self):
        result = classify_air_quality(pm25=20, pm10=300)
        self.assertEqual(result.band, "Unhealthy")
        self.assertEqual(result.dominant_pollutant, "PM10")
        result = classify_air_quality(pm25=80, pm10=60)
        self.assertEqual(result.band, "Unhealthy")
        self.assertEqual(result.dominant_pollutant, "PM2.5")

    def test_aqi_range_matches_band(self):
        result = classify_air_quality(pm25=80)
        self.assertEqual((result.aqi_low, result.aqi_high), (151, 200))

    def test_missing_pm10_still_classifies_with_caveat(self):
        result = classify_air_quality(pm25=80)
        self.assertEqual(result.band, "Unhealthy")
        self.assertTrue(any("PM10 was not provided" in c for c in result.caveats))

    def test_missing_pm25_still_classifies_with_caveat(self):
        result = classify_air_quality(pm10=60)
        self.assertEqual(result.band, "Moderate")
        self.assertTrue(any("PM2.5 was not provided" in c for c in result.caveats))

    def test_no_pollutant_is_an_error(self):
        with self.assertRaises(ValueError):
            classify_air_quality(humidity=50)

    def test_out_of_range_values_rejected(self):
        for kwargs in ({"pm25": -1}, {"pm25": 5000}, {"pm10": -5},
                       {"pm25": 10, "humidity": 101}, {"pm25": 10, "wind_kmh": -1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    classify_air_quality(**kwargs)

    def test_humidity_and_wind_never_change_band(self):
        plain = classify_air_quality(pm25=30)
        humid_calm = classify_air_quality(pm25=30, humidity=95, wind_kmh=1)
        self.assertEqual(plain.band, humid_calm.band)
        self.assertTrue(any("Humidity is high" in c for c in humid_calm.caveats))
        self.assertTrue(any("Wind is very light" in c for c in humid_calm.caveats))

    def test_no_diagnosis_language(self):
        banned = ("diagnos", "you have", "asthma", "disease", "illness is")
        for value in (5, 30, 45, 80, 180, 300):
            result = classify_air_quality(pm25=value, humidity=90, wind_kmh=2)
            text = (result.guidance + " " + " ".join(result.caveats)
                    + " " + result.disclaimer).lower()
            for word in banned:
                self.assertNotIn(word, text)

    def test_disclaimer_present(self):
        result = classify_air_quality(pm25=80)
        self.assertIn("not medical advice", result.disclaimer)
        self.assertIn("seek medical help", result.disclaimer)


class TestAirQualityCsv(unittest.TestCase):
    def test_example_csv_loads_and_classifies(self):
        rows = load_readings_csv(EXAMPLE_CSV)
        self.assertGreaterEqual(len(rows), 3)
        bands = [classify_air_quality(
            pm25=r["pm25"], pm10=r["pm10"],
            humidity=r["humidity"], wind_kmh=r["wind_kmh"]).band for r in rows]
        self.assertIn("Unhealthy", bands)

    def test_csv_missing_cells_become_none(self):
        rows = load_readings_csv(EXAMPLE_CSV)
        self.assertTrue(any(r["pm10"] is None for r in rows))


if __name__ == "__main__":
    unittest.main()
