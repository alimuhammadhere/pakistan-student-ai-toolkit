import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pakistan_student_ai_toolkit.disaster_preparedness import (
    HAZARDS,
    known_supply_ids,
    prioritize_preparedness,
)


def ids(result):
    return [item.item_id for item in result.priority_items]


class DisasterPreparednessTests(unittest.TestCase):
    def test_flood_prioritizes_documents_and_clean_water(self):
        result = prioritize_preparedness("flood", people=4, ground_floor=True)
        top = ids(result)[:4]
        self.assertIn("documents", top)
        self.assertIn("water", top)

    def test_heat_prioritizes_shade_water_and_checking_elderly(self):
        result = prioritize_preparedness("heat", people=3, elderly=1)
        top = ids(result)[:4]
        self.assertIn("shade-cooling", top)
        self.assertIn("water", top)
        self.assertIn("check-elderly", top)

    def test_every_item_carries_a_reason(self):
        for hazard in HAZARDS:
            result = prioritize_preparedness(
                hazard, people=5, elderly=1, children=2,
                medical_needs=True, mobility_limited=True,
                ground_floor=True, power_dependent=True, pets=True)
            for item in result.priority_items + result.covered_items:
                self.assertTrue(item.reason.strip(), (hazard, item.item_id))
                self.assertGreater(item.score, 0)

    def test_missing_items_sorted_by_score_descending(self):
        result = prioritize_preparedness("hurricane", people=2)
        scores = [item.score for item in result.priority_items]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_supplies_on_hand_move_to_covered_and_raise_percent(self):
        bare = prioritize_preparedness("flood", people=2)
        stocked = prioritize_preparedness(
            "flood", people=2, supplies_on_hand=["water", "documents"])
        self.assertEqual(bare.preparedness_percent, 0.0)
        self.assertGreater(stocked.preparedness_percent, 0.0)
        self.assertNotIn("water", ids(stocked))
        self.assertIn("water",
                      [i.item_id for i in stocked.covered_items])

    def test_fully_stocked_is_100_percent_with_no_priorities(self):
        result = prioritize_preparedness(
            "earthquake", people=2, supplies_on_hand=known_supply_ids())
        self.assertEqual(result.preparedness_percent, 100.0)
        self.assertEqual(result.priority_items, ())

    def test_water_quantity_scales_with_people_and_days(self):
        small = prioritize_preparedness("flood", people=1, days=1)
        big = prioritize_preparedness("flood", people=4, days=3)
        def water(r):
            return next(i for i in r.priority_items if i.item_id == "water")
        self.assertIn("4 litres", water(small).quantity)
        self.assertIn("48 litres", water(big).quantity)

    def test_heat_water_assumption_is_higher_and_stated(self):
        result = prioritize_preparedness("heat", people=2, days=2)
        water = next(i for i in result.priority_items
                     if i.item_id == "water")
        self.assertIn("20 litres", water.quantity)
        self.assertIn("planning assumption", water.quantity)

    def test_household_gated_items_only_when_they_apply(self):
        plain = prioritize_preparedness("flood", people=2)
        self.assertNotIn("baby-supplies", ids(plain))
        self.assertNotIn("pet-supplies", ids(plain))
        self.assertNotIn("mobility-plan", ids(plain))
        family = prioritize_preparedness(
            "flood", people=4, children=1, pets=True,
            mobility_limited=True, power_dependent=True)
        for item_id in ("baby-supplies", "pet-supplies", "mobility-plan",
                        "backup-power-medical"):
            self.assertIn(item_id, ids(family))

    def test_medical_needs_boost_medicines_with_reason(self):
        plain = prioritize_preparedness("heat", people=2)
        medical = prioritize_preparedness("heat", people=2,
                                          medical_needs=True)
        def med(r):
            return next(i for i in r.priority_items
                        if i.item_id == "medicines")
        self.assertGreater(med(medical).score, med(plain).score)
        self.assertIn("regular medication", med(medical).reason)

    def test_power_dependent_boosts_backup_power_to_top(self):
        result = prioritize_preparedness(
            "hurricane", people=2, power_dependent=True)
        self.assertEqual(ids(result)[0], "backup-power-medical")

    def test_wildfire_smoke_prioritizes_masks_and_cleaner_air(self):
        result = prioritize_preparedness("wildfire-smoke", people=2)
        top = ids(result)[:3]
        self.assertIn("masks", top)
        self.assertIn("seal-room", top)

    def test_disclaimer_says_not_a_live_alert(self):
        result = prioritize_preparedness("cold-snap", people=2)
        self.assertIn("not a live alert", result.disclaimer)
        self.assertIn("does not predict", result.disclaimer)

    def test_no_diagnosis_or_prediction_claims(self):
        banned = ("you have", "diagnos", "will flood", "will strike",
                  "guaranteed safe")
        for hazard in HAZARDS:
            result = prioritize_preparedness(hazard, people=3, elderly=1)
            text = (result.explanation + " " + " ".join(
                i.title + i.reason for i in result.priority_items)).lower()
            for phrase in banned:
                self.assertNotIn(phrase, text, (hazard, phrase))

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            prioritize_preparedness("volcano")
        with self.assertRaises(ValueError):
            prioritize_preparedness("flood", people=0)
        with self.assertRaises(ValueError):
            prioritize_preparedness("flood", people=2, elderly=2, children=1)
        with self.assertRaises(ValueError):
            prioritize_preparedness("flood", days=0)
        with self.assertRaises(ValueError):
            prioritize_preparedness("flood", supplies_on_hand=["jetpack"])

    def test_hazard_name_is_normalised(self):
        result = prioritize_preparedness("Wildfire Smoke", people=2)
        self.assertEqual(result.hazard, "wildfire-smoke")


if __name__ == "__main__":
    unittest.main()
