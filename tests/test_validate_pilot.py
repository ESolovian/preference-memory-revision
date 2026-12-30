"""Data-integrity controls, performed in memory without modifying the pilot."""

import copy
import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("validate_pilot", ROOT / "src" / "validate_pilot.py")
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)


class PilotValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = validator.load_bundle(ROOT / "data" / "pilot_001")

    def setUp(self):
        self.data = copy.deepcopy(self.original)

    def rejects(self, message):
        errors = validator.validate_bundle(self.data)
        self.assertTrue(any(message in error for error in errors), errors)

    def test_reviewed_pilot_and_single_episode_support_are_valid(self):
        before = self.data["annotations"][0]["gold_states"][0]["answers"]["q_affected"]
        self.assertEqual(before["status"], "SUPPORTED")
        self.assertEqual(len(before["independent_episode_ids"]), 1)
        self.assertEqual(validator.validate_bundle(self.data), [])

    def test_all_four_pairs_have_consistent_references(self):
        for index in range(1, 5):
            template = f"{index:03d}"
            with self.subTest(template=template):
                bundle = validator.load_bundle(ROOT / "data" / f"pilot_{template}")
                self.assertEqual(set(bundle), {"histories", "states", "questions", "annotations"})
                self.assertEqual({h["template_id"] for h in bundle["histories"]}, {template})
                pending = [f"{row['history_id']}: still pending" for row in bundle["annotations"]
                           if row["review_status"] == "pending"]
                self.assertEqual(validator.validate_bundle(bundle), pending)

    def test_pending_data_still_checks_quotes(self):
        self.data["annotations"][0]["review_status"] = "pending"
        self.data["annotations"][0]["facts_with_quotes"][0]["source"]["end_char"] -= 1
        self.rejects("quote/offset mismatch")

    def test_choice_requires_matching_preference(self):
        choice = self.data["annotations"][0]["gold_states"][0]["answers"]["q_choice"]
        choice["supporting_fact_ids"] = ["f_breakfast"]
        self.rejects("unrelated choice evidence")

    def test_validation_is_repeatable_and_read_only(self):
        for index in range(1, 5):
            bundle = validator.load_bundle(ROOT / "data" / f"pilot_{index:03d}")
            original = copy.deepcopy(bundle)
            errors = validator.validate_bundle(bundle)
            self.assertEqual(bundle, original)
            self.assertEqual(validator.validate_bundle(bundle), errors)
            self.assertEqual(bundle, original)

    def test_quote_offset_corruption(self):
        self.data["annotations"][0]["facts_with_quotes"][0]["source"]["start_char"] += 1
        self.rejects("quote/offset mismatch")

    def test_nonexistent_cutoff(self):
        self.data["states"][0]["cutoff_message_id"] = "missing"
        self.rejects("unknown cutoff")

    def test_future_citation(self):
        self.data["annotations"][0]["gold_states"][0]["answers"]["q_affected"]["context_message_ids"] = ["m9"]
        self.rejects("future/unknown citation")

    def test_repeat_cannot_count_as_three_independent_episodes(self):
        answer = self.data["annotations"][0]["gold_states"][0]["answers"]["q_affected"]
        answer["independent_episode_ids"] *= 3
        self.rejects("duplicate IDs")

    def test_correction_cannot_swallow_breakfast_fact(self):
        self.data["annotations"][0]["correction_scope"]["target_fact_ids"].append("f_breakfast")
        self.rejects("correction fact scope mismatch")

    def test_missing_question_answer(self):
        del self.data["annotations"][0]["gold_states"][0]["answers"]["q_choice"]
        self.rejects("gold question coverage mismatch")

    def test_unexpected_annotation_fields_are_rejected(self):
        self.data["annotations"][0]["extra_notes"] = []
        self.rejects("unexpected or missing annotation fields")

    def test_status_belongs_only_in_annotations(self):
        self.data["histories"][0]["review_status"] = "reviewed"
        self.rejects("review status belongs only in annotations")

    def test_both_variants_share_a_user(self):
        self.data["histories"][0]["user_id"] = "user_999"
        self.rejects("expected one A/B pair")

    def test_missing_user_id(self):
        del self.data["histories"][0]["user_id"]
        self.rejects("missing user ID")

    def test_invalid_review_status(self):
        self.data["annotations"][0]["review_status"] = "unknown"
        self.rejects("invalid review status")

    def test_pending_is_never_treated_as_reviewed(self):
        self.data["annotations"][0]["review_status"] = "pending"
        self.rejects("still pending")

    def test_wrong_history_id(self):
        self.data["histories"][0]["template_id"] = "999"
        self.rejects("history ID mismatch")

    def test_wrong_state_id(self):
        self.data["states"][0]["state_id"] = "999_A_before"
        self.rejects("state ID mismatch")

    def test_choice_cannot_rely_on_another_subject(self):
        choice = self.data["annotations"][1]["gold_states"][1]["answers"]["q_choice"]
        choice["supporting_fact_ids"] = ["f_room_m3"]
        self.rejects("choice based on another subject")

    def test_development_example_cannot_be_test(self):
        for history in self.data["histories"]:
            history["split"] = "test"
        self.rejects("development example outside train")

    def test_ask_needs_a_clarifying_question(self):
        self.data["annotations"][0]["gold_states"][1]["answers"]["q_choice"]["clarification_question_en"] = None
        self.rejects("ASK needs clarification")

    def test_duplicate_json_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            validator.parse_json('{"status":"SUPPORTED","status":"INSUFFICIENT"}')

    def test_unfinished_annotations_are_rejected(self):
        self.data["annotations"][0]["gold_states"] = None
        self.rejects("expected a list of objects")


if __name__ == "__main__":
    unittest.main()
