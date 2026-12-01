# Copyright (c) 2026 Bhawna Ahirwar
# Licensed under the MIT License. See LICENSE file in the project root.

import unittest
from cvos_nato_tactile_bridge import (
    NATO_TACTILE_MAP,
    compile_cvos_packet,
    encode_nato_tactile,
    evaluate_strap_fit,
    run_demo_suite,
)


class TestCvosNatoTactileBridge(unittest.TestCase):
    def test_all_26_nato_words_supported(self):
        self.assertEqual(len(NATO_TACTILE_MAP), 26)
        full_alphabet = " ".join(NATO_TACTILE_MAP.keys())
        encoded = encode_nato_tactile(full_alphabet)
        self.assertEqual(encoded["word_count"], 26)
        self.assertEqual(len(encoded["braille_unicode_stream"]), 26)

    def test_strap_tightness_tiers(self):
        t1 = evaluate_strap_fit(33.8, vocal_effort="loud")
        self.assertEqual(t1["tightness_tier"], "Tightness 1")
        self.assertEqual(t1["paper_benchmark_accuracy_pct"], 29.41)
        self.assertTrue(t1["fit_alert_triggered"])
        self.assertEqual(t1["haptic_cue"], "two_firm_collar_taps")

        t2 = evaluate_strap_fit(36.3, vocal_effort="moderate")
        self.assertEqual(t2["tightness_tier"], "Tightness 2")
        self.assertEqual(t2["paper_benchmark_accuracy_pct"], 89.47)
        self.assertFalse(t2["fit_alert_triggered"])

        t3 = evaluate_strap_fit(38.5, vocal_effort="moderate")
        self.assertEqual(t3["tightness_tier"], "Tightness 3")
        self.assertEqual(t3["paper_benchmark_accuracy_pct"], 100.0)
        self.assertFalse(t3["fit_alert_triggered"])

    def test_motion_safety_gating(self):
        blocked = compile_cvos_packet(
            nato_phrase="Delta",
            intermarker_px=36.5,
            motion="head_up_down",
            confidence=0.81,
        )
        self.assertEqual(blocked["status"], "needs_haptic_confirmation")
        self.assertFalse(blocked["auto_transmit_approved"])

        approved = compile_cvos_packet(
            nato_phrase="Delta",
            intermarker_px=36.5,
            motion="head_up_down",
            confidence=0.95,
        )
        self.assertEqual(approved["status"], "transmitted_tactile_verified")
        self.assertTrue(approved["auto_transmit_approved"])

    def test_demo_suite_runs_all_five_cases(self):
        demo = run_demo_suite()
        self.assertEqual(demo["demo_cases_count"], 5)
        for item in demo["results"]:
            self.assertTrue(item["report"]["timing_telemetry"]["within_50hz_20ms_budget"])


if __name__ == "__main__":
    unittest.main()
