"""Unit tests for ITU Region 3 / China bandplan table and unified band profile inference."""

from __future__ import annotations

import unittest

from litesdr.bandplan import (
    BANDPLAN_CATEGORIES,
    BANDPLAN_SEGMENTS,
    get_bandplan_segments,
    infer_channel_profile,
    infer_default_mode,
    infer_fallback_bw,
    lookup_bandplan,
    normalize_custom_bandplan,
)


class BandplanTest(unittest.TestCase):
    def test_builtin_segments_ordered_non_overlapping_and_valid(self) -> None:
        self.assertGreaterEqual(len(BANDPLAN_SEGMENTS), 100)
        prev_end = 0
        for seg in BANDPLAN_SEGMENTS:
            self.assertGreater(seg["end_hz"], seg["start_hz"])
            self.assertGreaterEqual(seg["start_hz"], prev_end, f"Overlap at {seg['label']}")
            self.assertIn(seg["category"], BANDPLAN_CATEGORIES)
            self.assertTrue(seg["label"].strip())
            self.assertTrue(seg["short"].strip())
            prev_end = seg["end_hz"]
        self.assertEqual(BANDPLAN_SEGMENTS[0]["start_hz"], 500_000)
        self.assertEqual(BANDPLAN_SEGMENTS[-1]["end_hz"], 1_785_000_000)

    def test_lookup_key_national_allocations(self) -> None:
        cases = [
            (518_000, "maritime", "NAVTEX"),
            (1_000_000, "broadcast", "中波"),
            (7_050_000, "amateur", "40m"),
            (10_000_000, "time", "BPM"),
            (98_500_000, "broadcast", "FM"),
            (121_500_000, "air", "航空"),
            (137_900_000, "sat", "气象"),
            (145_000_000, "amateur", "2m"),
            (156_800_000, "maritime", "海事"),
            (409_800_000, "public", "公众对讲"),
            (433_920_000, "ism", "ISM"),
            (438_500_000, "amateur", "70cm"),
            (1_090_000_000, "air", "ADS-B"),
            (1_296_000_000, "amateur", "23cm"),
            (1_420_406_000, "sat", "中性氢"),
            (1_545_000_000, "sat", "Inmarsat"),
            (1_575_420_000, "sat", "GPS L1"),
            (1_620_000_000, "sat", "铱星"),
            (1_700_000_000, "sat", "HRPT"),
            (1_750_000_000, "cellular", "1800M"),
        ]
        for freq_hz, expected_cat, keyword in cases:
            with self.subTest(freq_hz=freq_hz):
                seg = lookup_bandplan(freq_hz)
                self.assertIsNotNone(seg)
                self.assertEqual(seg["category"], expected_cat)
                self.assertIn(keyword, seg["label"])

    def test_custom_bandplan_normalization_and_priority(self) -> None:
        custom = [
            {"start_hz": 438_600_000, "end_hz": 438_400_000, "label": "本地中继", "category": "invalid_cat"},
            {"start_hz": 100_000, "end_hz": 100_000, "label": "零宽度无效"},
            {"start_hz": 200_000, "end_hz": 300_000, "label": ""},
            "bad_item",
        ]
        norm = normalize_custom_bandplan(custom)
        self.assertEqual(len(norm), 1)
        self.assertEqual(norm[0]["start_hz"], 438_400_000)
        self.assertEqual(norm[0]["end_hz"], 438_600_000)
        self.assertEqual(norm[0]["category"], "custom")
        self.assertTrue(norm[0]["custom"])

        hit = lookup_bandplan(438_500_000, custom_segments=custom)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["label"], "本地中继")

        all_segs = get_bandplan_segments(custom)
        self.assertEqual(len(all_segs), len(BANDPLAN_SEGMENTS) + 1)

    def test_unified_mode_profile_and_fallback_bw(self) -> None:
        self.assertEqual(infer_default_mode(98_500_000), "WFM")
        self.assertEqual(infer_default_mode(118_500_000), "AM")
        self.assertEqual(infer_default_mode(7_050_000), "AM")
        self.assertEqual(infer_default_mode(438_500_000), "NFM")

        self.assertEqual(infer_channel_profile(10_000_000), (-3_000.0, 3_000.0, 3_500, 500))
        self.assertEqual(infer_channel_profile(100_000_000), (-90_000.0, 90_000.0, 50_000, 10_000))
        self.assertEqual(infer_channel_profile(121_500_000), (-5_000.0, 5_000.0, 15_000, 2_500))
        self.assertEqual(infer_channel_profile(438_500_000), (-6_250.0, 6_250.0, 10_000, 2_500))

        self.assertEqual(infer_fallback_bw("AM", 7_200_000, 10_000), 6_000)
        self.assertEqual(infer_fallback_bw("AM", 121_500_000, 12_000), 10_000)
        self.assertEqual(infer_fallback_bw("WFM", 98_500_000, 220_000), 180_000)
        self.assertEqual(infer_fallback_bw("NFM", 438_500_000, 12_500), 12_500)


if __name__ == "__main__":
    unittest.main()
