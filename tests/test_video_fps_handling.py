import unittest
from unittest.mock import patch

import luna.app as app_module


class TestVideoFpsHandling(unittest.TestCase):
    def test_youtube_format_selector_prefers_highest_native_fps(self):
        sel_1080 = app_module._youtube_video_format_selector("1080")
        self.assertIn("bestvideo[height=1080][fps>=50]", sel_1080)
        self.assertIn("bestvideo[height<=1080]+bestaudio", sel_1080)
        self.assertNotIn("[fps<=32]", sel_1080)

        sel_720 = app_module._youtube_video_format_selector("720")
        self.assertIn("bestvideo[height=720][fps>=50]", sel_720)
        self.assertIn("bestvideo[height<=720]+bestaudio", sel_720)
        self.assertNotIn("[fps<=32]", sel_720)

    def test_parse_ffprobe_rate(self):
        self.assertAlmostEqual(app_module._parse_ffprobe_rate("60/1"), 60.0)
        self.assertAlmostEqual(app_module._parse_ffprobe_rate("60000/1001"), 59.94, places=2)
        self.assertAlmostEqual(app_module._parse_ffprobe_rate("30000/1001"), 29.97, places=2)
        self.assertIsNone(app_module._parse_ffprobe_rate("0/0"))
        self.assertIsNone(app_module._parse_ffprobe_rate("N/A"))
        self.assertIsNone(app_module._parse_ffprobe_rate(""))

    def test_evaluate_reencode_preserves_native_fps_and_skips_original(self):
        # Original ratio skips FFmpeg re-encode completely (never re-encodes FPS)
        with patch.object(app_module, "_run_ffmpeg") as mock_ffmpeg:
            needs, src_fps, eff_fps = app_module._evaluate_video_reencode("in.mp4", "original", "30")
            self.assertFalse(needs)
            self.assertIsNone(src_fps)
            self.assertIsNone(eff_fps)
            out = app_module.format_video_target("in.mp4", ratio="original", fps="30")
            self.assertEqual(out, "in.mp4")
            mock_ffmpeg.assert_not_called()

        # Cropping 9:16 re-encodes for framing only while keeping native source FPS
        needs, _, eff_fps = app_module._evaluate_video_reencode("in.mp4", "9:16", "60")
        self.assertTrue(needs)
        self.assertIsNone(eff_fps)


if __name__ == "__main__":
    unittest.main()
