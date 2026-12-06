import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from luna.clipper import clipper


class TestMasalah4Framing(unittest.TestCase):
    def test_tripod_lock_produces_single_static_coordinate_for_jittery_talking_head(self):
        # Simulate a seated speaker with realistic +/-28px detection micro-jitter (spread ~56px < 18% of 606px = 109px)
        jitter = [(-25, 4), (18, -6), (-12, 3), (26, -5), (-18, 2), (10, -4)] * 6
        targets = [(960.0 + dx, 480.0 + dy) for dx, dy in jitter]

        smoothed = clipper._smooth_shot_trajectory(targets, crop_w=606, crop_h=1080, sample_fps=6.0)
        self.assertEqual(len(smoothed), len(targets))
        unique_pts = {(round(x, 4), round(y, 4)) for x, y in smoothed}
        self.assertEqual(len(unique_pts), 1, f"Expected Tripod-Lock single coordinate, got {len(unique_pts)}")
        lx, ly = next(iter(unique_pts))
        self.assertAlmostEqual(lx, 960.0, delta=15.0)
        self.assertAlmostEqual(ly, 480.0, delta=10.0)

    def test_zero_phase_smoothing_tracks_large_pan_smoothly_without_lag(self):
        # Subject walks from left (x=420) to right (x=1480) over 36 samples at 6 fps
        targets = [(420.0 + (1060.0 * i / 35.0), 500.0) for i in range(36)]
        smoothed = clipper._smooth_shot_trajectory(targets, crop_w=606, crop_h=1080, sample_fps=6.0)

        xs = [p[0] for p in smoothed]
        # Must move cleanly from left toward right (monotonic non-decreasing)
        self.assertLess(xs[0], 550.0)
        self.assertGreater(xs[-1], 1350.0)
        for prev, curr in zip(xs, xs[1:]):
            self.assertGreaterEqual(curr + 1e-6, prev)
        # Zero-phase property: midpoint should sit closely centered near target midpoint (~950)
        mid_x = xs[len(xs) // 2]
        self.assertAlmostEqual(mid_x, 950.0, delta=65.0)
        # Max per-sample step must stay well within gentle velocity clamp
        max_step = max(abs(b - a) for a, b in zip(xs, xs[1:]))
        self.assertLessEqual(max_step, (0.35 * 606) / 6.0 + 1.0)

    def test_screencast_no_face_activates_blurred_canvas_at_1080x1920_and_720x1280(self):
        # 1080p landscape screencast (<20% dominant face frames) -> 1080x1920 blurred canvas
        with patch("luna.clipper.clipper._sample_face_track", return_value=([(657, 0)], 0.05, 18)):
            vf, out_w, out_h, sendcmd_path, needs_fc = clipper._resolve_single_pass_framing(
                "dummy.mp4", 1920, 1080, 30.0, "9:16", 0.0, 5.0,
                use_face_detect=True, framing_mode="auto",
            )
        self.assertEqual((out_w, out_h), (1080, 1920))
        self.assertTrue(needs_fc)
        self.assertIsNone(sendcmd_path)
        self.assertIn("boxblur=", vf)
        self.assertIn("overlay=(W-w)/2:(H-h)/2", vf)

        # 720p landscape screencast -> 720x1280 blurred canvas
        with patch("luna.clipper.clipper._sample_face_track", return_value=([(438, 0)], 0.0, 12)):
            vf720, w720, h720, _, fc720 = clipper._resolve_single_pass_framing(
                "dummy.mp4", 1280, 720, 30.0, "9:16", 0.0, 5.0,
                use_face_detect=True, framing_mode="auto",
            )
        self.assertEqual((w720, h720), (720, 1280))
        self.assertTrue(fc720)
        self.assertIn("boxblur=", vf720)

    def test_standard_9x16_resolution_for_face_track_and_center_crop(self):
        # 1080p Face Track (with dominant face present -> Tripod-Lock crop) scales to 1080x1920 via lanczos
        with patch("luna.clipper.clipper._sample_face_track", return_value=([(600, 0)], 0.92, 18)):
            vf_ft, w_ft, h_ft, sc_ft, fc_ft = clipper._resolve_single_pass_framing(
                "dummy.mp4", 1920, 1080, 30.0, "9:16", 0.0, 5.0,
                use_face_detect=True, framing_mode="auto",
            )
        self.assertEqual((w_ft, h_ft), (1080, 1920))
        self.assertIsNone(sc_ft)
        self.assertFalse(fc_ft)
        self.assertIn("scale=1080:1920:flags=lanczos", vf_ft)

        # 1080p Center Crop also standardizes to 1080x1920 (no longer 606x1080)
        vf_cc, w_cc, h_cc, _, _ = clipper._resolve_single_pass_framing(
            "dummy.mp4", 1920, 1080, 30.0, "9:16", 0.0, 5.0,
            use_face_detect=False, framing_mode="auto",
        )
        self.assertEqual((w_cc, h_cc), (1080, 1920))
        self.assertIn("scale=1080:1920:flags=lanczos", vf_cc)

        # 720p Center Crop standardizes to 720x1280
        vf_720, w_720, h_720, _, _ = clipper._resolve_single_pass_framing(
            "dummy.mp4", 1280, 720, 30.0, "9:16", 0.0, 5.0,
            use_face_detect=False, framing_mode="auto",
        )
        self.assertEqual((w_720, h_720), (720, 1280))
        self.assertIn("scale=720:1280:flags=lanczos", vf_720)

    def test_live_ffmpeg_blurred_canvas_renders_clean_1080x1920_mp4(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "screencast_1080p.mp4")
            out = os.path.join(tmp, "short_blurred.mp4")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=24:duration=2.0",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2.0",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", src,
                ],
                capture_output=True, timeout=30, check=True,
            )
            clipper.crop_clip_local(src, 0.2, 1.6, "9:16", out, use_face_detect=True, framing_mode="auto")
            self.assertTrue(os.path.isfile(out))
            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", out,
                ],
                capture_output=True, text=True, timeout=10, check=True,
            )
            self.assertEqual(probe.stdout.strip(), "1080x1920")


if __name__ == "__main__":
    unittest.main()
