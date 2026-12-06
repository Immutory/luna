import os
import unittest
from unittest.mock import patch

from luna.clipper import clipper


class TestTahap3FaceTrack(unittest.TestCase):
    def test_safe_zone_tripod_lock_locks_seated_speaker_with_22pct_drift(self):
        # Seated speaker on 720p (crop_w=404) drifting ~88px (21.8% of 404px): old 18% failed!
        targets = [
            (640.0 + (44.0 if (i % 8) < 4 else -44.0), 360.0 + (10.0 if i % 2 == 0 else -10.0))
            for i in range(40)
        ]
        smoothed = clipper._smooth_shot_trajectory(targets, crop_w=404, crop_h=720, sample_fps=6.0)
        unique_pts = {(round(x, 4), round(y, 4)) for x, y in smoothed}
        self.assertEqual(len(unique_pts), 1, f"Seated speaker must lock 100% static, got {len(unique_pts)} pts")

    def test_soft_pull_deadzone_eliminates_violent_teleport_on_sudden_step(self):
        # Sudden 400px outlier excursion inside a single shot must NEVER teleport >50px per sample
        targets = [(960.0, 500.0)] * 10 + [(560.0, 500.0)] * 10 + [(960.0, 500.0)] * 10
        smoothed = clipper._smooth_shot_trajectory(targets, crop_w=608, crop_h=1080, sample_fps=6.0)
        max_step = max(abs(b[0] - a[0]) for a, b in zip(smoothed, smoothed[1:]))
        self.assertLessEqual(max_step, 50.0)

    def test_merge_micro_shots_eliminates_transient_opening_and_mid_glitches(self):
        s0 = [(0, {"faces": [], "saliency": (10.0, 500.0)})]  # 0.17s glitch at frame 0..5
        s1 = [(i, {"faces": [], "saliency": (960.0, 500.0)}) for i in range(1, 30)]  # 5s real shot
        s2 = [(30, {"faces": [], "saliency": (50.0, 500.0)})]  # 0.2s mid-glitch
        s3 = [(i, {"faces": [], "saliency": (1200.0, 500.0)}) for i in range(31, 60)]  # 5s real shot
        merged_shots, merged_spans = clipper._merge_micro_shots(
            [s0, s1, s2, s3], [0, 5, 150, 156], total_frames=300, safe_fps=30.0, min_shot_seconds=0.45
        )
        self.assertEqual(len(merged_shots), 2)
        self.assertEqual(merged_spans[0][0], 0)
        self.assertEqual(merged_spans[-1][1], 300)
        # First real shot starts cleanly at frame 0 (no 0.17s jump!)
        self.assertEqual(merged_shots[0], s1)
        self.assertEqual(merged_shots[1], s3)

    def test_moving_pan_uses_subpixel_scale_first_yuv444p_exact1_filtergraph(self):
        centers = [(400 + i * 2, 0) for i in range(60)]
        float_origins = [(400.0 + i * 1.5, 0.0) for i in range(60)]

        def fake_centers(*_a, **_kw):
            clipper._FACE_TRACK_TLS.meta = (0.95, 20)
            clipper._FACE_TRACK_TLS.float_origins = float_origins
            clipper._FACE_TRACK_TLS.is_pip_screencast = False
            return centers

        with patch.object(clipper, "_sample_face_centers", side_effect=fake_centers):
            vf, out_w, out_h, sendcmd_path, needs_fc = clipper._resolve_single_pass_framing(
                "dummy.mp4", 1920, 1080, 30.0, "9:16", 0.0, 2.0,
                use_face_detect=True, framing_mode="auto", target_quality="1080",
            )
        try:
            self.assertEqual((out_w, out_h), (1080, 1920))
            self.assertFalse(needs_fc)
            self.assertIsNotNone(sendcmd_path)
            self.assertIn("flags=bilinear", vf)
            self.assertIn("format=yuv444p", vf)
            self.assertIn(":exact=1", vf)
            self.assertIn("format=yuv420p", vf)
            # Ensure bilinear scale precedes sendcmd and crop@c
            self.assertLess(vf.index("flags=bilinear"), vf.index("sendcmd="))
            self.assertLess(vf.index("sendcmd="), vf.index("crop@c=1080:1920:"))
        finally:
            if sendcmd_path and os.path.exists(sendcmd_path):
                os.remove(sendcmd_path)

    def test_small_pip_screencast_activates_blurred_canvas_in_auto_9x16(self):
        def fake_centers(*_a, **_kw):
            clipper._FACE_TRACK_TLS.meta = (0.95, 20)
            clipper._FACE_TRACK_TLS.is_pip_screencast = True
            return [(656, 0)]

        with patch.object(clipper, "_sample_face_centers", side_effect=fake_centers):
            vf, out_w, out_h, sendcmd_path, needs_fc = clipper._resolve_single_pass_framing(
                "dummy.mp4", 1920, 1080, 30.0, "9:16", 0.0, 10.0,
                use_face_detect=True, framing_mode="auto", target_quality="720",
            )
        self.assertTrue(needs_fc)
        self.assertIsNone(sendcmd_path)
        self.assertEqual((out_w, out_h), (720, 1280))
        self.assertIn("boxblur=", vf)


if __name__ == "__main__":
    unittest.main()
