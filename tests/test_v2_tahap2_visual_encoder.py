import unittest
from unittest.mock import patch

from luna.clipper import clipper, downloader, pipeline


class TestTahap2VisualEncoder(unittest.TestCase):
    def test_clipper_format_sort_avoids_ascending_vbr_and_prefers_fps(self):
        self.assertEqual(
            downloader.CLIPPER_FORMAT_SORT,
            ["lang", "res", "fps", "proto:https", "vbr"],
        )
        self.assertNotIn("+vbr", downloader.CLIPPER_FORMAT_SORT)

    def test_source_download_fmt_upgrades_720p_cropped_ratios_to_1080(self):
        self.assertEqual(pipeline._resolve_source_download_fmt("720", "9:16"), "1080")
        self.assertEqual(pipeline._resolve_source_download_fmt("720", "3:4"), "1080")
        self.assertEqual(pipeline._resolve_source_download_fmt("720", "1:1"), "1080")
        self.assertEqual(pipeline._resolve_source_download_fmt("720", "16:9"), "720")
        self.assertEqual(pipeline._resolve_source_download_fmt("1080", "9:16"), "1080")

    def test_target_output_dims_respects_target_quality_on_1080p_source(self):
        self.assertEqual(clipper._target_output_dims(1920, 1080, "9:16", "720"), (720, 1280))
        self.assertEqual(clipper._target_output_dims(1920, 1080, "9:16", "1080"), (1080, 1920))
        self.assertEqual(clipper._target_output_dims(1920, 1080, "3:4", "720"), (540, 720))
        self.assertEqual(clipper._target_output_dims(1920, 1080, "3:4", "1080"), (810, 1080))
        self.assertEqual(clipper._target_output_dims(1920, 1080, "1:1", "720"), (720, 720))
        self.assertEqual(clipper._target_output_dims(1920, 1080, "1:1", "1080"), (1080, 1080))
        self.assertEqual(clipper._target_output_dims(1920, 1080, "16:9", "720"), (1280, 720))
        self.assertEqual(clipper._target_output_dims(1920, 1080, "16:9", "1080"), (1920, 1080))

    def test_amf_vbr_peak_candidate_and_guardrail_set_explicit_bitrate_target(self):
        amf_vbr = next(
            flags for _, flags in clipper._HARDWARE_ENCODER_CANDIDATES
            if "h264_amf" in flags and "vbr_peak" in flags
        )
        self.assertEqual(amf_vbr[amf_vbr.index("-quality") + 1], "quality")
        self.assertEqual(amf_vbr[amf_vbr.index("-b:v") + 1], "4M")

        lo = clipper._with_bitrate_guardrail(amf_vbr, fps=30.0)
        self.assertEqual(lo[lo.index("-b:v") + 1], "4M")
        self.assertEqual(lo[-4:], ["-maxrate", "8M", "-bufsize", "16M"])

        hi = clipper._with_bitrate_guardrail(amf_vbr, fps=60.0)
        self.assertEqual(hi[hi.index("-b:v") + 1], "6M")
        self.assertEqual(hi[-4:], ["-maxrate", "12M", "-bufsize", "24M"])

    def test_single_pass_framing_720p_from_1080p_source_uses_exact_720_dims_and_selective_unsharp(self):
        # 1080p source cropped to 9:16 (608x1080) -> scaled to 720x1280 (upscale -> subtle unsharp)
        vf_916, w_916, h_916, _, _ = clipper._resolve_single_pass_framing(
            "dummy.mp4", 1920, 1080, 30.0, "9:16", 0.0, 10.0,
            use_face_detect=False, target_quality="720",
        )
        self.assertEqual((w_916, h_916), (720, 1280))
        self.assertIn("scale=720:1280:flags=lanczos", vf_916)
        self.assertIn("unsharp=3:3:0.30:3:3:0.0", vf_916)

        # 1080p source cropped to 1:1 (1080x1080) -> downscaled to 720x720 (downscale -> NO unsharp)
        vf_11, w_11, h_11, _, _ = clipper._resolve_single_pass_framing(
            "dummy.mp4", 1920, 1080, 30.0, "1:1", 0.0, 10.0,
            use_face_detect=False, target_quality="720",
        )
        self.assertEqual((w_11, h_11), (720, 720))
        self.assertIn("scale=720:720:flags=lanczos", vf_11)
        self.assertNotIn("unsharp", vf_11)

        # Screencast / blurred canvas honors 720p target even when source is 1080p (fixes C2 bug)
        def fake_centers(*_a, **_kw):
            clipper._FACE_TRACK_TLS.meta = (0.0, 10)
            return [(656, 0)]

        with patch.object(clipper, "_sample_face_centers", side_effect=fake_centers):
            vf_scr, w_scr, h_scr, _, fc_scr = clipper._resolve_single_pass_framing(
                "dummy.mp4", 1920, 1080, 30.0, "9:16", 0.0, 10.0,
                use_face_detect=True, framing_mode="auto", target_quality="720",
            )
        self.assertTrue(fc_scr)
        self.assertEqual((w_scr, h_scr), (720, 1280))
        self.assertIn("crop=720:1280", vf_scr)


if __name__ == "__main__":
    unittest.main()
