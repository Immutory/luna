import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yt_dlp

import luna.app as app_module
from luna import cookies, ffmpeg_setup, studio_service
from luna.app import ProcessRequest, friendly_error_message
from luna.clipper import downloader, highlights, local_scorer, pipeline


class TestStudioFfmpegFixes(unittest.TestCase):
    def test_escape_ffmpeg_filter_path_real_ffmpeg(self):
        if not ffmpeg_setup.ensure_ffmpeg():
            self.skipTest("FFmpeg required for filtergraph escape verification")

        with tempfile.TemporaryDirectory() as tmp:
            tricky_dir = os.path.join(tmp, "O'Brien's", "clip[1],test;a=b (1)")
            os.makedirs(tricky_dir, exist_ok=True)
            ass_path = os.path.join(tricky_dir, "my'sub[0],v1;x.ass")
            with open(ass_path, "w", encoding="utf-8") as fh:
                fh.write(
                    "[Script Info]\nScriptType: v4.00+\n[V4+ Styles]\n"
                    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                    "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
                    "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
                    "MarginL, MarginR, MarginV, Encoding\n"
                    "Style: Default,Arial,20,&H00FFFFFF,&H0000FFFF,&H00000000,&H00000000,"
                    "0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1\n"
                    "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, "
                    "MarginV, Effect, Text\n"
                    "Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,Hello\n"
                )

            esc_ass = studio_service._escape_ffmpeg_filter_path(ass_path)
            esc_dir = studio_service._escape_ffmpeg_filter_path(tricky_dir)
            filt = f"ass=filename='{esc_ass}':fontsdir='{esc_dir}'"

            res_vf = subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=320x240:d=0.2", "-vf", filt, "-f", "null", "-"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertEqual(res_vf.returncode, 0, res_vf.stderr[-300:])

            res_fc = subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=320x240:d=0.2",
                    "-filter_complex", f"[0:v]{filt}[vout]", "-map", "[vout]", "-f", "null", "-",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self.assertEqual(res_fc.returncode, 0, res_fc.stderr[-300:])

    def test_extract_ffmpeg_error_skips_stream_metadata_and_handles_known_causes(self):
        noisy_stderr = (
            "ffmpeg version 7.1 Copyright (c) 2000-2024 the FFmpeg developers\n"
            "  built with gcc 13.2.0\n"
            "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'clip.mp4':\n"
            "  Metadata:\n"
            "    major_brand     : isom\n"
            "  Duration: 00:01:03.00, start: 0.000000, bitrate: 1500 kb/s\n"
            "  Stream #0:0[0x1](und): Video: h264 (High), yuv420p, 1080x1920, 30 fps\n"
            "  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo, fltp, 127 kb/s (default)\n"
            "[AVFilterGraph @ 00000269] Unable to parse graph description substring: xyz\n"
            "Error opening output files: Invalid argument\n"
        )
        msg = studio_service._extract_ffmpeg_error(noisy_stderr)
        self.assertNotIn("48000 Hz", msg)
        self.assertIn("Invalid argument", msg)
        self.assertLessEqual(len(msg), 220)

        libass_err = "[AVFilterGraph @ 0x1] No such filter: 'ass'\n"
        self.assertIn("libass", studio_service._extract_ffmpeg_error(libass_err))

        x264_err = "Unknown encoder 'libx264'\n"
        self.assertIn("libx264", studio_service._extract_ffmpeg_error(x264_err))

        disk_err = "av_interleaved_write_frame(): No space left on device\n"
        self.assertIn("disk is full", studio_service._extract_ffmpeg_error(disk_err).lower())


class TestLivestreamGuardFixes(unittest.TestCase):
    def test_rejects_active_or_upcoming_livestream_but_allows_finished_vod(self):
        self.assertTrue(downloader.is_active_livestream_info({"is_live": True, "live_status": "is_live"}))
        self.assertTrue(downloader.is_active_livestream_info({"is_live": False, "live_status": "is_upcoming"}))
        self.assertFalse(downloader.is_active_livestream_info({"is_live": False, "live_status": "was_live"}))
        self.assertFalse(downloader.is_active_livestream_info({"is_live": False, "live_status": "post_live"}))
        self.assertFalse(downloader.is_active_livestream_info({"id": "vid1", "duration": 600}))

        ydl = yt_dlp.YoutubeDL({"quiet": True, "match_filter": downloader.reject_active_livestream_filter})
        with self.assertRaises(downloader.ActiveLivestreamError) as ctx_live:
            ydl._match_entry({"id": "l1", "title": "Live Now", "is_live": True, "live_status": "is_live"})
        self.assertIn("still in progress", str(ctx_live.exception))
        self.assertFalse(cookies.is_cookie_retryable_youtube_error(ctx_live.exception))
        self.assertEqual(friendly_error_message(ctx_live.exception), str(ctx_live.exception))

        with self.assertRaises(downloader.ActiveLivestreamError) as ctx_up:
            ydl._match_entry({"id": "u1", "title": "Upcoming", "is_live": False, "live_status": "is_upcoming"})
        self.assertIn("not started yet", str(ctx_up.exception))
        self.assertFalse(cookies.is_cookie_retryable_youtube_error(ctx_up.exception))

        self.assertIsNone(ydl._match_entry({"id": "w1", "title": "Replay VOD", "is_live": False, "live_status": "was_live"}))
        self.assertIn("not started yet", friendly_error_message(RuntimeError("This live event will begin in 20 minutes")))

    def test_pipeline_does_not_swallow_active_livestream_error(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(pipeline, "_load_download_info_sidecar", return_value=None), \
                patch.object(pipeline, "probe_youtube_metadata", side_effect=downloader.ActiveLivestreamError("live now")), \
                patch.object(pipeline, "download_youtube_local") as mock_dl:
            with self.assertRaises(downloader.ActiveLivestreamError):
                pipeline.generate_shorts(
                    "https://www.youtube.com/live/8Hwj3wuzvGk",
                    num_clips=5,
                    out_dir=tmp,
                    fast_mode=True,
                    zero_api=True,
                )
        mock_dl.assert_not_called()


class TestClipCountFixes(unittest.TestCase):
    def test_global_rank_and_fallback_pool_fill_all_requested_clips(self):
        pool = [
            {
                "start_time": float(i * 60),
                "end_time": float(i * 60 + 45),
                "score": 95 - i,
                "title": f"Clip {i + 1}",
                "caption": f"Cap {i + 1}",
            }
            for i in range(12)
        ]

        def short_stage2(_prompt):
            return json.dumps({"selected": [{"id": i, "score": 95 - i} for i in range(8)]})

        ranked = highlights._global_rank_candidates(
            pool,
            num_clips=10,
            content_type="talk",
            clean_focus="",
            lang_rule="English",
            llm_fn=short_stage2,
        )
        self.assertEqual(len(ranked), 10)

        focused = highlights._global_rank_candidates(
            pool,
            num_clips=10,
            content_type="talk",
            clean_focus="specific topic",
            lang_rule="English",
            llm_fn=short_stage2,
        )
        self.assertEqual(len(focused), 8)

        segs = [{"start": float(i * 10), "end": float(i * 10 + 9.5), "text": f"Sentence number {i} finished clearly."} for i in range(60)]
        llm_stage1 = [
            {"first": i * 5, "last": i * 5 + 4, "score": 90 - i, "standalone": i < 8, "story_complete": i < 8}
            for i in range(11)
        ]
        res = highlights.get_highlights(
            {"duration": 600.0, "segments": segs},
            num_clips=10,
            llm_fn=lambda _p: json.dumps({"clips": llm_stage1}),
            zero_api=False,
        )
        self.assertEqual(len(res["highlights"]), 10)

    def test_local_scorer_reaches_10_clips_on_repetitive_single_topic_transcript(self):
        segs = []
        t = 0.0
        for i in range(130):
            txt = f"Pembahasan topik sama soal strategi trading saham harian bagian {i} dan manajemen risiko modal."
            segs.append({"start": round(t, 2), "end": round(t + 4.8, 2), "text": txt})
            t += 5.0

        picks = local_scorer.score_segments_locally(
            segs,
            duration=t,
            num_clips=10,
            min_clip_s=40.0,
            max_clip_s=55.0,
            clip_language="id",
        )
        self.assertEqual(len(picks), 10)
        ordered = sorted(picks, key=lambda x: x["start_time"])
        for a, b in zip(ordered, ordered[1:]):
            self.assertLessEqual(a["end_time"], b["start_time"])

    def test_pipeline_and_worker_expose_shortfall_note(self):
        segs = [{"start": float(i * 5), "end": float(i * 5 + 4.8), "text": f"Short talk line {i}."} for i in range(40)]
        stub_hl = {
            "highlights": [
                {"start_time": 0.0, "end_time": 45.0, "score": None, "clip_mode": "zero_api", "signal_tags": ["Moment Peak"]},
                {"start_time": 50.0, "end_time": 95.0, "score": None, "clip_mode": "zero_api", "signal_tags": ["Moment Peak"]},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            fake_src = os.path.join(tmp, "src.mp4")
            with open(fake_src, "wb") as fh:
                fh.write(b"fake")
            fake_shorts = [
                {"clip_url": os.path.join(tmp, "c1.mp4"), "start_time": 0.0, "end_time": 45.0, "clip_mode": "zero_api", "signal_tags": ["Moment Peak"]},
                {"clip_url": os.path.join(tmp, "c2.mp4"), "start_time": 50.0, "end_time": 95.0, "clip_mode": "zero_api", "signal_tags": ["Moment Peak"]},
            ]
            with patch.object(pipeline, "download_youtube_local", return_value=fake_src), \
                    patch.object(pipeline, "transcribe_local", return_value={"duration": 200.0, "segments": segs, "provider": "YouTube Captions"}), \
                    patch.object(pipeline, "get_highlights", return_value=stub_hl), \
                    patch.object(pipeline, "crop_highlights_local", return_value=fake_shorts), \
                    patch.object(pipeline, "get_last_download_info", return_value={"title": "Short Demo", "channel": "Demo"}):
                out = pipeline.generate_shorts(fake_src, num_clips=10, out_dir=tmp, fast_mode=False, zero_api=True)

            self.assertEqual(out["requested_clips"], 10)
            self.assertEqual(out["generated_clips"], 2)
            self.assertEqual(out["failed_clips"], 0)
            self.assertIn("Generated 2 of 10 requested clips", out["clip_count_note"])

            c1 = os.path.join(tmp, "c1.mp4")
            with open(c1, "wb") as fh:
                fh.write(b"mp4")
            app_module.jobs["shortfall_job"] = {
                "id": "shortfall_job",
                "status": "queued",
                "stage": "queued",
                "progress": 0.0,
                "logs": [],
                "cancelled": False,
            }
            try:
                req = ProcessRequest(url="https://www.youtube.com/watch?v=aqz-KE-bpKQ", action="type_yt_ai_clip", num_clips=10)
                with patch.object(app_module, "OUTPUT_DIR", tmp), \
                        patch.object(app_module, "generate_shorts", return_value={
                            "shorts": [{"clip_url": c1, "start_time": 0.0, "end_time": 45.0, "clip_mode": "zero_api", "signal_tags": ["Moment Peak"]}],
                            "requested_clips": 10,
                            "generated_clips": 1,
                            "failed_clips": 0,
                            "clip_count_note": "Generated 1 of 10 requested clips (video duration or non-overlapping segment limits reached).",
                            "scoring_mode": "local",
                            "title": "Demo",
                            "channel": "Demo",
                        }), \
                        patch.object(app_module, "_save_project_to_vault", return_value=None):
                    app_module._worker_process("shortfall_job", req)
                job_state = app_module.jobs["shortfall_job"]
                self.assertEqual(job_state["requested_clips"], 10)
                self.assertEqual(job_state["generated_clips"], 1)
                self.assertIn("Generated 1 of 10 requested clips", job_state.get("warning", ""))
            finally:
                app_module.jobs.pop("shortfall_job", None)


if __name__ == "__main__":
    unittest.main()
