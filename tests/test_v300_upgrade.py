import json
import os
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from luna import app as luna_app, ffmpeg_setup, studio_service
from luna.__version__ import __version__
from luna.clipper import clipper, downloader, highlights, local_scorer, pipeline, transcriber


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ASSETS_DIR = os.path.join(ROOT_DIR, "luna", "assets")
TEMPLATES_DIR = os.path.join(ROOT_DIR, "luna", "templates")


def _probe_video_meta(path: str) -> dict:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def _make_sample_mp4(path: str, *, width: int = 1280, height: int = 720, duration: float = 12.0, fps: int = 30) -> None:
    assert ffmpeg_setup.ensure_ffmpeg()
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate={fps}:duration={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={duration}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            path,
        ],
        check=True,
    )


class TestYoutubeJson3AndPartialDownload(unittest.TestCase):
    def test_parse_json3_rolling_dedupe_and_monotonic_words(self):
        payload = {
            "events": [
                {
                    "tStartMs": 1000,
                    "dDurationMs": 2200,
                    "segs": [
                        {"utf8": "Hello", "tOffsetMs": 0},
                        {"utf8": " world", "tOffsetMs": 400},
                        {"utf8": " today", "tOffsetMs": 900},
                    ],
                },
                {
                    "tStartMs": 3200,
                    "dDurationMs": 2200,
                    "segs": [
                        {"utf8": "world", "tOffsetMs": 0},
                        {"utf8": " today", "tOffsetMs": 200},
                        {"utf8": " is awesome", "tOffsetMs": 700},
                    ],
                },
            ]
        }
        parsed = transcriber._parse_json3_content(json.dumps(payload))
        segs = parsed["segments"]
        words = parsed["words"]
        self.assertGreaterEqual(len(segs), 2)
        self.assertTrue(any("awesome" in s["text"] for s in segs))
        self.assertTrue(len(words) >= 4)
        for i in range(1, len(words)):
            self.assertGreaterEqual(words[i]["start"], words[i - 1]["start"])
            self.assertGreater(words[i]["end"], words[i]["start"])

    def test_extract_heatmap_and_merge_clip_ranges(self):
        heat = downloader._extract_heatmap(
            {
                "heatmap": [
                    {"start_time": 0.0, "end_time": 10.0, "value": 0.2},
                    {"start_time": 10.0, "end_time": 20.0, "value": 0.96},
                ]
            }
        )
        self.assertEqual(len(heat), 2)
        self.assertAlmostEqual(heat[1]["value"], 0.96)
        merged = downloader.merge_clip_ranges([(10.0, 25.0), (28.0, 40.0), (90.0, 100.0)], duration=120.0, padding=5.0)
        self.assertEqual(len(merged), 2)
        self.assertAlmostEqual(merged[0][0], 5.0)
        self.assertAlmostEqual(merged[0][1], 45.0)

    def test_sync_section_offset_live_fft(self):
        if not ffmpeg_setup.ensure_ffmpeg():
            self.skipTest("FFmpeg required for live FFT audio offset test")
        with tempfile.TemporaryDirectory() as tmp:
            ref_wav = os.path.join(tmp, "ref.wav")
            sec_wav = os.path.join(tmp, "sec.wav")
            # Build distinctive modulated pulsed tone so envelope cross-correlation locks sharply
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "aevalsrc=0.5*sin(2*PI*80*t)*(0.5+0.5*sin(2*PI*0.9*t+0.25*t*t)):s=16000:d=22",
                    ref_wav,
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    "7.4",
                    "-i",
                    ref_wav,
                    "-t",
                    "12.5",
                    sec_wav,
                ],
                check=True,
            )
            aligned = downloader.sync_section_offset(sec_wav, ref_wav, expected_start=9.5)
            self.assertLess(abs(aligned - 7.4), 0.25)


class TestHybridAndZeroApiHighlights(unittest.TestCase):
    def test_zero_api_highlight_scoring_and_peak_time(self):
        segs = [
            {"start": 0.0, "end": 8.0, "text": "intro filler talking slowly about nothing special."},
            {"start": 8.0, "end": 18.0, "text": "Wait! Kenapa rahasia python async ini wajib kalian tahu?"},
            {"start": 18.0, "end": 30.0, "text": "Ini fatal kalau salah konsep benchmark concurrency!"},
            {"start": 30.0, "end": 42.0, "text": "Kesimpulannya pakai asyncio gather dengan limit."},
            {"start": 42.0, "end": 55.0, "text": "Outro terima kasih sudah menonton video hari ini."},
        ]
        heatmap = [{"start": 12.0, "end": 28.0, "value": 0.98}]
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "OPENAI_API_KEY": "", "GROQ_API_KEY": ""}, clear=False):
            out = highlights.get_highlights(
                {"duration": 55.0, "segments": segs},
                num_clips=1,
                heatmap=heatmap,
                focus_prompt="python async",
                zero_api=True,
            )
        items = out["highlights"]
        self.assertEqual(len(items), 1)
        h = items[0]
        self.assertIn("peak_time", h)
        self.assertGreaterEqual(h["peak_time"], h["start_time"])
        self.assertLessEqual(h["peak_time"], h["end_time"])

    def test_compile_mode_builds_multi_segment_clips(self):
        segs = [{"start": i * 6.0, "end": i * 6.0 + 5.5, "text": f"Poin penting nomor {i}!"} for i in range(12)]
        res = local_scorer.score_segments_locally(
            segs,
            duration=72.0,
            num_clips=1,
            compile_mode=True,
            clip_language="id",
        )
        self.assertEqual(len(res), 1)
        self.assertTrue(res[0].get("segments"))
        self.assertGreaterEqual(len(res[0]["segments"]), 2)

    def test_llm_prompt_receives_replayed_tags_and_focus_prompt(self):
        captured = []
        segs = [
            {"start": 0.0, "end": 12.0, "text": "Segmen satu tentang database indexing."},
            {"start": 12.0, "end": 26.0, "text": "Segmen dua bagian paling ramai ditonton ulang!"},
            {"start": 26.0, "end": 40.0, "text": "Segmen tiga cara optimasi query."},
        ]
        heatmap = [{"start": 14.0, "end": 24.0, "value": 0.91}]

        def fake_llm(prompt: str) -> str:
            captured.append(prompt)
            return json.dumps({"clips": [{"first": 0, "last": 2, "score": 92, "title": "Query Fast", "caption": "Nice"}]})

        out = highlights.get_highlights(
            {"duration": 40.0, "segments": segs},
            num_clips=1,
            llm_fn=fake_llm,
            heatmap=heatmap,
            focus_prompt="database query",
            zero_api=False,
        )
        self.assertEqual(len(out["highlights"]), 1)
        self.assertTrue(captured)
        self.assertIn("[REPLAYED 91%]", captured[0])
        self.assertIn("database query", captured[0])


class TestSmartFramingV3AndFfmpegQuality(unittest.TestCase):
    def test_build_hook_segments_places_climax_first(self):
        short_segs = clipper.build_hook_segments(2.0, 9.0, peak_time=5.0, duration=20.0)
        self.assertEqual(short_segs, [(2.0, 9.0)])

        hook_segs = clipper.build_hook_segments(10.0, 40.0, peak_time=21.0, duration=60.0)
        self.assertEqual(len(hook_segs), 2)
        self.assertEqual(hook_segs[0], (21.0, 26.0))
        self.assertEqual(hook_segs[1], (10.0, 40.0))

    def test_dual_face_and_gaming_filter_builders(self):
        dual_vf = clipper._resolve_dual_face_vf(
            {
                "shots": [
                    {
                        "s": 0.0,
                        "e": 10.0,
                        "tracks": [
                            {"cx": 420.0, "cy": 450.0, "w": 220.0, "h": 260.0},
                            {"cx": 1500.0, "cy": 450.0, "w": 220.0, "h": 260.0},
                        ],
                    }
                ]
            },
            1920,
            1080,
            "9:16",
        )
        self.assertIsNotNone(dual_vf)
        vf_str, out_w, out_h = dual_vf
        self.assertIn("lanczos", vf_str)
        self.assertIn("vstack=inputs=2", vf_str)
        self.assertGreater(out_w, 0)
        self.assertGreater(out_h, out_w)

        fc = {"cx": 0.32, "cy": 0.15, "w": 0.14, "h": 0.20, "rect": (0.25, 0.05, 0.38, 0.25)}
        shifted_x = clipper._gameplay_avoid_facecam(600, 720, fc, 1920)
        self.assertGreater(shifted_x, 600)
        gaming_vf = clipper._resolve_gaming_vf({"facecam": fc, "shots": []}, 1920, 1080, "9:16")
        self.assertIsNotNone(gaming_vf)
        self.assertIn("vstack=inputs=2", gaming_vf[0])

    def test_single_pass_multi_segment_and_baseline_quality(self):
        if not ffmpeg_setup.ensure_ffmpeg():
            self.skipTest("FFmpeg required for live quality regression test")
        with tempfile.TemporaryDirectory() as tmp:
            src_mp4 = os.path.join(tmp, "source.mp4")
            base_out = os.path.join(tmp, "baseline.mp4")
            hook_out = os.path.join(tmp, "hook_concat.mp4")
            _make_sample_mp4(src_mp4, width=1280, height=720, duration=12.0, fps=30)

            clipper.crop_clip_local(src_mp4, 1.0, 5.0, "9:16", base_out, use_face_detect=False)
            clipper.crop_clip_local(
                src_mp4,
                1.0,
                10.0,
                "9:16",
                hook_out,
                use_face_detect=False,
                segments=[(8.0, 10.0), (1.0, 5.0)],
            )
            base_meta = _probe_video_meta(base_out)
            hook_meta = _probe_video_meta(hook_out)

            b_vid = next(s for s in base_meta["streams"] if s["codec_type"] == "video")
            b_aud = next((s for s in base_meta["streams"] if s["codec_type"] == "audio"), None)
            self.assertEqual((b_vid["width"], b_vid["height"]), (720, 1280))
            self.assertEqual(b_vid["r_frame_rate"], "30/1")
            self.assertEqual(b_vid["pix_fmt"], "yuv420p")
            self.assertIsNotNone(b_aud)

            h_vid = next(s for s in hook_meta["streams"] if s["codec_type"] == "video")
            h_aud = next((s for s in hook_meta["streams"] if s["codec_type"] == "audio"), None)
            h_dur = float(hook_meta["format"]["duration"])
            self.assertEqual((h_vid["width"], h_vid["height"]), (720, 1280))
            self.assertEqual(h_vid["pix_fmt"], "yuv420p")
            self.assertIsNotNone(h_aud)
            self.assertGreater(h_dur, 5.5)
            self.assertLess(h_dur, 6.8)

            # Verify silent video multi-segment gaming split renders cleanly without audio stream failure
            silent_mp4 = os.path.join(tmp, "silent.mp4")
            gaming_multi_out = os.path.join(tmp, "gaming_multi.mp4")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                    "-i", "testsrc2=size=1280x720:rate=30:duration=8",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", silent_mp4,
                ],
                check=True,
            )
            clipper.crop_clip_local(
                silent_mp4, 0.5, 7.5, "9:16", gaming_multi_out,
                use_face_detect=False, framing_mode="gaming", segments=[(5.0, 7.0), (0.5, 3.0)],
            )
            gm_meta = _probe_video_meta(gaming_multi_out)
            gm_vid = next(s for s in gm_meta["streams"] if s["codec_type"] == "video")
            self.assertEqual((gm_vid["width"], gm_vid["height"]), (720, 1280))
            self.assertEqual(gm_vid["pix_fmt"], "yuv420p")


class TestStudioKaraokePreviewTranslateBatch(unittest.TestCase):
    def test_bundled_fonts_and_presets_contract(self):
        fonts_dir = os.path.join(ASSETS_DIR, "fonts")
        for font_name in (
            "Anton-Regular.ttf",
            "BebasNeue-Regular.ttf",
            "Poppins-Bold.ttf",
            "Poppins-ExtraBold.ttf",
            "Montserrat-Regular.ttf",
            "Montserrat-Bold.ttf",
        ):
            fp = os.path.join(fonts_dir, font_name)
            self.assertTrue(os.path.isfile(fp), f"Missing font {font_name}")
            self.assertGreater(os.path.getsize(fp), 20_000)

        for key in ("selene", "luna-karaoke", "luna-clean", "luna-focus"):
            self.assertIn(key, studio_service.STUDIO_SUB_PRESETS)
        for removed in ("luna-box", "luna-punch"):
            self.assertNotIn(removed, studio_service.STUDIO_SUB_PRESETS)
        self.assertEqual(studio_service.STUDIO_SUB_PRESETS["luna-clean"]["highlight_color"], "#34D399")
        self.assertEqual(studio_service.STUDIO_SUB_PRESETS["luna-focus"]["highlight_color"], "#FFFFFF")

    def test_karaoke_ass_word_highlights_and_fontsdir(self):
        cues = [{"start": 0.5, "end": 3.0, "text": "Hello Luna World"}]
        words = [
            {"start": 0.5, "end": 1.1, "text": "Hello"},
            {"start": 1.2, "end": 1.9, "text": "Luna"},
            {"start": 2.0, "end": 2.9, "text": "World"},
        ]
        selene_ass = studio_service._build_studio_ass(cues, 0.0, 4.0, 1080, 1920, 1.0, 50.0, 78.0, "selene", words=words)
        self.assertIn("Style: Selene", selene_ass)
        self.assertNotIn("{\\c&H", selene_ass)

        karaoke_ass = studio_service._build_studio_ass(
            cues, 0.0, 4.0, 1080, 1920, 1.0, 50.0, 78.0, "luna-karaoke", words=words
        )
        self.assertIn("Style: LunaK,Poppins ExtraBold", karaoke_ass)
        self.assertIn("{\\c&H24BFFB&}", karaoke_ass)

        # Fallback evenly distributes when edited cue text differs from original words
        edited_cues = [{"start": 0.5, "end": 3.0, "text": "Teks baru diedit"}]
        edited_resolved = studio_service._cue_resolved_words(edited_cues, words, 0.0, 4.0)
        self.assertEqual([w["text"] for w in edited_resolved], ["Teks", "baru", "diedit"])

        filt, tmp_ass = studio_service._prepare_ai_clip_ass_filter(
            cues, 0.0, 4.0, 1080, 1920, 1.0, 50.0, 78.0, "luna-karaoke", words=words
        )
        try:
            self.assertIsNotNone(filt)
            self.assertIn("fontsdir=", filt)
        finally:
            if tmp_ass and os.path.exists(tmp_ass):
                os.remove(tmp_ass)

    def test_live_preview_frame_translate_and_batch_export(self):
        if not ffmpeg_setup.ensure_ffmpeg():
            self.skipTest("FFmpeg required for live studio preview/batch test")
        with tempfile.TemporaryDirectory() as tmp:
            clip_path = os.path.join(tmp, "clip_01.mp4")
            _make_sample_mp4(clip_path, width=1280, height=720, duration=5.0, fps=30)
            proj = {"id": "p_test", "action": "type_yt_ai_clip", "files": [{"id": "clip_1", "file_path": clip_path}]}
            fake_resolved = (proj, tmp, proj["files"][0], clip_path, None)
            cues = [{"start": 0.4, "end": 3.5, "text": "BOLD TEXT HERE"}]

            with patch.object(studio_service, "_resolve_project_clip", return_value=fake_resolved):
                jpg, err = studio_service.render_studio_preview_frame(
                    "p_test",
                    "clip_1",
                    {"timestamp": 1.2, "start": 0.0, "end": 4.5, "subStyle": "luna-karaoke", "cues": cues, "cropRatio": "9:16"},
                )
                self.assertIsNone(err)
                self.assertIsNotNone(jpg)
                self.assertTrue(jpg.startswith(b"\xff\xd8"))

                with patch.dict(os.environ, {"LLM_PROVIDER": "local"}, clear=False):
                    local_res, local_err = studio_service.translate_studio_cues("p_test", "clip_1", "id", cues)
                self.assertIsNone(local_res)
                self.assertIn("AI provider", local_err or "")

                with (
                    patch.dict(os.environ, {"LLM_PROVIDER": "gemini", "GEMINI_API_KEY": "test-key"}, clear=False),
                    patch(
                        "luna.clipper.llm.call_llm",
                        return_value=json.dumps({"items": [{"id": 0, "text": "TEKS TEBAL DI SINI"}]}),
                    ),
                ):
                    tr_data, tr_err = studio_service.translate_studio_cues(
                        "p_test", "clip_1", "id", [{**cues[0], "splitTime": 1.8}]
                    )
                self.assertIsNone(tr_err)
                self.assertEqual(tr_data["cues"][0]["start"], 0.4)
                self.assertEqual(tr_data["cues"][0]["end"], 3.5)
                self.assertEqual(tr_data["cues"][0]["text"], "TEKS TEBAL DI SINI")
                self.assertNotIn("splitTime", tr_data["cues"][0])
                self.assertEqual([w["text"] for w in tr_data["words"]], ["TEKS", "TEBAL", "DI", "SINI"])

                batch = studio_service.export_studio_batch(
                    "p_test",
                    "clip_1",
                    {"start": 0.0, "end": 3.0, "subStyle": "luna-clean", "cues": tr_data["cues"], "words": tr_data["words"]},
                    ["9:16", "1:1"],
                )
                self.assertEqual(batch["errors"], [])
                self.assertEqual(len(batch["exports"]), 2)
                ratios = {item["ratio"]: item for item in batch["exports"]}
                self.assertGreater(ratios["9:16"]["height"], ratios["9:16"]["width"])
                self.assertEqual(ratios["1:1"]["width"], ratios["1:1"]["height"])
                for item in batch["exports"]:
                    self.assertIn("/api/studio/p_test/download-export/", item["url"])
                    self.assertTrue(os.path.isfile(os.path.join(tmp, studio_service.STUDIO_EXPORTS_DIR, item["filename"])))


class TestApiRoutesAndAntislopContracts(unittest.TestCase):
    def test_process_api_zero_api_bypass_vs_strict_default(self):
        client = TestClient(luna_app.app)
        base_payload = {"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "action": "type_yt_ai_clip", "num_clips": 2}
        with patch.object(luna_app, "_missing_ai_clip_api_keys", return_value=["Missing GEMINI_API_KEY"]):
            bad = client.post("/api/process", json={**base_payload, "zero_api": False})
            self.assertEqual(bad.status_code, 400)
            self.assertEqual(bad.headers.get("X-Luna-Error-Code"), "MISSING_API_KEYS")

            with patch.object(luna_app, "_worker_process") as mock_task:
                ok = client.post(
                    "/api/process",
                    json={
                        **base_payload,
                        "framing_mode": "dual_face",
                        "fast_mode": False,
                        "zero_api": True,
                        "focus_prompt": "coding",
                        "compile_mode": True,
                        "hook_5s": True,
                    },
                )
            self.assertEqual(ok.status_code, 200)
            req_obj = mock_task.call_args.args[1]
            self.assertEqual(req_obj.framing_mode, "dual_face")
            self.assertFalse(req_obj.fast_mode)
            self.assertTrue(req_obj.zero_api)
            self.assertEqual(req_obj.focus_prompt, "coding")
            self.assertTrue(req_obj.compile_mode)
            self.assertTrue(req_obj.hook_5s)

    def test_studio_v3_routes_end_to_end(self):
        client = TestClient(luna_app.app)
        with patch.object(studio_service, "render_studio_preview_frame", return_value=(b"\xff\xd8\xff\xe0test", None)):
            res = client.post("/api/studio/proj1/preview-frame/c1", json={"timestamp": 1.0, "subStyle": "luna-karaoke"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.headers["content-type"], "image/jpeg")

        with patch.object(
            studio_service,
            "translate_studio_cues",
            return_value=({"cues": [{"start": 0.0, "end": 2.0, "text": "Halo"}], "words": [], "target_lang": "id"}, None),
        ):
            res_tr = client.post("/api/studio/proj1/translate/c1", json={"targetLang": "id", "cues": [{"start": 0.0, "end": 2.0, "text": "Hello"}]})
            self.assertEqual(res_tr.status_code, 200)
            self.assertEqual(res_tr.json()["cues"][0]["text"], "Halo")

        with patch.object(
            studio_service,
            "export_studio_batch",
            return_value={"exports": [{"ratio": "9:16", "filename": "a.mp4", "url": "/api/studio/proj1/download-export/a.mp4", "sizeBytes": 100, "width": 720, "height": 1280}], "errors": []},
        ):
            res_b = client.post("/api/studio/proj1/export-batch/c1", json={"ratios": ["9:16"], "payload": {}})
            self.assertEqual(res_b.status_code, 200)
            self.assertEqual(len(res_b.json()["exports"]), 1)

    def test_ui_antislop_dom_and_cleanroom_hygiene(self):
        self.assertRegex(__version__, r"^\d+\.\d+\.\d+$")
        with open(os.path.join(TEMPLATES_DIR, "index.html"), encoding="utf-8") as fh:
            idx_html = fh.read()
        for dom_id in (
            "tabBtnStudio",
            "tabBtnClipper",
            "tabBtnVault",
            "tabDotStudio",
            "tabDotClipper",
            "subFeatureWrap",
            "faceDetectMenu",
            "rows-2",
            "aiOptionsBtn",
            "aiOptionsPanel",
            "aiFocusPromptInput",
            "optFastModeBtn",
            "ai-toggle-row",
            'data-value="local"',
            'data-value="auto"',
            'data-value="youtube"',
        ):
            self.assertIn(dom_id, idx_html)
        self.assertNotIn("text-[#34d399]", idx_html)
        self.assertNotIn("optZeroApiBtn", idx_html)
        self.assertNotIn("optBurnCaptionsBtn", idx_html)
        self.assertNotIn("optCompileBtn", idx_html)
        self.assertNotIn("optHook5sBtn", idx_html)

        with open(os.path.join(ASSETS_DIR, "ui", "app.js"), encoding="utf-8") as fh:
            app_js = fh.read()
        for expected_js in ("resolveCurrentAction", "syncHeroModeUI", "heroTabStates", "syncClipCountLabel", "fetching_sections"):
            self.assertIn(expected_js, app_js)

    def test_long_stream_partial_skips_full_audio_and_stitches_sparse_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            sec1 = os.path.join(tmp, "sec1.mp4")
            sec2 = os.path.join(tmp, "sec2.mp4")
            _make_sample_mp4(sec1, width=1280, height=720, duration=4.0, fps=30)
            _make_sample_mp4(sec2, width=1280, height=720, duration=4.0, fps=30)

            hl = {
                "start_time": 100.0,
                "end_time": 5005.0,
                "score": 90,
                "title": "Sparse Compile",
                "segments": [
                    {"start": 100.5, "end": 102.5, "note": "part 1"},
                    {"start": 5000.5, "end": 5002.5, "note": "part 2"},
                ],
            }
            sections = [
                {"path": sec1, "start": 100.0, "end": 104.0},
                {"path": sec2, "start": 5000.0, "end": 5004.0},
            ]
            attached, covered = pipeline._attach_partial_sections([hl], sections)
            self.assertTrue(covered)
            self.assertEqual(len(attached[0]["_segment_sources"]), 2)

            rendered = clipper.crop_highlights_local(sec1, attached, aspect_ratio="9:16", out_dir=tmp)
            self.assertTrue(rendered[0].get("clip_url"))
            meta = _probe_video_meta(rendered[0]["clip_url"])
            self.assertGreater(float(meta["format"]["duration"]), 3.3)

            # Long stream >10m with native json3 + heatmap skips full download_audio_only
            stages = []
            fake_transcript = {
                "duration": 20360.0,
                "segments": [
                    {"start": 100.0, "end": 115.0, "text": "Lucu banget meme nya"},
                    {"start": 5000.0, "end": 5015.0, "text": "Moment parah kocak"},
                ],
            }
            fake_out = os.path.join(tmp, "short_01.mp4")
            with open(fake_out, "wb") as f:
                f.write(b"ok")

            with (
                patch.object(pipeline, "_extract_youtube_video_id", return_value="1WWDTsOVT1g"),
                patch.object(pipeline, "_resolve_local_path", return_value=None),
                patch.object(
                    pipeline,
                    "probe_youtube_metadata",
                    return_value={
                        "id": "1WWDTsOVT1g",
                        "duration": 20360.0,
                        "heatmap": [{"start": 100.0, "end": 115.0, "value": 0.95}],
                    },
                ),
                patch.object(pipeline, "fetch_native_transcript_only", return_value=fake_transcript),
                patch.object(pipeline, "download_audio_only") as mock_dl_aud,
                patch.object(
                    pipeline,
                    "download_clip_sections",
                    return_value=[{"path": sec1, "start": 94.0, "end": 122.0}, {"path": sec2, "start": 4994.0, "end": 5022.0}],
                ),
                patch.object(pipeline, "download_youtube_local", side_effect=AssertionError("Should not fall back to full video")),
                patch.object(
                    pipeline,
                    "crop_highlights_local",
                    return_value=[{"start_time": 100.0, "end_time": 115.0, "score": 90, "title": "Meme", "clip_url": fake_out}],
                ),
            ):
                pipeline.generate_shorts(
                    "https://www.youtube.com/live/1WWDTsOVT1g",
                    num_clips=1,
                    fast_mode=True,
                    zero_api=True,
                    focus_prompt="meme",
                    on_status=stages.append,
                    out_dir=tmp,
                )
            mock_dl_aud.assert_not_called()
            self.assertIn("fetching_sections", stages)
            self.assertLess(stages.index("ranking_highlights"), stages.index("fetching_sections"))

            # Multi-hour duration skips full 1GB PCM decode cleanly
            j_arr, e_arr = local_scorer._compute_audio_timeline(sec1, 20360.0)
            self.assertEqual(len(j_arr), 20360)
            self.assertTrue(all(v == 0.0 for v in j_arr[:20]))

        with open(os.path.join(TEMPLATES_DIR, "studio.html"), encoding="utf-8") as fh:
            st_html = fh.read()
        for dom_id in (
            "subStyleToggleBtn",
            "subTranslateLang",
            "btnTranslateCues",
            "btnUndoTranslate",
            "burnedCaptionsNotice",
            "Montserrat-Regular.ttf",
        ):
            self.assertIn(dom_id, st_html)
        for removed_id in ("btnPreviewRealFrame", "btnBatchExport", "previewFrameModal", "batchExportModal"):
            self.assertNotIn(removed_id, st_html)

        select_match = re.search(r'<select id="subTranslateLang"[^>]*>(.*?)</select>', st_html, re.S)
        self.assertIsNotNone(select_match)
        option_vals = re.findall(r'value="([^"]+)"', select_match.group(1))
        self.assertTrue(option_vals)
        for val in option_vals:
            self.assertIn(val, studio_service.TRANSLATE_TARGET_LANGUAGES)

        with open(os.path.join(ROOT_DIR, "luna", "clipper", "local_scorer.py"), encoding="utf-8") as fh:
            scorer_src = fh.read()
        self.assertNotIn("\u2014", scorer_src)

    def test_parallel_section_download_single_extract_and_ffmpeg_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            extract_calls = []
            process_calls = []
            seen_opts = []
            progress_events = []

            class FakeYDL:
                def __init__(self, opts):
                    self.opts = opts
                    seen_opts.append(opts)

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def extract_info(self, url, download=False):
                    extract_calls.append((url, download))
                    return {
                        "id": "1WWDTsOVT1g",
                        "title": "Long VOD",
                        "duration": 20360.0,
                        "formats": [{"format_id": "303", "url": "https://example.test/v.webm"}],
                    }

                def process_video_result(self, info, download=True):
                    out_path = self.opts["outtmpl"].replace("%(ext)s", "mkv").replace("%%", "%")
                    process_calls.append(out_path)
                    _make_sample_mp4(out_path, width=640, height=360, duration=14.0, fps=24)
                    return info

            with (
                patch.object(downloader, "create_youtube_dl", side_effect=lambda opts, **kw: FakeYDL(opts)),
                patch.object(downloader, "sync_section_offset", side_effect=lambda p, ref, rs: rs),
            ):
                sections = downloader.download_clip_sections(
                    "https://www.youtube.com/live/1WWDTsOVT1g",
                    [(100.0, 110.0), (5000.0, 5010.0), (18000.0, 18010.0)],
                    fmt="1080",
                    out_dir=tmp,
                    duration=20360.0,
                    padding=2.0,
                    on_section_progress=lambda done, tot: progress_events.append((done, tot)),
                )

            self.assertEqual(len(extract_calls), 1)
            self.assertFalse(extract_calls[0][1])
            self.assertEqual(len(process_calls), 3)
            self.assertEqual(len(sections), 3)
            self.assertEqual([s["requested_start"] for s in sections], [98.0, 4998.0, 17998.0])
            self.assertEqual(progress_events[0], (0, 3))
            self.assertEqual(progress_events[-1], (3, 3))

            sec_opts = [o for o in seen_opts if "download_ranges" in o]
            self.assertEqual(len(sec_opts), 3)
            for o in sec_opts:
                ff_i = o.get("external_downloader_args", {}).get("ffmpeg_i", [])
                ff_o = o.get("external_downloader_args", {}).get("ffmpeg_o", [])
                self.assertIn("-short_seek_size", ff_i)
                self.assertIn("-rw_timeout", ff_i)
                self.assertIn("-copyts", ff_o)

            # Minor EOF truncation (0.4s short) still stays on partial path instead of full fallback
            hl_eof = [{"start_time": 100.0, "end_time": 112.4, "score": 88, "title": "EOF check"}]
            attached, covered = pipeline._attach_partial_sections(
                hl_eof, [{"path": sections[0]["path"], "start": 98.0, "end": 112.0}]
            )
            self.assertTrue(covered)
            self.assertEqual(attached[0]["_section_path"], sections[0]["path"])

    def test_compilation_cues_remapping_and_fetching_progress_guard(self):
        from luna import app as luna_app

        transcript_segs = [
            {"start": 101.0, "end": 103.0, "text": "first clip cue"},
            {"start": 2500.0, "end": 2505.0, "text": "irrelevant middle gap cue"},
            {"start": 5001.0, "end": 5003.0, "text": "second clip cue"},
        ]
        remapped = clipper._remap_cues_for_segments(transcript_segs, [(100.0, 115.0), (5000.0, 5015.0)])
        self.assertEqual(len(remapped), 2)
        self.assertEqual(remapped[0]["text"], "first clip cue")
        self.assertAlmostEqual(remapped[0]["start"], 1.0, places=2)
        self.assertEqual(remapped[1]["text"], "second clip cue")
        self.assertAlmostEqual(remapped[1]["start"], 16.0, places=2)

        jid = "test_fetch_guard"
        luna_app.jobs[jid] = {
            "action": "type_yt_ai_clip",
            "stage": "fetching_sections",
            "progress": 69.5,
            "cancelled": False,
        }
        try:
            hook = luna_app.create_progress_hook(jid)
            hook({"status": "finished", "info_dict": {"vcodec": "vp9", "acodec": "opus"}})
            self.assertEqual(luna_app.jobs[jid]["progress"], 69.5)
        finally:
            luna_app.jobs.pop(jid, None)

    def test_local_provider_setting_and_gaming_headroom_guarantee(self):
        from luna import app as luna_app

        # Settings LLM_PROVIDER=local bypasses missing API key gate and invokes local scorer
        with patch.dict(os.environ, {"LLM_PROVIDER": "local", "GEMINI_API_KEY": "", "OPENAI_API_KEY": "", "GROQ_API_KEY": ""}):
            self.assertIsNone(luna_app._missing_ai_clip_api_keys())
            res = highlights.get_highlights(
                {
                    "duration": 120.0,
                    "segments": [
                        {"start": 10.0, "end": 28.0, "text": "Wait what just happened?! No way!!"},
                        {"start": 50.0, "end": 75.0, "text": "The biggest plot twist of the entire stream!"},
                    ],
                },
                num_clips=1,
            )
            self.assertEqual(res.get("mode"), "zero_api")
            self.assertTrue(res.get("highlights"))

        # Gaming Split top crop ALWAYS preserves headroom above streamer forehead even when Sobel rect cuts too low
        bad_rect_analysis = {
            "shots": [],
            "facecam": {
                "cx": 0.9088,
                "cy": 0.6512,
                "w": 0.0580,
                "h": 0.1307,
                "rect": [0.7125, 0.6852, 0.9417, 0.8778],
            },
        }
        vf, ow, oh = clipper._resolve_gaming_vf(bad_rect_analysis, 1920, 1080, "9:16")
        self.assertEqual((ow, oh), (1080, 1920))
        m = re.search(r"\[gama\]crop=(\d+):(\d+):(\d+):(\d+)", vf)
        self.assertIsNotNone(m)
        cw, ch, cx, cy = [int(v) for v in m.groups()]
        face_cy_px = 0.6512 * 1080
        face_h_px = 0.1307 * 1080
        # Crop top must be well above the forehead (no chopped heads!)
        self.assertLessEqual(cy, face_cy_px - face_h_px * 0.85)
        self.assertGreaterEqual(cy + ch, face_cy_px + face_h_px * 0.65)
        self.assertLessEqual(cx + cw, 1920)

    def test_audit_fixes_json3_hook_sidecars_and_transcribe_providers(self):
        # 1. json3 without per-word tOffsetMs spreads words proportionally and keeps repeats
        raw_json3 = json.dumps({
            "events": [
                {
                    "tStartMs": 1000,
                    "dDurationMs": 4000,
                    "segs": [{"utf8": "no no wait this sentence spans four full seconds"}],
                }
            ]
        })
        parsed = transcriber._parse_json3_content(raw_json3)
        words = parsed["words"]
        self.assertEqual([w["text"] for w in words[:2]], ["no", "no"])
        self.assertGreater(words[-1]["end"] - words[0]["start"], 3.0)

        # 2. _YT_ID_RE matches YouTube /live/ URLs
        self.assertEqual(
            studio_service._extract_youtube_id("https://www.youtube.com/live/1WWDTsOVT1g?si=abc"),
            "1WWDTsOVT1g",
        )

        # 3. Auto & YouTube transcription providers accept Settings save and require zero STT key
        client = TestClient(luna_app.app)
        with patch("luna.app._update_env_file") as save_env:
            self.assertEqual(client.post("/api/settings", json={"transcribe_provider": "auto"}).status_code, 200)
            self.assertEqual(client.post("/api/settings", json={"transcribe_provider": "youtube"}).status_code, 200)
        self.assertEqual(save_env.call_count, 2)

        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "gemini",
                "GEMINI_API_KEY": "valid-gemini",
                "LOCAL_TRANSCRIBE_PROVIDER": "auto",
                "GROQ_API_KEY": "",
                "ELEVENLABS_API_KEY": "",
            },
            clear=False,
        ):
            self.assertIsNone(luna_app._missing_ai_clip_api_keys())

        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "gemini",
                "GEMINI_API_KEY": "valid-gemini",
                "LOCAL_TRANSCRIBE_PROVIDER": "youtube",
                "GROQ_API_KEY": "",
            },
            clear=False,
        ):
            self.assertIsNone(luna_app._missing_ai_clip_api_keys())

        # 4. Deprecated hook_5s flag is ignored cleanly without prepending a 5s teaser segment
        if not ffmpeg_setup.ensure_ffmpeg():
            return
        with tempfile.TemporaryDirectory() as tmp:
            src_mp4 = os.path.join(tmp, "source.mp4")
            _make_sample_mp4(src_mp4, width=640, height=360, duration=15.0, fps=24)
            sidecar_segs = [
                {"start": 1.0, "end": 5.0, "text": "opening intro line"},
                {"start": 8.0, "end": 12.0, "text": "climax teaser hook"},
            ]
            sidecar_words = [
                {"start": 1.0, "end": 2.0, "text": "opening"},
                {"start": 2.1, "end": 3.5, "text": "intro"},
                {"start": 3.6, "end": 4.9, "text": "line"},
                {"start": 8.0, "end": 9.2, "text": "climax"},
                {"start": 9.3, "end": 10.6, "text": "teaser"},
                {"start": 10.7, "end": 11.9, "text": "hook"},
            ]
            rendered = clipper.crop_highlights_local(
                src_mp4,
                [{"title": "CleanClip", "start_time": 1.0, "end_time": 13.0, "peak_time": 8.0, "score": 92}],
                aspect_ratio="9:16",
                out_dir=tmp,
                use_face_detect=False,
                transcript_segments=[],
                hook_5s=True,
                sidecar_segments=sidecar_segs,
                sidecar_words=sidecar_words,
            )
            clip_path = rendered[0]["clip_url"]
            self.assertTrue(os.path.isfile(clip_path))
            self.assertFalse(rendered[0].get("hook_5s", False))
            self.assertNotIn("cue_spans", rendered[0])
            stem = os.path.splitext(clip_path)[0]
            self.assertFalse(os.path.exists(f"{stem}.srt"))
            self.assertFalse(os.path.exists(f"{stem}.words.json"))

    def test_json3_censor_cleanup_word_retention_and_diverse_local_scorer(self):
        """YouTube [ __ ] & sound tags strip cleanly without dropping English lines; local scorer avoids saturation/repetition."""
        # 1. Exact repro of GTA 6 rolling json3 with [\xa0__\xa0] and overlapping dDurationMs
        raw_j3 = json.dumps({
            "events": [
                {"tStartMs": 10000, "dDurationMs": 4500, "segs": [{"utf8": "guys"}, {"utf8": " an", "tOffsetMs": 240}, {"utf8": " [\xa0__\xa0]", "tOffsetMs": 480}]},
                {"tStartMs": 11100, "dDurationMs": 4000, "segs": [{"utf8": "Yeah,"}, {"utf8": " no", "tOffsetMs": 200}, {"utf8": " [\xa0__\xa0]", "tOffsetMs": 400}]},
                {"tStartMs": 12200, "dDurationMs": 3200, "segs": [{"utf8": "Don&#39;t say too much. I got you all signed up [tertawa]"}]},
                {"tStartMs": 16000, "dDurationMs": 2000, "segs": [{"utf8": "[berteriak]"}]},
            ]
        })
        parsed = transcriber._parse_json3_content(raw_j3)
        word_texts = [w["text"] for w in parsed.get("words") or []]
        seg_texts = " ".join(s["text"] for s in parsed.get("segments") or [])
        for bad in ("[", "]", "__", "[tertawa]", "[berteriak]", "&#39;"):
            self.assertNotIn(bad, word_texts)
            self.assertNotIn(bad, seg_texts)
        # Subsequent English sentences must NOT be dropped by previous event's display duration
        self.assertIn("Yeah,", word_texts)
        self.assertIn("no", word_texts)
        self.assertIn("Don't", word_texts)
        self.assertIn("signed", word_texts)
        # Reaction tags must be extracted into structured metadata before display sanitization
        kinds = [r["kind"] for r in parsed.get("reactions") or []]
        self.assertIn("laugh", kinds)
        self.assertIn("scream", kinds)

        # Studio cue/word sanitizers also strip legacy cached [ __ ] / __ tokens
        cleaned_cues = studio_service._normalize_cues([
            {"start": 0.0, "end": 1.0, "text": "guys an [ __ ]"},
            {"start": 1.0, "end": 2.0, "text": "__"},
        ])
        self.assertEqual(len(cleaned_cues), 1)
        self.assertEqual(cleaned_cues[0]["text"], "guys an")

        # 2. Local scorer across a simulated 1-hour Indonesian stream with English cutscenes & late viral reactions
        segs = []
        for idx in range(360):  # 360 * 10s = 3600s (1 hour)
            s_t = idx * 10.0
            e_t = s_t + 9.2
            if 4 <= idx <= 12:
                # Early English NPC cutscene that used to falsely saturate at score 97
                txt = "All right bro why are you always going there with the best plan? Never wait for them."
            elif idx in (180, 181, 182):
                txt = "Astaga gila parah kocak banget ini! Kenapa dia marah-marah terus?"
            elif idx in (310, 311, 312):
                txt = "Waduh sumpah ngakak parah! Gila banget plot twist ini beneran!"
            else:
                txt = f"Kita jalan pelan aja dulu guys menuju lokasi nomor {idx} yang ada di peta."
            segs.append({"start": s_t, "end": e_t, "text": txt})

        rx = [
            {"time": 1805.0, "kind": "scream"},
            {"time": 1812.0, "kind": "laugh"},
            {"time": 3108.0, "kind": "laugh"},
            {"time": 3115.0, "kind": "scream"},
        ]
        picks = local_scorer.score_segments_locally(
            segs,
            duration=3600.0,
            num_clips=4,
            heatmap=None,
            media_path=None,
            clip_language="id",
            reactions=rx,
        )
        self.assertEqual(len(picks), 4)
        # Strict 0% overlap and generous temporal separation across the 1-hour stream
        by_time = sorted(picks, key=lambda c: c["start_time"])
        for a, b in zip(by_time, by_time[1:]):
            self.assertGreaterEqual(b["start_time"], a["end_time"] + 35.0)
        # Both late-stream viral reaction peaks must beat the boring early English cutscene
        late_starts = [c["start_time"] for c in picks if c["start_time"] >= 1700.0]
        self.assertGreaterEqual(len(late_starts), 2)
        # Focus prompt stem expansion ("marahan" -> "marah") surfaces the exact matching clip #1
        focused = local_scorer.score_segments_locally(
            segs,
            duration=3600.0,
            num_clips=2,
            focus_prompt="marahan",
            clip_language="id",
            reactions=rx,
        )
        self.assertTrue(1750.0 <= focused[0]["start_time"] <= 1830.0)


if __name__ == "__main__":
    unittest.main()
