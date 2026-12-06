import json
import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

import luna.app as app_module
from luna.clipper import highlights, local_scorer, pipeline
from luna.clipper.text_boundaries import (
    is_short_setup_ending,
    next_segment_continues_thought,
    refine_clip_segment_bounds,
)


class TestTahap4MomentsDurationCustom(unittest.TestCase):
    def test_lookahead_guard_extends_past_short_setup_and_continuation_words(self):
        segs = [
            {"start": 0.0, "end": 12.0, "text": "Waktu gua jualan sepatu di pameran, antriannya gila banget."},
            {"start": 12.2, "end": 25.0, "text": "Banyak kompetitor langsung panik lihat omset kita tembus miliaran."},
            {"start": 25.2, "end": 39.0, "text": "Orang kira kita bakar duit iklan gede-gedean buat bikin hype."},
            {"start": 39.1, "end": 41.0, "text": "Semenit."},
            {"start": 41.2, "end": 47.0, "text": "Tapi sebenarnya kita pakai strategi komunitas yang biayanya hampir nol."},
            {"start": 47.1, "end": 53.0, "text": "Makanya margin bersih kita tetap sehat sampai hari ini."},
            {"start": 54.5, "end": 62.0, "text": "Sekarang kita lanjut bahas topik berikutnya soal distribusi."},
        ]
        self.assertTrue(is_short_setup_ending("Semenit."))
        self.assertTrue(next_segment_continues_thought("Tapi sebenarnya kita pakai strategi.", 0.2))
        self.assertFalse(next_segment_continues_thought("Tapi sebenarnya.", 1.2))

        # Initial cut stopping at index 3 ("Semenit.") must extend through index 4 ("Tapi...") and index 5 ("Makanya...")
        f, l = refine_clip_segment_bounds(segs, 0, 3, min_s=40.0, target_max_s=55.0, soft_max_s=63.0)
        self.assertEqual(f, 0)
        self.assertEqual(l, 5)
        self.assertIn("margin bersih", segs[l]["text"])

    def test_unpunctuated_groq_transcript_snaps_to_real_pause_valley(self):
        segs = [
            {"start": 0.0, "end": 14.0, "text": "jadi ini kesalahan paling fatal yang sering kejadian di toko baru"},
            {"start": 14.1, "end": 28.0, "text": "banyak owner cuma fokus stok barang tanpa hitung cashflow harian"},
            {"start": 28.1, "end": 41.0, "text": "padahal begitu sepi dua minggu langsung habis modal buat gaji tim"},
            {"start": 41.1, "end": 45.5, "text": "dan akhirnya tokonya terpaksa tutup sebelum sempat balik modal"},
            {"start": 46.8, "end": 54.0, "text": "nah topik selanjutnya kita ngomongin cara cari supplier tangan pertama"},
        ]
        # Index 2 ends with tight 0.1s gap into index 3 ("dan akhirnya..."), while index 3 has a 1.3s pause valley!
        f, l = refine_clip_segment_bounds(segs, 0, 2, min_s=40.0, target_max_s=55.0, soft_max_s=63.0)
        self.assertEqual(f, 0)
        self.assertEqual(l, 3)

    def test_stage3_boundary_polish_and_focused_rescue_pass(self):
        # Build a 220s transcript with 3 distinct 'sepatu' stories, ~45-50s each
        segs = []
        t = 0.0
        for story_i in range(4):
            for part in range(10):
                txt = (
                    f"Cerita strategi toko sepatu bagian {story_i} langkah {part} yang bikin penjualan meledak."
                    if part < 8
                    else f"Akhirnya strategi toko sepatu {story_i} ini berhasil balik modal cepat."
                )
                segs.append({"start": round(t, 2), "end": round(t + 4.8, 2), "text": txt})
                t += 5.0

        seen_prompts = []

        def fake_llm(prompt: str) -> str:
            seen_prompts.append(prompt)
            if "Finishing Editor polishing exact start" in prompt:
                # Stage 3 extends clip 0 end by 1 segment so payoff completes
                return json.dumps({"polished": [{"id": 0, "first": 0, "last": 9}]})
            if "Unused Transcript Excerpts" in prompt:
                # Focused Rescue Pass recovers 2 missing clips!
                return json.dumps({
                    "clips": [
                        {"first": 12, "last": 20, "score": 88, "title": "Strategi Sepatu Kedua", "caption": "Tuntas."},
                        {"first": 25, "last": 33, "score": 86, "title": "Strategi Sepatu Ketiga", "caption": "Tuntas."},
                    ]
                })
            if "Head Editor" in prompt:
                # Stage 2 mistakenly leaves only 1 clip (mimicking Gemini-A2 bug!)
                return json.dumps({"selected": [{"id": 0, "score": 92, "title": "Strategi Sepatu Pertama", "caption": "Tuntas."}]})
            # Stage 1 returns 2 clips so Stage 2 runs
            return json.dumps({
                "clips": [
                    {"first": 0, "last": 8, "score": 90, "title": "Strategi Sepatu 1", "caption": "Bagus.", "standalone": True, "story_complete": True},
                    {"first": 12, "last": 20, "score": 80, "title": "Strategi Sepatu 2", "caption": "Bagus.", "standalone": True, "story_complete": True},
                ]
            })

        res = highlights.get_highlights(
            {"duration": t, "segments": segs},
            num_clips=3,
            llm_fn=fake_llm,
            focus_prompt="strategi toko sepatu",
            clip_language="id",
            zero_api=False,
            min_clip_s=40.0,
            max_clip_s=55.0,
            polish_boundaries=True,
        )
        picks = res["highlights"]
        self.assertEqual(len(picks), 3, "Focused Rescue Pass must recover all 3 clips instead of stopping at 1")
        for p in picks:
            dur = p["end_time"] - p["start_time"]
            self.assertGreaterEqual(dur, 40.0)
            self.assertLessEqual(dur, 63.8)
        # Verify Stage 3 ran and extended clip 0 to segment 9 (end ~49.8s)
        self.assertTrue(any("Finishing Editor polishing exact start" in pr for pr in seen_prompts))
        self.assertGreaterEqual(picks[0]["end_time"], 49.5)

    def test_zero_api_scorer_honors_auto_40_55s_custom_duration_and_clean_empty_metadata(self):
        topics = [
            "bisnis sepatu pameran margin stok gudang pemasaran",
            "teknologi server python database jaringan cloud aplikasi",
            "kuliner kopi restoran resep bumbu dapur pelanggan",
            "olahraga lari marathon stamina tidur nutrisi latihan",
            "investasi saham obligasi tabungan inflasi aset portofolio",
            "fotografi kamera lensa cahaya studio potret komposisi",
        ]
        segs = []
        t = 0.0
        for i in range(60):
            vocab = topics[(i // 10) % len(topics)]
            txt = (
                f"Gila banget rahasia {vocab} nomor {i} ini ternyata bikin kaget semua orang."
                if i % 5 == 0
                else f"Cerita seru bagian {i} seputar {vocab} yang langsung mengubah cara kerja tim."
            )
            segs.append({"start": round(t, 2), "end": round(t + 4.8, 2), "text": txt})
            t += 5.0

        auto_picks = local_scorer.score_segments_locally(
            segs, duration=t, num_clips=3, min_clip_s=40.0, max_clip_s=55.0, clip_language="id"
        )
        self.assertEqual(len(auto_picks), 3)
        for p in auto_picks:
            dur = p["end_time"] - p["start_time"]
            self.assertGreaterEqual(dur, 39.5)
            self.assertLessEqual(dur, 64.0)
            self.assertEqual(p["title"], "")
            self.assertEqual(p["caption"], "")
            self.assertIsNone(p["score"])
            self.assertEqual(p["clip_mode"], "zero_api")
            self.assertIsInstance(p["signal_tags"], list)
            self.assertGreaterEqual(len(p["signal_tags"]), 1)

        custom_picks = local_scorer.score_segments_locally(
            segs, duration=t, num_clips=2, min_clip_s=65.0, max_clip_s=85.0, clip_language="id"
        )
        self.assertEqual(len(custom_picks), 2)
        for p in custom_picks:
            dur = p["end_time"] - p["start_time"]
            self.assertGreaterEqual(dur, 64.0)
            self.assertLessEqual(dur, 94.0)

    def test_process_request_validation_and_strict_30min_rejection_before_generate(self):
        # 1. Request schema bounds
        with self.assertRaises(ValidationError):
            app_module.ProcessRequest(url="https://youtu.be/dQw4w9WgXcQ", action="type_yt_ai_clip", num_clips=16)
        with self.assertRaises(ValidationError):
            app_module.ProcessRequest(
                url="https://youtu.be/dQw4w9WgXcQ",
                action="type_yt_ai_clip",
                clip_duration_mode="custom",
                min_clip_sec=60,
                max_clip_sec=62,  # must be >= min + 5
            )
        auto_req = app_module.ProcessRequest(
            url="https://youtu.be/dQw4w9WgXcQ",
            action="type_yt_ai_clip",
            clip_duration_mode="auto",
            min_clip_sec=70,
            max_clip_sec=85,
        )
        self.assertEqual((auto_req.min_clip_sec, auto_req.max_clip_sec), (20, 70))

        # 2. Pipeline direct call strictly rejects num_clips=12 on <= 30m video BEFORE download
        with (
            patch.object(pipeline, "_load_download_info_sidecar", return_value=None),
            patch.object(pipeline, "probe_youtube_metadata", return_value={"id": "Z8-mdLbCa4k", "duration": 1800.0}),
            patch.object(pipeline, "download_youtube_local") as mock_dl,
        ):
            with self.assertRaises(ValueError) as ctx:
                pipeline.generate_shorts("https://youtu.be/Z8-mdLbCa4k", num_clips=12, zero_api=True)
            self.assertIn("30 minutes", str(ctx.exception))
            mock_dl.assert_not_called()

        # 3. HTTP /api/process rejects num_clips=12 on 27m video with HTTP 400 and does NOT queue job
        client = TestClient(app_module.app)
        with (
            patch.object(app_module, "external_url_problem", return_value=None),
            patch("luna.clipper.downloader._load_download_info_sidecar", return_value=None),
            patch("luna.clipper.downloader.probe_youtube_metadata", return_value={"id": "Z8-mdLbCa4k", "duration": 1620.0}),
            patch.object(app_module, "_worker_process") as mock_worker,
        ):
            resp = client.post(
                "/api/process",
                json={
                    "url": "https://www.youtube.com/watch?v=Z8-mdLbCa4k",
                    "action": "type_yt_ai_clip",
                    "num_clips": 12,
                    "zero_api": True,
                },
            )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.headers.get("X-Luna-Error-Code"), "DURATION_TOO_SHORT_FOR_CUSTOM_CLIPS")
        self.assertIn("30 minutes", resp.json().get("detail", ""))
        mock_worker.assert_not_called()

        # 4. HTTP /api/process ACCEPTS num_clips=12 when video is > 30m (e.g. 31m = 1860s)
        with (
            patch.object(app_module, "external_url_problem", return_value=None),
            patch("luna.clipper.downloader._load_download_info_sidecar", return_value=None),
            patch("luna.clipper.downloader.probe_youtube_metadata", return_value={"id": "longvid1234", "duration": 1860.0}),
            patch.object(app_module, "_worker_process"),
        ):
            ok_resp = client.post(
                "/api/process",
                json={
                    "url": "https://www.youtube.com/watch?v=longvid1234",
                    "action": "type_yt_ai_clip",
                    "num_clips": 12,
                    "zero_api": True,
                },
            )
        self.assertEqual(ok_resp.status_code, 200)
        jid = ok_resp.json().get("job_id")
        if jid:
            app_module.jobs.pop(jid, None)
            app_module.job_requests.pop(jid, None)
            app_module.job_cancel_events.pop(jid, None)

    def test_vault_preserves_zero_api_empty_title_caption_and_null_score(self):
        with tempfile.TemporaryDirectory() as tmp_root, tempfile.TemporaryDirectory() as tmp_src:
            src_clip = os.path.join(tmp_src, "short_01.mp4")
            with open(src_clip, "wb") as fh:
                fh.write(b"FAKE_MP4")
            with patch.dict(os.environ, {"MEDIA_STORAGE_DIR": tmp_root}):
                saved = app_module._save_project_to_vault(
                    workspace_name="ZeroApiCheck",
                    action="type_yt_ai_clip",
                    platform="youtube",
                    source_title="Sample Podcast",
                    files_to_save=[{
                        "file_path": src_clip,
                        "title": "",
                        "caption": "",
                        "score": None,
                        "clip_mode": "zero_api",
                        "signal_tags": ["Reaction", "Audio Peak"],
                        "start_time": 120.0,
                        "end_time": 168.5,
                        "type": "video",
                    }],
                    scoring_mode="local",
                )
            self.assertIsNotNone(saved)
            f0 = saved["files"][0]
            self.assertEqual(f0["title"], "")
            self.assertEqual(f0["caption"], "")
            self.assertIsNone(f0["score"])
            self.assertEqual(f0["clip_mode"], "zero_api")
            self.assertEqual(f0["signal_tags"], ["Reaction", "Audio Peak"])


if __name__ == "__main__":
    unittest.main()
