import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from luna.clipper import downloader, llm, transcriber


class TestTahap1CacheLanguageAndFailover(unittest.TestCase):
    def tearDown(self):
        llm.reset_gemini_quota_cooldowns()
        downloader.reset_last_download_info()

    def test_cached_mp4_restores_language_sidecar_for_transcriber(self):
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            vid = "Z8-mdLbCa4k"
            mp4 = cache_dir / f"source_{vid}_720p.mp4"
            mp4.write_bytes(b"fake-mp4")

            sidecar = {
                "id": vid,
                "title": "Tonton Ini Saat Kamu Ingin Menyerah",
                "channel": "Timothy Ronald",
                "uploader": "Timothy Ronald",
                "duration": 1639,
                "language": "id",
                "heatmap": [],
                "subtitle_tracks": {"manual": {}, "auto": {"id": {"json3": "https://example.invalid/id.json3"}}},
            }
            (cache_dir / f"source_{vid}.meta.json").write_text(json.dumps(sidecar), encoding="utf-8")

            with mock.patch.object(downloader, "local_output_dir", return_value=td), \
                 mock.patch.object(downloader, "shared_video_cache_dir", return_value=str(cache_dir)), \
                 mock.patch.object(downloader, "_import_ytdlp", return_value=mock.MagicMock()):
                got = downloader.download_youtube_local(f"https://youtu.be/{vid}", fmt="720", out_dir=os.path.join(td, "job1"))

            self.assertEqual(os.path.abspath(got), os.path.abspath(str(mp4)))
            dl_info = downloader.get_last_download_info()
            self.assertEqual(dl_info.get("id"), vid)
            self.assertEqual(dl_info.get("language"), "id")
            self.assertIn("id", dl_info.get("subtitle_tracks", {}).get("auto", {}))

    def test_transcript_cache_writes_under_output_cache_subdir(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(transcriber, "local_output_dir", return_value=td):
                p = transcriber._transcript_cache_path(os.path.join(td, "source_abc_1080p.mp4"), "youtube", "auto")
            self.assertEqual(p.parent.name, "_cache")
            self.assertEqual(p.name, "source_abc_1080p.youtube.auto.srt")

    def test_gemini_pass2_retries_503_spike_not_429_daily_quota(self):
        llm.reset_gemini_quota_cooldowns()
        calls = []

        class _FakeModels:
            def list(self):
                return []

            def generate_content(self, model, contents, config):
                calls.append(model)
                if model in ("gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash"):
                    raise RuntimeError(
                        "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: "
                        "GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit: 20. Please retry in 21h15m."
                    )
                if model == "gemini-3.5-flash-lite":
                    # First attempt hits temporary 503 spike; Pass 2 retry must succeed!
                    if calls.count("gemini-3.5-flash-lite") == 1:
                        raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
                    return types.SimpleNamespace(text='{"clips": []}')
                raise RuntimeError("404 NOT_FOUND")

        fake_client = types.SimpleNamespace(models=_FakeModels())
        with mock.patch.object(llm, "gemini_model", return_value="gemini-3.5-flash"), \
             mock.patch.object(llm.time, "sleep", return_value=None):
            resp = llm.gemini_generate_with_fallback(fake_client, contents="hi", config={})

        self.assertEqual(resp.text, '{"clips": []}')
        # Pass 2 MUST retry gemini-3.5-flash-lite (503) and NOT waste retry on 429 daily quota models!
        self.assertEqual(calls.count("gemini-3.5-flash-lite"), 2)
        self.assertEqual(calls.count("gemini-3.5-flash"), 1)
        self.assertEqual(calls.count("gemini-3.8-flash"), 1)

        # Next call should immediately try healthy gemini-3.5-flash-lite FIRST (skipping cooled-down 429 RPD models)!
        calls.clear()
        with mock.patch.object(llm, "gemini_model", return_value="gemini-3.5-flash"), \
             mock.patch.object(llm.time, "sleep", return_value=None):
            resp2 = llm.gemini_generate_with_fallback(fake_client, contents="hi2", config={})
        self.assertEqual(resp2.text, '{"clips": []}')
        self.assertEqual(calls[0], "gemini-3.5-flash-lite")


if __name__ == "__main__":
    unittest.main()
