import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from luna.clipper.downloader import (
    _extract_subtitle_tracks,
    _populate_download_info,
    get_last_download_info,
    reset_last_download_info,
)
from luna.clipper.transcriber import (
    _fetch_subtitle_url_with_backoff,
    _select_best_subtitle_tracks,
    _try_fetch_native_youtube_subtitles,
)


def _sample_json3(text: str) -> bytes:
    payload = {
        "events": [
            {
                "tStartMs": 1000,
                "dDurationMs": 2500,
                "segs": [{"utf8": w + " ", "tOffsetMs": i * 300} for i, w in enumerate(text.split())],
            }
        ]
    }
    return json.dumps(payload).encode("utf-8")


class _FakeResp:
    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class Masalah5TranscriptLangTests(unittest.TestCase):
    def tearDown(self):
        reset_last_download_info()

    def test_populate_download_info_captures_language_and_subtitle_tracks(self):
        info = {
            "id": "YGg5bBlA5bE",
            "title": "17 Github Repos",
            "uploader": "Tech Channel",
            "duration": 567,
            "language": "en",
            "subtitles": {
                "id": [{"ext": "json3", "url": "https://example.com/sub-id.json3"}],
            },
            "automatic_captions": {
                "en-orig": [
                    {"ext": "json3", "url": "https://example.com/en-orig.json3"},
                    {"ext": "vtt", "url": "https://example.com/en-orig.vtt"},
                ],
                "id": [
                    {"ext": "json3", "url": "https://example.com/auto-id.json3"},
                ],
            },
        }
        populated = _populate_download_info(info)
        self.assertEqual(populated["language"], "en")
        tracks = populated["subtitle_tracks"]
        self.assertEqual(tracks["auto"]["en-orig"]["json3"], "https://example.com/en-orig.json3")
        self.assertEqual(tracks["auto"]["en-orig"]["vtt"], "https://example.com/en-orig.vtt")
        self.assertEqual(get_last_download_info()["language"], "en")

    def test_select_best_subtitle_tracks_prefers_original_video_language_over_id_translation(self):
        tracks = _extract_subtitle_tracks({
            "subtitles": {},
            "automatic_captions": {
                "id": [{"ext": "json3", "url": "https://example.com/id.json3"}],
                "en-orig": [
                    {"ext": "json3", "url": "https://example.com/en-orig.json3"},
                    {"ext": "vtt", "url": "https://example.com/en-orig.vtt"},
                ],
                "en": [{"ext": "json3", "url": "https://example.com/en.json3"}],
            },
        })
        chosen = _select_best_subtitle_tracks(tracks, explicit_lang=None, video_lang="en")
        self.assertTrue(chosen)
        self.assertEqual(chosen[0], ("en-orig", "json3", "https://example.com/en-orig.json3"))
        self.assertEqual(chosen[1], ("en-orig", "vtt", "https://example.com/en-orig.vtt"))

    def test_select_best_subtitle_tracks_prefers_id_orig_for_indonesian_video(self):
        tracks = _extract_subtitle_tracks({
            "subtitles": {},
            "automatic_captions": {
                "en": [{"ext": "json3", "url": "https://example.com/en.json3"}],
                "id-orig": [{"ext": "json3", "url": "https://example.com/id-orig.json3"}],
            },
        })
        chosen = _select_best_subtitle_tracks(tracks, explicit_lang=None, video_lang="id")
        self.assertEqual(chosen[0][0], "id-orig")

    def test_select_best_subtitle_tracks_prefers_orig_even_when_video_lang_missing(self):
        tracks = _extract_subtitle_tracks({
            "subtitles": {},
            "automatic_captions": {
                "id": [{"ext": "json3", "url": "https://example.com/id-trans.json3"}],
                "en-orig": [{"ext": "json3", "url": "https://example.com/en-orig.json3"}],
            },
        })
        chosen = _select_best_subtitle_tracks(tracks, explicit_lang=None, video_lang="")
        self.assertEqual(chosen[0][0], "en-orig")

    def test_fetch_subtitle_url_with_backoff_retries_on_429_and_succeeds(self):
        calls = []
        sleeps = []

        def fake_urlopen(req, timeout=15.0):
            calls.append(req.full_url)
            if len(calls) == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b"rate limited")
                )
            return _FakeResp(_sample_json3("Here are 17 insane github repos"))

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            parsed = _fetch_subtitle_url_with_backoff(
                "https://example.com/en-orig.json3",
                fmt="json3",
                max_retries=2,
                sleep_fn=sleeps.append,
            )
        self.assertIsNotNone(parsed)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(sleeps), 1)
        self.assertIn("github repos", parsed["segments"][0]["text"].lower())

    def test_try_fetch_native_reuses_extract_info_url_and_falls_back_json3_to_vtt(self):
        _populate_download_info({
            "id": "YGg5bBlA5bE",
            "title": "17 Github Repos",
            "duration": 567,
            "language": "en",
            "automatic_captions": {
                "en-orig": [
                    {"ext": "json3", "url": "https://example.com/en-orig.json3"},
                    {"ext": "vtt", "url": "https://example.com/en-orig.vtt"},
                ],
                "id": [{"ext": "json3", "url": "https://example.com/id-translated.json3"}],
            },
        })

        vtt_body = b"WEBVTT\n\n00:00:01.000 --> 00:00:03.500\nHere are 17 insane github repos.\n"
        seen_urls = []

        def fake_urlopen(req, timeout=15.0):
            seen_urls.append(req.full_url)
            if req.full_url.endswith(".json3"):
                raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b""))
            return _FakeResp(vtt_body)

        with patch("urllib.request.urlopen", side_effect=fake_urlopen), patch("time.sleep"):
            res = _try_fetch_native_youtube_subtitles(
                "https://youtu.be/YGg5bBlA5bE",
                "output/nonexistent_vid.mp4",
                language=None,
            )

        self.assertIsNotNone(res)
        self.assertTrue(all("id-translated" not in u for u in seen_urls))
        self.assertTrue(any(u.endswith("en-orig.vtt") for u in seen_urls))
        self.assertIn("github repos", res["segments"][0]["text"].lower())


if __name__ == "__main__":
    unittest.main()
