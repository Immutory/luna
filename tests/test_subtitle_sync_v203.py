import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from luna.app import _save_project_to_vault
from luna import studio_service
from luna.clipper import transcriber

STUDIO_JS_PATH = Path(__file__).resolve().parent.parent / "luna" / "assets" / "ui" / "studio.js"


def _extract_js_function(source: str, func_name: str) -> str:
    marker = f"function {func_name}("
    start = source.index(marker)
    brace_start = source.index("{", start)
    depth = 0
    for idx in range(brace_start, len(source)):
        ch = source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[start : idx + 1]
    raise RuntimeError(f"Could not find end of JS function {func_name}")


class TestSubtitleOverlapAndSyncV203(unittest.TestCase):
    def test_vtt_karaoke_extracts_word_timestamps_and_dedupes_rolling_overlaps(self):
        vtt = """WEBVTT
Kind: captions
Language: id

00:00:05.000 --> 00:00:09.200 align:start position:0%
dalam Konoha era baru
menantang<00:00:05.400><c> Luffy</c><00:00:05.900><c> sebagai</c><00:00:06.400><c> raja</c>

00:00:09.200 --> 00:00:09.210 align:start position:0%
menantang Luffy sebagai raja

00:00:07.800 --> 00:00:12.000 align:start position:0%
menantang Luffy sebagai raja
dan<00:00:09.400><c> bajak laut</c><00:00:10.300><c> terkuat</c>
"""
        parsed = transcriber._parse_vtt_content(vtt)
        segs = parsed["segments"]
        self.assertGreaterEqual(len(segs), 2)
        # Never overlap consecutive segment windows
        for prev, curr in zip(segs, segs[1:]):
            self.assertLessEqual(prev["end"], curr["start"])
        # Rolling prefix/suffix overlap trimmed cleanly
        self.assertEqual(segs[1]["text"], "dan bajak laut terkuat")
        # Inline VTT word timestamps extracted for Studio sync
        words = parsed.get("words") or []
        self.assertGreaterEqual(len(words), 6)
        word_texts = [w["text"] for w in words]
        self.assertIn("Luffy", word_texts)
        self.assertIn("terkuat", word_texts)
        for prev_w, curr_w in zip(words, words[1:]):
            self.assertLessEqual(prev_w["end"], curr_w["start"])

    def test_youtube_transcript_api_captions_dedupe_and_clamp_overlaps(self):
        # Simulate overlapping auto-caption entries from youtube_transcript_api
        entries = [
            {"start": 2.0, "duration": 4.2, "text": "dalam Konoha era Naruto"},
            {"start": 3.8, "duration": 4.0, "text": "dalam Konoha era Naruto menantang Luffy sebagai"},
            {"start": 5.9, "duration": 3.0, "text": "raja bajak laut"},
        ]

        class _Track:
            language_code = "id"
            is_generated = False

            def fetch(self):
                return entries

        class _TrackList(list):
            def find_transcript(self, langs):
                return self[0]

        fake_mod = types.ModuleType("youtube_transcript_api")

        class _FakeApi:
            def list(self, _vid):
                return _TrackList([_Track()])

        fake_mod.YouTubeTranscriptApi = _FakeApi

        with patch.dict(sys.modules, {"youtube_transcript_api": fake_mod}):
            res = transcriber._try_fetch_native_youtube_subtitles(
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ", ""
            )

        self.assertIsNotNone(res)
        segs = res["segments"]
        self.assertEqual(len(segs), 3)
        self.assertEqual(segs[1]["text"], "menantang Luffy sebagai")
        for prev, curr in zip(segs, segs[1:]):
            self.assertLessEqual(prev["end"], curr["start"])

    def test_ass_builder_and_project_loader_prevent_duplicate_stacked_cues(self):
        # Two overlapping cues like scrolling/auto captions: must never emit overlapping Dialogue intervals
        overlapping_cues = [
            {"start": 1.0, "end": 4.5, "text": "dalam Konoha era Naruto"},
            {"start": 2.4, "end": 5.8, "text": "menantang Luffy sebagai raja bajak laut"},
            {"start": 2.4, "end": 5.8, "text": "menantang Luffy sebagai raja bajak laut"},
        ]
        ass_text = studio_service._build_selene_ass(
            overlapping_cues,
            trim_start=0.0,
            trim_end=6.0,
            width=1080,
            height=1920,
            size_scale=1.0,
            pos_x_pct=50.0,
            pos_y_pct=78.0,
        )

        def _parse_ass_sec(ts: str) -> float:
            h, m, s = ts.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)

        events = []
        for ln in ass_text.splitlines():
            if not ln.startswith("Dialogue:"):
                continue
            parts = ln.split(",", 9)
            events.append((_parse_ass_sec(parts[1]), _parse_ass_sec(parts[2]), parts[9]))

        self.assertGreaterEqual(len(events), 2)
        for (_, e1, _), (s2, _, _) in zip(events, events[1:]):
            self.assertLessEqual(e1, s2 + 1e-6)
        # Duplicate identical cue must be collapsed, so text appears once per active slot
        self.assertFalse(any(t1 == t2 and s2 < e1 for (_, e1, t1), (s2, _, t2) in zip(events, events[1:])))

        # Existing project with saved overlapping cues in .studio_state.json also self-heals on load
        with tempfile.TemporaryDirectory() as tmp:
            proj_dir = Path(tmp) / "01-AI-Clips" / "OverlapTest"
            proj_dir.mkdir(parents=True)
            clip_mp4 = proj_dir / "short_01.mp4"
            clip_mp4.write_bytes(b"mp4")
            proj_id = "proj_overlap_test"
            meta = [
                {
                    "project_id": proj_id,
                    "action": "type_yt_ai_clip",
                    "workspace_name": "OverlapTest",
                    "files": [{"id": "c1", "type": "video", "filename": "short_01.mp4", "start_time": 0.0, "end_time": 6.0}],
                }
            ]
            (proj_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            (proj_dir / studio_service.STUDIO_STATE_FILE).write_text(
                json.dumps({"clips": [{"id": "c1", "dur": 6.0, "cues": overlapping_cues}]}),
                encoding="utf-8",
            )
            with patch.object(studio_service, "find_studio_project", return_value=(meta[0], str(proj_dir))), \
                    patch.object(studio_service.storage_manager, "get_storage_root", return_value=tmp):
                loaded = studio_service.load_studio_project(proj_id)
        loaded_cues = loaded["clips"][0]["cues"]
        self.assertEqual(len(loaded_cues), 2)
        self.assertLessEqual(loaded_cues[0]["end"], loaded_cues[1]["start"])

    def test_save_project_to_vault_persists_transcript_srt_and_words_directly(self):
        with tempfile.TemporaryDirectory() as tmp:
            dummy_clip = Path(tmp) / "short_01.mp4"
            dummy_clip.write_bytes(b"mp4")
            ws_dir = Path(tmp) / "vault_ws"
            ws_dir.mkdir()
            transcript = {
                "duration": 5.0,
                "segments": [{"start": 1.0, "end": 2.5, "text": "Halo bro"}],
                "words": [
                    {"start": 1.0, "end": 1.4, "text": "Halo"},
                    {"start": 1.45, "end": 2.5, "text": "bro"},
                ],
            }
            with patch("luna.app.get_workspace_folder", return_value=str(ws_dir)), \
                    patch("luna.app.get_storage_root", return_value=tmp), \
                    patch("luna.app.list_vault_projects", return_value=[]):
                proj = _save_project_to_vault(
                    workspace_name="DirectTranscript",
                    action="type_yt_ai_clip",
                    platform="youtube",
                    source_title="Direct Test",
                    files_to_save=[{"file_path": str(dummy_clip), "title": "Clip 1", "start_time": 0.0, "end_time": 5.0}],
                    transcript=transcript,
                )
            self.assertIsNotNone(proj)
            self.assertTrue((ws_dir / "transcript.srt").is_file())
            self.assertTrue((ws_dir / "transcript.words.json").is_file())

    @unittest.skipUnless(shutil.which("node"), "node is required for JS helper tests")
    def test_js_normalize_clip_cues_prevents_delay_and_duplicate_overlap(self):
        js_src = STUDIO_JS_PATH.read_text(encoding="utf-8")
        fn_norm = _extract_js_function(js_src, "normalizeClipCues")
        fn_disp = _extract_js_function(js_src, "currentDisplayCue")
        script = f"""
{fn_norm}
{fn_disp}
const raw = [
  {{ start: 2.0, end: 5.5, text: "dalam Konoha" }},
  {{ start: 3.4, end: 6.8, text: "menantang Luffy" }},
  {{ start: 3.4, end: 6.8, text: "menantang Luffy" }}
];
const clean = normalizeClipCues(raw);
const state = {{ currentTime: 3.6, playing: true }};
function activeClip() {{ return {{ cues: clean }}; }}
const disp = currentDisplayCue(3.6, false);
console.log(JSON.stringify({{ clean, disp }}));
"""
        res = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
        out = json.loads(res.stdout)
        self.assertEqual(len(out["clean"]), 2)
        self.assertLessEqual(out["clean"][0]["end"], out["clean"][1]["start"])
        # At 3.6s, cue 2 must already show instead of being delayed by cue 1
        self.assertEqual(out["disp"]["text"], "menantang Luffy")


if __name__ == "__main__":
    unittest.main()
