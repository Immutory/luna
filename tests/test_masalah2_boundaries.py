import json
import os
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from luna.clipper.clipper import _encode, _probe_has_audio, _snap_bounds_to_audio_pause
from luna.clipper.highlights import SOFT_MAX_CLIP_SECONDS, _to_highlight
from luna.clipper.text_boundaries import (
    has_hanging_ending,
    is_orphan_tail_fragment,
    is_question_ending,
    is_sentence_ending_token,
    refine_clip_segment_bounds,
)
from luna.clipper.transcriber import _parse_json3_content


def _make_json3_event(start_ms: int, dur_ms: int, words_with_offsets):
    segs = []
    for idx, (word, off_ms) in enumerate(words_with_offsets):
        prefix = "" if idx == 0 else " "
        item = {"utf8": prefix + word}
        if off_ms > 0:
            item["tOffsetMs"] = off_ms
        segs.append(item)
    return {"tStartMs": start_ms, "dDurationMs": dur_ms, "segs": segs}


class TestMasalah2Boundaries(unittest.TestCase):
    def test_json3_resegments_on_midline_periods_without_breaking_abbreviations(self):
        payload = {
            "events": [
                _make_json3_event(
                    1000,
                    3200,
                    [
                        ("harusnya.", 0),
                        ("Lu", 450),
                        ("juga", 750),
                        ("bukan", 1100),
                        ("pecundang.", 1600),
                        ("Dr.", 2200),
                        ("Tirta", 2500),
                        ("nilai", 2800),
                    ],
                ),
                _make_json3_event(
                    4300,
                    3000,
                    [
                        ("3.5", 0),
                        ("buat", 350),
                        ("titip", 700),
                        ("jual", 1000),
                        ("sepatu.", 1350),
                        ("Karena", 1800),
                        ("gini,", 2150),
                        ("ini", 2500),
                    ],
                ),
            ]
        }
        parsed = _parse_json3_content(json.dumps(payload))
        texts = [s["text"] for s in parsed["segments"]]

        self.assertEqual(texts[0], "harusnya.")
        self.assertEqual(texts[1], "Lu juga bukan pecundang.")
        # Dr. and 3.5 must NOT split the sentence prematurely
        self.assertIn("Dr. Tirta nilai 3.5 buat titip jual sepatu.", texts[2])
        self.assertEqual(texts[3], "Karena gini, ini")
        # Word timestamps remain strictly monotonic for Studio karaoke sync
        words = parsed["words"]
        self.assertGreaterEqual(len(words), 15)
        for prev, curr in zip(words, words[1:]):
            self.assertLessEqual(prev["start"], curr["start"])
            self.assertLessEqual(prev["end"], curr["start"] + 0.001)

    def test_sentence_ending_token_handles_abbreviations_and_decimals(self):
        self.assertTrue(is_sentence_ending_token("pecundang."))
        self.assertTrue(is_sentence_ending_token("yakin?"))
        self.assertTrue(is_sentence_ending_token("keren!"))
        self.assertFalse(is_sentence_ending_token("Dr."))
        self.assertFalse(is_sentence_ending_token("Mr."))
        self.assertFalse(is_sentence_ending_token("3.5"))
        self.assertFalse(is_sentence_ending_token("A."))

    def test_starting_and_ending_guards_drop_orphan_tail_and_complete_qa(self):
        segments = [
            {"start": 0.0, "end": 4.0, "text": "Sebelumnya gua bilang jangan nyerah begitu saja"},
            {"start": 4.0, "end": 4.6, "text": "harusnya."},
            {"start": 4.8, "end": 12.0, "text": "Lu juga bukan pecundang dalam hidup ini."},
            {"start": 12.1, "end": 20.0, "text": "Pertanyaannya, apakah lu mau bangkit sekarang?"},
            {"start": 20.2, "end": 27.0, "text": "Jawabannya jelas harus mulai dari kebiasaan kecil."},
            {"start": 28.0, "end": 30.5, "text": "Karena gini, ini"},
            {"start": 30.6, "end": 37.0, "text": "semua butuh disiplin konsisten tiap hari."},
        ]
        self.assertTrue(is_orphan_tail_fragment(segments[1]["text"]))
        self.assertTrue(is_question_ending(segments[3]["text"]))
        self.assertTrue(has_hanging_ending(segments[5]["text"]))

        # Starting on orphan "harusnya." and ending on question "sekarang?" must drop orphan and include answer
        f_qa, l_qa = refine_clip_segment_bounds(segments, 1, 3, min_s=15.0)
        self.assertEqual(f_qa, 2)
        self.assertEqual(l_qa, 4)
        self.assertEqual(segments[f_qa]["text"], "Lu juga bukan pecundang dalam hidup ini.")
        self.assertEqual(segments[l_qa]["text"], "Jawabannya jelas harus mulai dari kebiasaan kecil.")

        # Ending on hanging connector "Karena gini, ini" must extend into the closing sentence
        f_hang, l_hang = refine_clip_segment_bounds(segments, 2, 5, min_s=15.0)
        self.assertEqual(f_hang, 2)
        self.assertEqual(l_hang, 6)
        self.assertTrue(segments[l_hang]["text"].endswith("."))

    def test_to_highlight_honors_soft_max_instead_of_chopping_at_60s(self):
        # 11 segments of 6s each -> index 0..10 spans 66.0s, ending on a clean sentence at 66s
        # index 9 ends at 60.0s with an open connector so chopping at 60s would ruin the ending
        segments = []
        for i in range(11):
            s = i * 6.0
            e = (i + 1) * 6.0
            if i == 9:
                txt = "Ini alasan utamanya karena"
            elif i == 10:
                txt = "konsistensi mengalahkan bakat dalam jangka panjang."
            else:
                txt = f"Kalimat cerita bagian {i + 1} terus berlanjut mulus."
            segments.append({"start": s, "end": e, "text": txt})

        raw = {
            "first": 0,
            "last": 10,
            "peak": 8,
            "score": 90,
            "title": "Konsistensi Mengalahkan Bakat",
            "caption": "Pelajaran penting soal konsistensi.",
        }
        hl = _to_highlight(raw, segments, window=range(0, len(segments)), duration=100.0)
        self.assertIsNotNone(hl)
        assert hl is not None
        self.assertGreater(hl["end_time"] - hl["start_time"], 60.0)
        self.assertLessEqual(hl["end_time"] - hl["start_time"], SOFT_MAX_CLIP_SECONDS + 1.0)
        self.assertGreaterEqual(hl["end_time"], 66.0)

    def test_audio_snap_to_pause_finds_quiet_valley_and_encode_adds_afade(self):
        with tempfile.TemporaryDirectory() as tmp:
            media_path = os.path.join(tmp, "speech_with_pauses.mp4")
            # Build 7s MP4: tone (0-1.7s), silence (1.7-2.2s), tone (2.2-5.7s), silence (5.7-6.2s), tone (6.2-7.0s)
            afilter = (
                "aevalsrc="
                "'0.6*sin(2*PI*440*t)*(lt(t,1.7)+between(t,2.2,5.7)+gt(t,6.2))'"
                ":s=16000:d=7.0"
            )
            res = subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=320x180:r=24:d=7.0",
                    "-f", "lavfi", "-i", afilter,
                    "-c:v", "libx264", "-preset", "ultrafast",
                    "-c:a", "aac", "-shortest", media_path,
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"ffmpeg synthetic fixture failed: {res.stderr}")
            self.assertTrue(_probe_has_audio(media_path))

            t0 = time.perf_counter()
            snapped_s, snapped_e = _snap_bounds_to_audio_pause(media_path, 2.15, 5.75)
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 2.0)
            # Start should land inside the 1.7-2.2s quiet valley
            self.assertGreaterEqual(snapped_s, 1.70)
            self.assertLessEqual(snapped_s, 2.22)
            # End should land inside the 5.7-6.2s quiet valley
            self.assertGreaterEqual(snapped_e, 5.68)
            self.assertLessEqual(snapped_e, 6.22)

            # Verify _encode injects afade when audio exists and omits -af when video is silent
            recorded_cmds = []

            def fake_run(cmd, **_kwargs):
                recorded_cmds.append(list(cmd))

            with patch("luna.clipper.clipper._run_ffmpeg", side_effect=fake_run):
                _encode(
                    media_path, 2.0, 5.9, "", ["-c:v", "libx264"], os.path.join(tmp, "out1.mp4"),
                    None, 320, 180,
                )
            self.assertEqual(len(recorded_cmds), 1)
            self.assertIn("-af", recorded_cmds[0])
            af_val = recorded_cmds[0][recorded_cmds[0].index("-af") + 1]
            self.assertIn("afade=t=in:st=0:d=0.025", af_val)
            self.assertIn("afade=t=out:", af_val)
            self.assertIn(":d=0.035", af_val)

            # Silent video must not pass -af
            silent_path = os.path.join(tmp, "silent.mp4")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=320x180:r=24:d=2.0",
                    "-c:v", "libx264", "-preset", "ultrafast", "-an", silent_path,
                ],
                capture_output=True,
                timeout=20,
                check=True,
            )
            self.assertFalse(_probe_has_audio(silent_path))
            recorded_cmds.clear()
            with patch("luna.clipper.clipper._run_ffmpeg", side_effect=fake_run):
                _encode(
                    silent_path, 0.2, 1.8, "", ["-c:v", "libx264"], os.path.join(tmp, "out2.mp4"),
                    None, 320, 180,
                )
            self.assertEqual(len(recorded_cmds), 1)
            self.assertNotIn("-af", recorded_cmds[0])


if __name__ == "__main__":
    unittest.main()
