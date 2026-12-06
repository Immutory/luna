import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest

from luna.clipper import downloader, highlights, local_scorer


class TestV310ClipperQuality(unittest.TestCase):
    def test_talk_llm_prompt_receives_replayed_reactions_chapters_and_title(self):
        # High-WPM continuous talk transcript (>100 wpm) so content_type == "talk"
        segs = []
        t = 0.0
        for i in range(18):
            if i == 7:
                txt = "Waktu gua buka brankas itu, ternyata isinya kosong melompong dan partner gua kabur ke luar negeri!"
            elif i == 14:
                txt = "Gua teriak langsung di kantor dan semua karyawan langsung panik lihat laporan keuangannya!"
            else:
                txt = (
                    f"Cerita perjalanan bisnis ke-{i} tentang bagaimana kami membangun produk dari garasi kecil "
                    "bersama tiga orang teman kuliah tanpa modal besar sama sekali."
                )
            segs.append({"start": round(t, 2), "end": round(t + 7.8, 2), "text": txt})
            t += 8.0

        # Many-bucket heatmap: opening plateau (0-20s @ 0.78) must be suppressed, sharp mid spike (56-72s @ 0.94) shown
        heatmap = [
            {"start": round(k * 10.0, 1), "end": round((k + 1) * 10.0, 1), "value": 0.78 if k < 2 else (0.94 if k in (5, 6) else 0.18)}
            for k in range(14)
        ]
        chapters = [
            {"start": 0.0, "end": 48.0, "title": "Intro"},
            {"start": 48.0, "end": 144.0, "title": "Plot Twist Cerita"},
        ]
        reactions = [
            {"time": 58.0, "kind": "laugh"},
            {"time": 114.0, "kind": "scream"},
        ]
        prompts_seen = []

        def fake_llm(prompt: str) -> str:
            prompts_seen.append(prompt)
            return json.dumps({
                "clips": [{
                    "first": 5,
                    "last": 10,
                    "hook_score": 24,
                    "emotion_score": 23,
                    "payoff_score": 24,
                    "standalone_score": 25,
                    "title": "Brankas Kosong Partner Kabur",
                    "caption": "Detik-detik ketahuan partner membawa kabur aset perusahaan.",
                    "standalone": True,
                    "story_complete": True,
                }]
            })

        res = highlights.get_highlights(
            {"duration": t, "segments": segs, "reactions": reactions},
            num_clips=1,
            llm_fn=fake_llm,
            heatmap=heatmap,
            chapters=chapters,
            video_title="Podcast Rahasia Bisnis",
            video_channel="Kanal Podcast",
            zero_api=False,
        )
        self.assertEqual(res["content_type"], "talk")
        self.assertEqual(len(res["highlights"]), 1)
        self.assertEqual(res["highlights"][0]["score"], 96)

        p0 = prompts_seen[0]
        self.assertIn("Video context: Title: Podcast Rahasia Bisnis | Channel: Kanal Podcast | Content type: talk", p0)
        self.assertIn("[REPLAYED 94%]", p0)
        self.assertNotIn("[REPLAYED 78%]", p0)
        self.assertIn("[LAUGH]", p0)
        self.assertIn("[SCREAM]", p0)
        self.assertIn("--- [CHAPTER: Plot Twist Cerita] ---", p0)
        # First line after Transcript:\n must remain an integer segment index for existing parser contracts
        after_tx = p0.split("Transcript:\n", 1)[1]
        self.assertTrue(after_tx.split(" ", 1)[0].isdigit())

    def test_stage2_reads_full_transcript_and_promotes_hybrid_safety_net_peak(self):
        segs = []
        t = 0.0
        for i in range(18):
            if 7 <= i <= 11:
                txt = f"Plot twist gila bagian {i}: ternyata kontrak dua miliar itu dipalsukan sama manajer sendiri dan semua bukti ketahuan!"
            else:
                txt = f"Obrolan santai harian nomor {i} bahas rutinitas kopi pagi sebelum berangkat kerja ke kantor biasa."
            segs.append({"start": round(t, 2), "end": round(t + 7.5, 2), "text": txt})
            t += 7.8

        heatmap = [
            {"start": round(k * 10.0, 1), "end": round((k + 1) * 10.0, 1), "value": 0.96 if 6 <= k <= 8 else 0.15}
            for k in range(14)
        ]
        prompts_seen = []

        def fake_llm(prompt: str) -> str:
            prompts_seen.append(prompt)
            if "Finishing Editor polishing exact start" in prompt:
                return json.dumps({"polished": []})
            if "Head Editor" in prompt:
                payload = json.loads(prompt.split("Candidates:\n", 1)[1].strip())
                # Stage 2 must see full body text and both llm + audience_peak candidates
                sources = {item["source"] for item in payload}
                self.assertEqual(sources, {"llm", "audience_peak"})
                peak_item = next(item for item in payload if item["source"] == "audience_peak")
                self.assertIn("kontrak dua miliar", peak_item["transcript"])
                return json.dumps({
                    "selected": [{
                        "id": peak_item["id"],
                        "score": 95,
                        "title": "Kontrak Dua Miliar Dipalsukan",
                        "caption": "Cerita pengkhianatan manajer yang bikin kaget.",
                    }]
                })
            # Stage 1 missed the huge viral peak and only returned a bland early segment
            return json.dumps({
                "clips": [{
                    "first": 0,
                    "last": 4,
                    "score": 84,
                    "title": "Clickbait Judul Bagus Tapi Isi Membosankan",
                    "caption": "Kopi pagi.",
                    "standalone": True,
                    "story_complete": True,
                }]
            })

        res = highlights.get_highlights(
            {"duration": t, "segments": segs},
            num_clips=1,
            llm_fn=fake_llm,
            heatmap=heatmap,
            min_clip_s=20.0,
            max_clip_s=70.0,
            polish_boundaries=True,
            zero_api=False,
        )
        picks = res["highlights"]
        self.assertEqual(len(picks), 1)
        self.assertIn("Kontrak Dua Miliar", picks[0]["title"])
        self.assertGreaterEqual(picks[0]["start_time"], 45.0)

    def test_stage3_trims_dead_preamble_and_supports_flexible_20_70s_auto_clips(self):
        segs = [
            {"start": 0.0, "end": 5.0, "text": "Oke guys kembali lagi bareng aku di video kali ini."},
            {"start": 5.2, "end": 10.0, "text": "Jadi gini ya guys sebenarnya sebelum lanjut ceritanya."},
            {"start": 10.2, "end": 18.0, "text": "Kenapa gua langsung memecat direktur keuangan di hari pertama gua masuk?"},
            {"start": 18.2, "end": 27.0, "text": "Karena dia berani memindahkan dana operasional lima ratus juta tanpa persetujuan rapat!"},
            {"start": 27.2, "end": 35.0, "text": "Akhirnya sistem audit langsung mengunci akun itu dalam hitungan menit."},
            {"start": 40.0, "end": 48.0, "text": "Bagian kedua cerita panjang dari nol sampai ekspor ke lima negara."},
            {"start": 48.2, "end": 58.0, "text": "Bulan pertama kita hampir bangkrut karena kontainer tertahan di pelabuhan selama tiga minggu."},
            {"start": 58.2, "end": 70.0, "text": "Waktu semua pesaing menyerah, gua nekat negosiasi langsung sama importir di Tokyo."},
            {"start": 70.2, "end": 84.0, "text": "Dan deal pertama senilai tiga miliar itu langsung menyelamatkan gaji enam puluh karyawan."},
            {"start": 84.2, "end": 96.0, "text": "Sejak hari itu gua sadar integritas di saat krisis menentukan masa depan perusahaan."},
        ]

        def fake_llm(prompt: str) -> str:
            if "Finishing Editor polishing exact start" in prompt:
                # Stage 3 trims dead preamble (0..1) on clip 0, starting sharp at segment 2!
                return json.dumps({
                    "polished": [
                        {"id": 0, "first": 2, "last": 4},
                        {"id": 1, "first": 5, "last": 9},
                    ]
                })
            return json.dumps({
                "clips": [
                    {
                        "first": 0,
                        "last": 4,
                        "hook_score": 23,
                        "emotion_score": 24,
                        "payoff_score": 25,
                        "standalone_score": 24,
                        "title": "Pecat Direktur Hari Pertama",
                        "caption": "Tegas lindungi kas perusahaan.",
                        "standalone": True,
                        "story_complete": True,
                    },
                    {
                        "first": 5,
                        "last": 9,
                        "hook_score": 22,
                        "emotion_score": 23,
                        "payoff_score": 24,
                        "standalone_score": 24,
                        "title": "Deal Ekspor Selamatkan Karyawan",
                        "caption": "Negosiasi nekat saat krisis.",
                        "standalone": True,
                        "story_complete": True,
                    },
                ]
            })

        res = highlights.get_highlights(
            {"duration": 100.0, "segments": segs},
            num_clips=2,
            llm_fn=fake_llm,
            min_clip_s=20.0,
            max_clip_s=70.0,
            polish_boundaries=True,
            zero_api=False,
        )
        picks = sorted(res["highlights"], key=lambda x: x["start_time"])
        self.assertEqual(len(picks), 2)
        # Clip 0 had its dead preamble (0..10s) trimmed off -> starts near segment 2 (10.2s) and runs ~25s cleanly
        self.assertGreaterEqual(picks[0]["start_time"], 9.9)
        dur0 = picks[0]["end_time"] - picks[0]["start_time"]
        self.assertGreaterEqual(dur0, 20.0)
        self.assertLessEqual(dur0, 30.0)
        # Clip 1 kept its full 56s story intact inside Auto 20-70s
        dur1 = picks[1]["end_time"] - picks[1]["start_time"]
        self.assertGreaterEqual(dur1, 50.0)
        self.assertLessEqual(dur1, 65.0)

    def test_local_scorer_narrative_discourse_beats_promo_intro_and_filler_without_slang(self):
        # Zero slang words, zero heatmap -> pure discourse, stakes, contrast, confession, and promo filtering
        segs = []
        # 0..110s: Channel greeting & sponsor plug
        for i in range(18):
            segs.append({
                "start": i * 6.0,
                "end": i * 6.0 + 5.7,
                "text": (
                    "Halo guys kembali lagi di channel ini, jangan lupa like subscribe dan tekan tombol lonceng, "
                    "link ada di deskripsi pakai kode promo spesial hari ini."
                ),
            })
        # Two distinct strong viral narratives inside the first half (115..255s), separated >60s.
        # Under 600s duration, rigid timeline zones would skip Story B and pick Zone 2 filler (300..600s);
        # soft neighborhood diversity keeps BOTH high-value stories over dull filler and promo opening.
        story_a = [
            "Kenapa orang mikir buka cabang banyak itu pasti untung besar?",
            "Dulu gua pernah rugi empat ratus juta rupiah dalam tiga bulan karena terlalu cepat ekspansi.",
            "Padahal kenyataannya biaya sewa ruko dan stok menumpuk langsung mencekik arus kas harian kami.",
            "Jujur aja itu kesalahan terbesar yang bikin tim operasional hampir bubar total.",
            "Untungnya akuntan gua bilang stop buka cabang baru dan fokus perbaiki margin produk utama!",
        ]
        t = 115.0
        for line in story_a:
            segs.append({"start": round(t, 2), "end": round(t + 5.6, 2), "text": line})
            t += 5.8

        # Brief neutral bridge (146..226s) so Story B clears 75s proportional gap cleanly (> 144 + 75 = 219s)
        t = 146.0
        while t < 224.0:
            segs.append({
                "start": round(t, 2),
                "end": round(t + 5.7, 2),
                "text": "Kemudian kegiatan rutin kantor dilanjutkan sesuai jadwal administrasi harian bersama staf.",
            })
            t += 6.0

        story_b = [
            "Waktu gua ketemu investor utama di Jakarta, terjadi perdebatan keras soal valuasi.",
            "Dia bilang bisnis jasa lokal tidak mungkin tumbuh dua ratus persen tanpa membakar uang iklan.",
            "Ternyata faktanya data retensi pelanggan kami sudah menembus delapan puluh lima persen setahun!",
            "To be honest, moment itu mengubah arah negosiasi sampai akhirnya kontrak miliaran langsung diteken.",
            "Pelajaran pentingnya jangan pernah meremehkan angka profit bersih sebelum rapat besar!",
        ]
        t = 230.0
        for line in story_b:
            segs.append({"start": round(t, 2), "end": round(t + 5.6, 2), "text": line})
            t += 5.8

        # 264..600s (entire Zone 2 in 600s timeline!): Dry repetitive neutral filler
        t = 264.0
        while t < 600.0:
            segs.append({
                "start": round(t, 2),
                "end": round(t + 5.7, 2),
                "text": "Kemudian kegiatan rutin kantor dilanjutkan sesuai jadwal administrasi harian bersama staf.",
            })
            t += 6.0

        picks = local_scorer.score_segments_locally(
            segs,
            duration=600.0,
            num_clips=2,
            min_clip_s=20.0,
            max_clip_s=70.0,
            clip_language="id",
        )
        self.assertEqual(len(picks), 2)
        ordered = sorted(picks, key=lambda x: x["start_time"])
        # Strict zero overlap
        self.assertLessEqual(ordered[0]["end_time"], ordered[1]["start_time"])
        # Both must come from Zone 1 (110..270s), neither promo (0..108s) nor Zone 2 filler (270..600s)
        for p in ordered:
            self.assertGreaterEqual(p["start_time"], 110.0)
            self.assertLessEqual(p["end_time"], 270.0)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required for live streaming audio test")
    def test_streaming_audio_signals_detects_real_ffmpeg_silence_to_burst(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "burst.wav")
            # 0-10s quiet 220Hz (-32dB), 10-14s loud 2.5kHz excitement burst (-1dB), 14-24s quiet again
            fc = (
                "sine=frequency=220:sample_rate=16000:duration=10,volume=0.02[a];"
                "sine=frequency=2500:sample_rate=16000:duration=4,volume=0.80[b];"
                "sine=frequency=220:sample_rate=16000:duration=10,volume=0.02[c];"
                "[a][b][c]concat=n=3:v=0:a=1[out]"
            )
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-filter_complex", fc, "-map", "[out]", wav_path],
                check=True,
            )
            loud, excite, burst = local_scorer.compute_audio_signals(wav_path, 24.0)
            self.assertEqual(len(loud), 24)
            self.assertEqual(len(excite), 24)
            self.assertEqual(len(burst), 24)
            self.assertGreater(max(loud[10:14]), 0.70)
            self.assertGreater(max(excite[10:14]), 0.70)
            self.assertGreater(max(burst[10:14]), 0.70)
            self.assertLess(max(loud[2:8]), 0.25)

    def test_100min_local_scorer_speed_under_1s_and_chapter_extraction(self):
        # Chapter normalization contract in downloader
        chaps = downloader._extract_chapters({
            "chapters": [
                {"start_time": 120.0, "end_time": 300.0, "title": "  Deep Dive  "},
                {"start_time": 0.0, "end_time": 120.0, "title": "Intro"},
                {"start_time": 10.0, "end_time": 5.0, "title": "Invalid"},
                {"start_time": 300.0, "end_time": 400.0, "title": ""},
            ]
        })
        self.assertEqual([c["title"] for c in chaps], ["Intro", "Deep Dive"])

        # 100-minute (6000s), 1500-segment speed benchmark must remain < 1.0s
        topics = [
            "keuangan investasi saham obligasi reksadana tabungan darurat",
            "kesehatan olahraga lari tidur nutrisi protein vitamin otot",
            "teknologi pemrograman python server database cloud jaringan",
            "bisnis pemasaran pelanggan penjualan margin operasional produk",
        ]
        long_segs = []
        for i in range(1500):
            vocab = topics[(i // 90) % len(topics)]
            s = i * 4.0
            txt = (
                f"Jujur kesalahan terbesar soal {vocab} nomor {i} ternyata bikin rugi 50%!"
                if i % 40 == 0
                else f"Pembahasan rutin tentang {vocab} bagian {i}."
            )
            long_segs.append({"start": s, "end": s + 3.7, "text": txt})

        t0 = time.perf_counter()
        picks = local_scorer.score_segments_locally(
            long_segs,
            duration=6000.0,
            num_clips=5,
            clip_language="id",
        )
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(picks), 5)
        self.assertLess(elapsed, 1.0, f"100m local scoring took {elapsed:.3f}s")


if __name__ == "__main__":
    unittest.main()
