import os
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import luna.app as app_module
from luna.clipper import clipper, downloader


class TestMasalah6StorageBitrate(unittest.TestCase):
    def test_worker_repoints_results_to_vault_and_cleans_job_output_immediately(self):
        with tempfile.TemporaryDirectory() as tmp_out, tempfile.TemporaryDirectory() as tmp_vault:
            job_id = "beef1234"
            job_dir = os.path.join(tmp_out, job_id)
            req = app_module.ProcessRequest(
                url="https://www.youtube.com/watch?v=YGg5bBlA5bE",
                action="type_yt_ai_clip",
                workspace_name="WS_CleanTest",
                num_clips=1,
                aspect_ratio="9:16",
                quality="1080",
            )

            def fake_generate_shorts(**kwargs):
                out_dir = kwargs["out_dir"]
                os.makedirs(out_dir, exist_ok=True)
                clip_p = os.path.join(out_dir, "short_01.mp4")
                with open(clip_p, "wb") as f:
                    f.write(b"FAKE_MP4_PAYLOAD_BYTES_123456")
                # Also write a bulky temporary file inside output/<job_id>/ to verify full purge
                with open(os.path.join(out_dir, "temp_audio.m4a"), "wb") as f:
                    f.write(b"0" * 4096)
                return {
                    "title": "Clean Storage Test",
                    "channel": "Tester",
                    "shorts": [{
                        "clip_url": clip_p,
                        "title": "Best Clip",
                        "caption": "Short caption.",
                        "start_time": 10.0,
                        "end_time": 42.0,
                        "score": 91,
                    }],
                    "transcript": {"segments": [{"start": 10.0, "end": 42.0, "text": "Hello world."}]},
                }

            app_module.jobs[job_id] = {
                "id": job_id,
                "status": "queued",
                "stage": "queued",
                "progress": 0.0,
                "logs": [],
                "results": [],
                "cancelled": False,
            }
            app_module.job_cancel_events[job_id] = threading.Event()
            try:
                with (
                    patch.object(app_module, "OUTPUT_DIR", tmp_out),
                    patch.object(app_module, "get_storage_root", return_value=tmp_vault),
                    patch("luna.storage_manager.get_storage_root", return_value=tmp_vault),
                    patch.object(app_module, "generate_shorts", side_effect=fake_generate_shorts),
                    patch.object(app_module, "prune_video_cache", return_value={}),
                ):
                    app_module._worker_process(job_id, req)

                    job = app_module.jobs[job_id]
                    self.assertEqual(job["status"], "completed")
                    self.assertEqual(len(job["results"]), 1)
                    res0 = job["results"][0]
                    self.assertTrue(res0["url"].startswith("/media-vault/"))
                    self.assertTrue(res0["download_url"].startswith("/api/vault/download/"))
                    self.assertTrue(os.path.isfile(res0["vault_file_path"]))
                    # Temporary output/<job_id>/ folder must be purged immediately!
                    self.assertFalse(os.path.exists(job_dir), "output/<job_id>/ should be cleaned immediately")

                    client = TestClient(app_module.app)
                    r_vault = client.get(res0["download_url"])
                    self.assertEqual(r_vault.status_code, 200)
                    self.assertEqual(r_vault.content, b"FAKE_MP4_PAYLOAD_BYTES_123456")

                    # Legacy /api/download-file and /api/download-zip also resolve Vault copy seamlessly
                    r_legacy = client.get(f"/api/download-file/{job_id}/{res0['filename']}")
                    self.assertEqual(r_legacy.status_code, 200)
                    self.assertEqual(r_legacy.content, b"FAKE_MP4_PAYLOAD_BYTES_123456")

                    r_zip = client.get(f"/api/download-zip/{job_id}")
                    self.assertEqual(r_zip.status_code, 200)
                    self.assertGreater(len(r_zip.content), 20)
            finally:
                app_module.jobs.pop(job_id, None)
                app_module.job_cancel_events.pop(job_id, None)
                app_module.job_finished.discard(job_id)

    def test_failed_job_cleans_output_and_expired_cleanup_uses_24h_ttl(self):
        with tempfile.TemporaryDirectory() as tmp_out:
            # 1. Failed job purges output/<job_id>/ immediately
            fail_id = "dead9999"
            fail_dir = os.path.join(tmp_out, fail_id)
            req = app_module.ProcessRequest(
                url="https://www.youtube.com/watch?v=YGg5bBlA5bE",
                action="type_yt_ai_clip",
            )
            app_module.jobs[fail_id] = {
                "id": fail_id, "status": "queued", "stage": "queued", "progress": 0.0,
                "logs": [], "results": [], "cancelled": False,
            }
            app_module.job_cancel_events[fail_id] = threading.Event()
            try:
                with (
                    patch.object(app_module, "OUTPUT_DIR", tmp_out),
                    patch.object(app_module, "generate_shorts", side_effect=RuntimeError("boom")),
                    patch.object(app_module, "prune_video_cache", return_value={}),
                ):
                    app_module._worker_process(fail_id, req)
                self.assertEqual(app_module.jobs[fail_id]["status"], "failed")
                self.assertFalse(os.path.exists(fail_dir))
            finally:
                app_module.jobs.pop(fail_id, None)
                app_module.job_cancel_events.pop(fail_id, None)
                app_module.job_finished.discard(fail_id)

            # 2. cleanup_expired_jobs default TTL is 24h (removes 26h-old crash folder, keeps 2h-old folder)
            old_dir = os.path.join(tmp_out, "a1b2c3d4")
            fresh_dir = os.path.join(tmp_out, "e5f60718")
            os.makedirs(old_dir)
            os.makedirs(fresh_dir)
            now = time.time()
            os.utime(old_dir, (now - 26 * 3600, now - 26 * 3600))
            os.utime(fresh_dir, (now - 2 * 3600, now - 2 * 3600))
            with patch.object(app_module, "OUTPUT_DIR", tmp_out):
                removed = app_module.cleanup_expired_jobs()
            self.assertEqual(removed, 1)
            self.assertFalse(os.path.exists(old_dir))
            self.assertTrue(os.path.exists(fresh_dir))

    def test_shared_video_cache_reuse_and_lru_ttl_pruning(self):
        with tempfile.TemporaryDirectory() as tmp_root:
            cache_dir = os.path.join(tmp_root, "_cache")
            os.makedirs(cache_dir, exist_ok=True)
            cached_vid = os.path.join(cache_dir, "source_YGg5bBlA5bE_1080p.mp4")
            with open(cached_vid, "wb") as f:
                f.write(b"CACHED_VIDEO_BYTES")
            old_ts = time.time() - 3600
            os.utime(cached_vid, (old_ts, old_ts))

            job_sub_dir = os.path.join(tmp_root, "abcd1234")
            with (
                patch("luna.clipper.downloader.local_output_dir", return_value=tmp_root),
                patch("luna.clipper.downloader.create_youtube_dl") as mock_ydl,
            ):
                resolved = downloader.download_youtube_local(
                    "https://youtu.be/YGg5bBlA5bE", fmt="1080", out_dir=job_sub_dir
                )
            self.assertEqual(os.path.abspath(resolved), os.path.abspath(cached_vid))
            mock_ydl.assert_not_called()
            # Cache hit refreshes mtime for LRU
            self.assertGreater(os.path.getmtime(cached_vid), old_ts + 60)

            # Test TTL + LRU pruning
            f_expired = os.path.join(cache_dir, "expired.mp4")
            f_old_lru = os.path.join(cache_dir, "old_lru.mp4")
            f_mid_lru = os.path.join(cache_dir, "mid_lru.mp4")
            f_newest = os.path.join(cache_dir, "newest.mp4")
            for fp, size_b in [(f_expired, 500), (f_old_lru, 600), (f_mid_lru, 600), (f_newest, 600)]:
                with open(fp, "wb") as f:
                    f.write(b"X" * size_b)
            now = time.time()
            os.utime(f_expired, (now - 30 * 3600, now - 30 * 3600))
            os.utime(f_old_lru, (now - 600, now - 600))
            os.utime(f_mid_lru, (now - 300, now - 300))
            os.utime(f_newest, (now - 10, now - 10))
            os.remove(cached_vid)

            stats = downloader.prune_video_cache(
                cache_dir, max_bytes=1250, max_age_hours=24.0, protect_paths={f_newest}
            )
            self.assertFalse(os.path.exists(f_expired), "Expired >24h file must be removed")
            self.assertFalse(os.path.exists(f_old_lru), "Oldest LRU file must be evicted above max_bytes")
            self.assertTrue(os.path.exists(f_mid_lru))
            self.assertTrue(os.path.exists(f_newest))
            self.assertLessEqual(stats["remaining_bytes"], 1250)

    def test_fps_adaptive_bitrate_guardrail_flags(self):
        # 60fps (>40fps) -> -maxrate 12M -bufsize 24M
        for base_flags in (
            clipper._SOFTWARE_ENCODER_FLAGS,
            ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "20", "-b:v", "0"],
            ["-c:v", "h264_amf", "-quality", "balanced", "-rc", "qvbr", "-qvbr_quality_level", "22"],
            ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "20"],
        ):
            hi_fps = clipper._with_bitrate_guardrail(base_flags, fps=60.0)
            self.assertEqual(hi_fps[-4:], ["-maxrate", "12M", "-bufsize", "24M"])

            lo_fps = clipper._with_bitrate_guardrail(base_flags, fps=30.0)
            self.assertEqual(lo_fps[-4:], ["-maxrate", "8M", "-bufsize", "16M"])

        # Profile with explicit -maxrate already set must not duplicate it
        mf_vbr = ["-c:v", "h264_mf", "-hw_encoding", "1", "-rate_control", "pc_vbr", "-b:v", "5M", "-maxrate", "8M"]
        capped_mf = clipper._with_bitrate_guardrail(mf_vbr, fps=60.0)
        self.assertEqual(capped_mf.count("-maxrate"), 1)

        # Verify _encode injects the right flags into ffmpeg command
        seen_cmds = []
        with (
            patch("luna.clipper.clipper._probe_has_audio", return_value=False),
            patch("luna.clipper.clipper._run_ffmpeg", side_effect=lambda cmd, **kw: seen_cmds.append(list(cmd))),
        ):
            clipper._encode("in.mp4", 0.0, 4.0, "", ["-c:v", "libx264"], "out60.mp4", None, 1080, 1920, fps=60.0)
            clipper._encode("in.mp4", 0.0, 4.0, "", ["-c:v", "libx264"], "out30.mp4", None, 1080, 1920, fps=29.97)
        self.assertEqual(seen_cmds[0][seen_cmds[0].index("-maxrate") + 1], "12M")
        self.assertEqual(seen_cmds[0][seen_cmds[0].index("-bufsize") + 1], "24M")
        self.assertEqual(seen_cmds[1][seen_cmds[1].index("-maxrate") + 1], "8M")
        self.assertEqual(seen_cmds[1][seen_cmds[1].index("-bufsize") + 1], "16M")


if __name__ == "__main__":
    unittest.main()
