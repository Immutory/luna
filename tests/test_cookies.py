import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import luna.app as app_module
from luna import cookies
from luna.clipper import downloader


class TestCookiesInspection(unittest.TestCase):
    def test_missing_and_zero_byte_files_are_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "cookies.txt")
            self.assertEqual(cookies.inspect_cookies_file(missing)["status"], "empty")
            self.assertFalse(cookies.inspect_cookies_file(missing)["exists"])
            self.assertIsNone(cookies.youtube_cookie_file(missing))

            empty = os.path.join(tmp, "empty.txt")
            with open(empty, "w", encoding="utf-8") as fh:
                fh.write("")
            res = cookies.inspect_cookies_file(empty)
            self.assertEqual(res["status"], "empty")
            self.assertFalse(res["exists"])
            self.assertIsNone(cookies.youtube_cookie_file(empty))

    def test_ready_with_httponly_and_valid_auth_cookies(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cookies.txt")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(
                    "# Netscape HTTP Cookie File\n"
                    "#HttpOnly_.youtube.com\tTRUE\t/\tTRUE\t2000000000\tSAPISID\tsecret1\n"
                    ".youtube.com\tTRUE\t/\tTRUE\t0\tSID\tsecret2\n"
                )
            res = cookies.inspect_cookies_file(path, now=1700000000.0)
            self.assertTrue(res["exists"])
            self.assertTrue(res["valid_format"])
            self.assertTrue(res["has_youtube_auth"])
            self.assertFalse(res["youtube_auth_expired"])
            self.assertEqual(res["status"], "ready")
            self.assertEqual(cookies.youtube_cookie_file(path, now=1700000000.0), path)

    def test_no_youtube_login_with_anonymous_or_other_domain_cookies(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cookies.txt")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(
                    "# Netscape HTTP Cookie File\n"
                    ".youtube.com\tTRUE\t/\tTRUE\t2000000000\tPREF\ttz=UTC\n"
                    ".youtube.com\tTRUE\t/\tTRUE\t0\tSOCS\tCAE\n"
                    ".youtube.com\tTRUE\t/\tTRUE\t2000000000\tVISITOR_INFO1_LIVE\tabc\n"
                    ".notyoutube.com\tTRUE\t/\tTRUE\t2000000000\tSID\tspoofed\n"
                    ".instagram.com\tTRUE\t/\tTRUE\t2000000000\tsessionid\tig_secret\n"
                )
            res = cookies.inspect_cookies_file(path, now=1700000000.0)
            self.assertTrue(res["exists"])
            self.assertTrue(res["valid_format"])
            self.assertFalse(res["has_youtube_auth"])
            self.assertFalse(res["youtube_auth_expired"])
            self.assertEqual(res["status"], "no_youtube_login")
            self.assertIsNone(cookies.youtube_cookie_file(path, now=1700000000.0))

    def test_expired_youtube_auth_cookies(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cookies.txt")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(
                    "# Netscape HTTP Cookie File\n"
                    ".youtube.com\tTRUE\t/\tTRUE\t1600000000\tSAPISID\told_secret\n"
                    ".youtube.com\tTRUE\t/\tTRUE\t1600000000\tSID\told_sid\n"
                )
            res = cookies.inspect_cookies_file(path, now=1700000000.0)
            self.assertTrue(res["exists"])
            self.assertTrue(res["valid_format"])
            self.assertFalse(res["has_youtube_auth"])
            self.assertTrue(res["youtube_auth_expired"])
            self.assertEqual(res["status"], "expired")
            self.assertIsNone(cookies.youtube_cookie_file(path, now=1700000000.0))

    def test_invalid_format_rejected_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cookies.txt")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("this is not a netscape cookie file\njust plain text\n")
            res = cookies.inspect_cookies_file(path)
            self.assertTrue(res["exists"])
            self.assertFalse(res["valid_format"])
            self.assertFalse(res["has_youtube_auth"])
            self.assertEqual(res["status"], "invalid")
            self.assertIsNone(cookies.youtube_cookie_file(path))


class TestCookieFallbackAndErrors(unittest.TestCase):
    def test_run_ydl_with_cookie_fallback_retries_on_bot_or_403(self):
        seen_opts = []

        def runner(opts):
            seen_opts.append(dict(opts))
            if "cookiefile" in opts:
                raise RuntimeError("Sign in to confirm you're not a bot")
            return {"title": "OK"}

        res = cookies.run_ydl_with_cookie_fallback(
            {"cookiefile": "/tmp/cookies.txt", "quiet": True},
            runner,
        )
        self.assertEqual(res, {"title": "OK"})
        self.assertEqual(len(seen_opts), 2)
        self.assertEqual(seen_opts[0].get("cookiefile"), "/tmp/cookies.txt")
        self.assertNotIn("cookiefile", seen_opts[1])

    def test_run_ydl_with_cookie_fallback_does_not_retry_age_restricted(self):
        calls = []

        def runner(opts):
            calls.append(opts)
            raise RuntimeError(
                "ERROR: [youtube] qE2hvqUhBkM: Sign in to confirm your age. "
                "This video may be inappropriate for some users."
            )

        with self.assertRaises(RuntimeError):
            cookies.run_ydl_with_cookie_fallback({"cookiefile": "/tmp/cookies.txt"}, runner)
        self.assertEqual(len(calls), 1)

    def test_friendly_error_message_for_age_restricted_and_bot_check(self):
        age_err = RuntimeError(
            "ERROR: [youtube] qE2hvqUhBkM: Sign in to confirm your age. "
            "This video may be inappropriate for some users."
        )
        msg_no_login = app_module.friendly_error_message(age_err, cookie_info={"status": "no_youtube_login"})
        msg_expired = app_module.friendly_error_message(age_err, cookie_info={"status": "expired"})
        msg_ready = app_module.friendly_error_message(age_err, cookie_info={"status": "ready"})
        msg_empty = app_module.friendly_error_message(age_err, cookie_info={"status": "empty"})

        self.assertIn("no signed-in YouTube session", msg_no_login)
        self.assertIn("expired", msg_expired.lower())
        self.assertIn("rejected", msg_ready.lower())
        self.assertIn("age-verified YouTube account", msg_empty)

        bot_err = RuntimeError("ERROR: [youtube] abc: Sign in to confirm you're not a bot.")
        bot_msg = app_module.friendly_error_message(bot_err, cookie_info={"status": "empty"})
        self.assertIn("without cookies", bot_msg.lower())
        self.assertIn("Settings > System Status", bot_msg)

    def test_api_info_youtube_cookie_error_does_not_claim_instagram_expired(self):
        client = TestClient(app_module.app)
        ydl_ctx = MagicMock()
        ydl_ctx.__enter__.return_value.extract_info.side_effect = RuntimeError(
            "ERROR: [youtube] qE2hvqUhBkM: Sign in to confirm your age. "
            "Use --cookies-from-browser or --cookies for the authentication."
        )

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(app_module, "BASE_DIR", tmp), \
                patch.object(app_module, "external_url_problem", return_value=None), \
                patch("requests.post", side_effect=RuntimeError("offline")), \
                patch("requests.get", side_effect=RuntimeError("offline")), \
                patch.object(app_module, "create_youtube_dl", return_value=ydl_ctx):
            res = client.post("/api/info", json={"url": "https://www.youtube.com/watch?v=qE2hvqUhBkM"})

        self.assertEqual(res.status_code, 200)
        warning = res.json().get("warning", "")
        self.assertIn("age-restricted", warning.lower())
        self.assertNotIn("instagram", warning.lower())


class TestCookieSettingsEndpoints(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app_module.app)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p_base = patch("luna.app.BASE_DIR", self.tmp.name)
        p_root = patch("luna.clipper.downloader.ROOT_DIR", self.tmp.name)
        p_base.start()
        p_root.start()
        self.addCleanup(p_base.stop)
        self.addCleanup(p_root.stop)

    def test_anonymous_vs_logged_in_cookie_attachment_and_delete(self):
        anon_cookies = "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t2000000000\tPREF\t1\n"
        res_anon = self.client.post(
            "/api/settings/upload-cookies",
            json={"filename": "cookies.txt", "content": anon_cookies},
        )
        self.assertEqual(res_anon.status_code, 200)
        self.assertEqual(res_anon.json()["cookies"]["status"], "no_youtube_login")
        self.assertNotIn("cookiefile", app_module.get_ytdl_base_opts())
        clip_opts_anon = {}
        downloader._apply_clip_cookie_opt(clip_opts_anon)
        self.assertNotIn("cookiefile", clip_opts_anon)

        auth_cookies = "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tauth_val\n"
        res_auth = self.client.post(
            "/api/settings/upload-cookies",
            json={"filename": "cookies.txt", "content": auth_cookies},
        )
        self.assertEqual(res_auth.status_code, 200)
        self.assertEqual(res_auth.json()["cookies"]["status"], "ready")
        expected_path = os.path.join(self.tmp.name, "cookies.txt")
        self.assertEqual(app_module.get_ytdl_base_opts().get("cookiefile"), expected_path)
        clip_opts_auth = {}
        downloader._apply_clip_cookie_opt(clip_opts_auth)
        self.assertEqual(clip_opts_auth.get("cookiefile"), expected_path)

        res_del = self.client.delete("/api/settings/cookies")
        self.assertEqual(res_del.status_code, 200)
        self.assertEqual(res_del.json()["status"], "deleted")
        self.assertEqual(res_del.json()["cookies"]["status"], "empty")
        self.assertFalse(os.path.exists(expected_path))

    def test_delete_cookies_truncates_on_bind_mount_ebusy(self):
        cookie_path = os.path.join(self.tmp.name, "cookies.txt")
        with open(cookie_path, "w", encoding="utf-8") as fh:
            fh.write("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tabc\n")

        with patch("luna.app.os.remove", side_effect=OSError("EBUSY")):
            res = self.client.delete("/api/settings/cookies")

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["cookies"]["status"], "empty")
        with open(cookie_path, "r", encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "")


if __name__ == "__main__":
    unittest.main()
