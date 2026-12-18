import io
import json
import os
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests

from scripts import check_cfff
from src.ai.summarizer import Summarizer
from src.api.webvpn import WebVPNSession, get_ordinary_url
from src.runtime import config


def response(status=200, text="campus summary", *, body=None):
    result = requests.Response()
    result.status_code = status
    if body is None:
        body = json.dumps({"choices": [{"message": {"content": text}}]})
    result._content = body.encode()
    return result


class CFFFTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch.object(config, "CFFF_API_KEY", "test-campus-key"))
        self.sdk = self.enterContext(patch("src.ai.summarizer.OpenAI"))
        self.external = self.sdk.return_value.chat.completions.create
        self.external.return_value = SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content="backup summary"))
        ])
        self.vpn = WebVPNSession()
        self.addCleanup(self.vpn.session.close)
        self.vpn.logged_in = True
        self.post = self.enterContext(patch.object(self.vpn.session, "post"))
        self.post.return_value = response()

    def test_campus_only_uses_webvpn_and_per_request_header(self):
        result = Summarizer().summarize("Example", "transcript", vpn=self.vpn)
        self.assertEqual(result, ("campus summary", "cfff/deepseek-v4-flash"))
        self.sdk.assert_not_called()
        call = self.post.call_args
        self.assertTrue(call.args[0].startswith("https://webvpn.fudan.edu.cn/http/"))
        self.assertEqual(get_ordinary_url(call.args[0]),
                         "http://console.cfff.fudan.edu.cn/token/v1/chat/completions")
        self.assertFalse(call.kwargs["allow_redirects"])
        self.assertEqual(call.kwargs["headers"]["Authorization"], "Bearer test-campus-key")
        self.assertNotIn("Authorization", self.vpn.session.headers)
        self.assertEqual(call.kwargs["json"]["model"], "deepseek-v4-flash")
        self.assertIn("transcript", call.kwargs["json"]["messages"][1]["content"])

    def test_campus_precedes_paid_provider_and_uses_current_session(self):
        os.environ["DEEPSEEK_API_KEY"] = "test-external-key"
        summarizer = Summarizer()
        summarizer.summarize("subject", "first", vpn=self.vpn)
        new_session = Mock(logged_in=True)
        new_session.post.return_value = response(text="second summary")
        result = summarizer.summarize("subject", "second", vpn=new_session)
        self.assertEqual(result[0], "second summary")
        self.post.assert_called_once()
        new_session.post.assert_called_once()
        self.external.assert_not_called()

    def test_failure_uses_external_key_and_same_prompt(self):
        os.environ["DEEPSEEK_API_KEY"] = "test-external-key"
        summarizer = Summarizer()
        self.sdk.assert_called_once_with(api_key="test-external-key",
                                         base_url="https://api.deepseek.com/v1")
        for rejected in (response(302), response(401), response(429), response(503),
                         response(body="<html>login</html>"), response(body='{"choices":[]}'),
                         response(text=" "), response(text=None)):
            with self.subTest(status=rejected.status_code):
                self.post.return_value = rejected
                result = summarizer.summarize("subject", "notes", vpn=self.vpn)
                self.assertEqual(result, ("backup summary", "deepseek/deepseek-v4-flash"))
                self.assertEqual(self.external.call_args.kwargs["messages"],
                                 self.post.call_args.kwargs["json"]["messages"])

    def test_errors_do_not_log_credentials_or_content(self):
        self.post.side_effect = [requests.Timeout("test-campus-key"),
                                 response(403, body="sensitive body")]
        for _ in range(2):
            with redirect_stdout(io.StringIO()) as output, self.assertRaises(RuntimeError) as err:
                Summarizer().summarize("example", "private notes", vpn=self.vpn)
            for secret in ("test-campus-key", "private notes", "sensitive body"):
                self.assertNotIn(secret, output.getvalue() + str(err.exception))
        self.sdk.assert_not_called()

    def test_without_campus_key_preserves_old_behavior(self):
        with patch.object(config, "CFFF_API_KEY", ""):
            with self.assertRaises(ValueError):
                Summarizer()
            os.environ["DEEPSEEK_API_KEY"] = "test-external-key"
            self.assertEqual(Summarizer().summarize("title", "notes")[0], "backup summary")
        self.post.assert_not_called()

    def test_smoke_check_never_falls_back(self):
        os.environ["DEEPSEEK_API_KEY"] = "test-external-key"
        with patch.multiple(config, STUDENT_ID="id", PASSWORD="pwd", TOTP_SECRET="test"), \
                patch.object(check_cfff, "WebVPNSession", return_value=self.vpn), \
                patch.object(self.vpn, "login"), redirect_stdout(io.StringIO()):
            self.post.return_value = response(401)
            self.assertEqual(check_cfff.main(), 1)
            self.post.return_value = response(text="CFFF_OK")
            self.assertEqual(check_cfff.main(), 0)
            self.sdk.assert_not_called()
