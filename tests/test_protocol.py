from __future__ import annotations

import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest.mock import MagicMock, patch

from gui.protocol import (
    ensure_background_review_server,
    output_directory_from_url,
    protocol_url,
    register_protocol_handler,
    register_review_service,
    run_protocol,
)
from octolyzer.review.builder import SCHEMA_VERSION


class ProtocolHandlerTests(unittest.TestCase):
    def _make_output(self, root: Path) -> Path:
        output = root / "output folder"
        (output / "review").mkdir(parents=True)
        (output / "review.html").write_text("<html></html>", encoding="utf-8")
        return output

    def test_output_protocol_url_round_trips_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = self._make_output(Path(tmp))
            resolved = output_directory_from_url(protocol_url(output))
            self.assertEqual(resolved, output.resolve())

    def test_hub_file_url_round_trips_directory_with_spaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = self._make_output(Path(tmp))
            hub_uri = (output / "review.html").resolve().as_uri()
            uri = "octolyzer://open-review?" + urllib.parse.urlencode({"hub": hub_uri})
            resolved = output_directory_from_url(uri)
            self.assertEqual(resolved, output.resolve())

    def test_rejects_unrelated_or_missing_output_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            unrelated = Path(tmp) / "unrelated"
            unrelated.mkdir()
            uri = "octolyzer://open-review?" + urllib.parse.urlencode({"output": str(unrelated)})
            with self.assertRaisesRegex(ValueError, "not an OCTolyzer output folder"):
                output_directory_from_url(uri)

        with self.assertRaisesRegex(ValueError, "Unsupported OCTolyzer URL"):
            output_directory_from_url("https://octolyzer.invalid/open-review")

    def test_linux_registration_uses_repository_venv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "OCTolyzer"
            python = root / ".venv" / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.touch()
            data_home = Path(tmp) / "xdg"
            with patch.dict("os.environ", {"XDG_DATA_HOME": str(data_home)}), patch(
                "gui.protocol.subprocess.run"
            ) as run, patch("gui.protocol.shutil.which", return_value="/usr/bin/xdg-mime"):
                desktop = register_protocol_handler(root, platform_name="linux")

            text = desktop.read_text(encoding="utf-8")
            self.assertIn(
                f'Exec="{root.resolve() / ".venv" / "bin" / "python"}" '
                f'"{root.resolve() / "gui" / "protocol.py"}" %u',
                text,
            )
            self.assertIn("MimeType=x-scheme-handler/octolyzer;", text)
            run.assert_called_once()

    def test_macos_review_service_uses_restore_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "OCTolyzer"
            python = root / ".venv" / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.touch()
            with patch("gui.protocol.Path.home", return_value=Path(tmp)), patch(
                "gui.protocol.subprocess.run"
            ) as run, patch("gui.protocol.os.getuid", return_value=501):
                plist_path = register_review_service(root, platform_name="darwin")

            self.assertTrue(plist_path.is_file())
            import plistlib

            payload = plistlib.loads(plist_path.read_bytes())
            self.assertTrue(payload["RunAtLoad"])
            self.assertTrue(payload["KeepAlive"])
            self.assertEqual(payload["ProgramArguments"][-1], "--restore-review-service")
            self.assertEqual(payload["ProgramArguments"][0], str(python.resolve()))
            self.assertTrue(run.called)


    def test_run_protocol_starts_server_and_opens_browser(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = self._make_output(Path(tmp))
            fake_server = MagicMock()
            fake_server.start.return_value = "http://127.0.0.1:41234/"
            fake_server.running = False
            with patch("octolyzer.review.server.ReviewServer", return_value=fake_server) as server_cls, patch(
                "gui.protocol.webbrowser.open"
            ) as open_browser:
                self.assertEqual(run_protocol(protocol_url(output)), 0)
            server_cls.assert_called_once_with(output.resolve(), port=18765)
            open_browser.assert_called_once_with("http://127.0.0.1:41234/")
            fake_server.stop.assert_called_once_with()

    def test_run_protocol_reuses_live_server_for_same_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = self._make_output(Path(tmp))
            with patch(
                "gui.protocol._reuse_existing_server",
                return_value="http://127.0.0.1:41234/",
            ), patch("octolyzer.review.server.ReviewServer") as server_cls, patch(
                "gui.protocol.webbrowser.open"
            ) as open_browser:
                self.assertEqual(run_protocol(protocol_url(output)), 0)
            server_cls.assert_not_called()
            open_browser.assert_called_once_with("http://127.0.0.1:41234/")

    def test_background_daemon_reuses_matching_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = self._make_output(Path(tmp))
            with patch(
                "gui.protocol._read_review_daemon_status",
                return_value={
                    "ok": True,
                    "schema": SCHEMA_VERSION,
                    "output": str(output.resolve()),
                    "url": "http://127.0.0.1:18765/",
                },
            ), patch("gui.protocol.subprocess.Popen") as popen:
                url = ensure_background_review_server(output)
            self.assertEqual(url, "http://127.0.0.1:18765/")
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
