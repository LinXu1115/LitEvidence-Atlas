from __future__ import annotations

import ssl
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.parsing import run_mineru


def _write_zip(path):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("full.md", "ok")


class MinerUDownloadTests(unittest.TestCase):
    def test_download_zip_uses_curl_fallback_after_urlopen_tls_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = run_mineru.Path(tmp) / "result.zip"

            def fail_urlopen(*args, **kwargs):
                raise ssl.SSLError("UNEXPECTED_EOF_WHILE_READING")

            def fake_run(cmd, **kwargs):
                output_index = cmd.index("--output") + 1
                _write_zip(cmd[output_index])
                return subprocess.CompletedProcess(cmd, 0, stdout="curl ok", stderr="")

            with (
                mock.patch.object(run_mineru.urllib.request, "urlopen", fail_urlopen),
                mock.patch.object(run_mineru.shutil, "which", lambda name: "curl.exe" if name in {"curl.exe", "curl"} else None),
                mock.patch.object(run_mineru.subprocess, "run", fake_run),
                mock.patch.object(run_mineru.time, "sleep", lambda seconds: None),
            ):
                run_mineru._download_zip("https://example.invalid/result.zip", destination, max_retries=1)

            self.assertTrue(zipfile.is_zipfile(destination))

    def test_curl_fallback_validates_and_commits_with_filesystem_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = run_mineru.Path(tmp) / "result.zip"
            calls = []

            def fake_run(cmd, **kwargs):
                output_index = cmd.index("--output") + 1
                _write_zip(cmd[output_index])
                return subprocess.CompletedProcess(cmd, 0, stdout="curl ok", stderr="")

            def fake_filesystem_path(path):
                return f"fs::{path}"

            def fake_is_zipfile(path):
                calls.append(("is_zipfile", path))
                return isinstance(path, str) and path.startswith("fs::")

            def fake_replace(src, dst):
                calls.append(("replace", src, dst))

            with (
                mock.patch.object(run_mineru.shutil, "which", lambda name: "curl.exe" if name in {"curl.exe", "curl"} else None),
                mock.patch.object(run_mineru.subprocess, "run", fake_run),
                mock.patch.object(run_mineru, "_filesystem_path", fake_filesystem_path),
                mock.patch.object(run_mineru.zipfile, "is_zipfile", fake_is_zipfile),
                mock.patch.object(run_mineru.os, "replace", fake_replace),
            ):
                self.assertTrue(run_mineru._download_zip_with_curl("https://example.invalid/result.zip", destination, timeout=30))

            self.assertEqual(calls[0][0], "is_zipfile")
            self.assertTrue(calls[0][1].startswith("fs::"))
            self.assertEqual(calls[1][0], "replace")
            self.assertTrue(calls[1][1].startswith("fs::"))
            self.assertTrue(calls[1][2].startswith("fs::"))

    def test_extract_zip_safely_creates_missing_parent_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zip_path = tmp_path / "result.zip"
            destination = tmp_path / "out"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("images/example.jpg", b"image")

            run_mineru._extract_zip_safely(zip_path, destination)

            self.assertEqual((destination / "images" / "example.jpg").read_bytes(), b"image")


if __name__ == "__main__":
    unittest.main()
