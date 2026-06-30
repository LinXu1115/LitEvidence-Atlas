from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from litkb.workflows import v853


class V853WorkflowTests(unittest.TestCase):
    def test_env_values_are_loaded_from_litkb_project_root_when_cwd_differs(self):
        old_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                value = v853._env_value("LITKB_853_ROOT")
            finally:
                os.chdir(old_cwd)

        self.assertEqual(value, "../853-main")

    def test_relative_853_python_path_is_resolved_against_litkb_project_root(self):
        old_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                with mock.patch.object(v853, "_env_value", return_value=".venv/Scripts/python.exe"):
                    python_path = v853._python_for_853()
            finally:
                os.chdir(old_cwd)

        expected = Path(v853.__file__).resolve().parents[2] / ".venv" / "Scripts" / "python.exe"
        self.assertEqual(python_path, expected)


if __name__ == "__main__":
    unittest.main()
