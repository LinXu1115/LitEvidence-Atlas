from __future__ import annotations

import ast
from pathlib import Path
import unittest


SERVER_PY = Path(__file__).resolve().parents[1] / "server.py"


class UploadPathTests(unittest.TestCase):
    def test_upload_pdf_uses_stable_short_local_filename(self) -> None:
        tree = ast.parse(SERVER_PY.read_text(encoding="utf-8"))
        upload_pdf = next(
            node
            for node in tree.body
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "upload_pdf"
        )

        pdf_path_assignments = [
            node
            for node in ast.walk(upload_pdf)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "pdf_path" for target in node.targets)
        ]

        self.assertTrue(pdf_path_assignments)
        pdf_path_source = ast.unparse(pdf_path_assignments[0].value)
        self.assertIn("'source.pdf'", pdf_path_source)
        self.assertNotIn("file.filename", pdf_path_source)


if __name__ == "__main__":
    unittest.main()
