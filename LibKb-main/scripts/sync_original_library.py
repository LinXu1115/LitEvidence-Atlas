from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "library" / "originals"


def _safe_pdf_filename(doc_id: int, title: str | None, fallback_path: str | None) -> str:
    stem = (title or "").strip()
    if not stem and fallback_path:
        stem = Path(fallback_path).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or f"document_{doc_id}"
    return f"PDF_{doc_id:03d}__{stem}.pdf"


def main() -> int:
    import sys

    sys.path.insert(0, str(ROOT))
    from sqlalchemy import select

    from litkb.models import get_engine, get_sessionmaker
    from litkb.models.tables import Document

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    engine = get_engine()
    sf = get_sessionmaker(engine)
    copied = 0
    skipped = 0

    try:
        with sf() as session:
            rows = session.execute(
                select(Document.id, Document.title, Document.file_path).order_by(Document.id)
            ).all()
            for doc_id, title, file_path in rows:
                if not file_path:
                    skipped += 1
                    continue
                src = Path(file_path)
                if not src.is_absolute():
                    src = (ROOT / src).resolve()
                if not src.exists():
                    skipped += 1
                    continue
                dest = OUT_DIR / _safe_pdf_filename(int(doc_id), title, file_path)
                if not dest.exists() or dest.stat().st_size != src.stat().st_size:
                    shutil.copy2(src, dest)
                    copied += 1
    finally:
        engine.dispose()

    print(f"library_dir={OUT_DIR}")
    print(f"copied={copied}")
    print(f"skipped={skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
