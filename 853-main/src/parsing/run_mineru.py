"""Call MinerU and save the 853 raw-parse contract files.

Usage:
    python src/parsing/run_mineru.py <pdf_path> <output_dir>

The original 853 script expected an older MinerU SDK exposing
``from mineru import MinerU``. Current PyPI MinerU exposes a CLI instead.
This adapter supports both shapes:

- old SDK: submit/poll with MINERU_API_KEY or LITKB_853_MINERU_API_KEY
- new CLI: run ``mineru -p <pdf> -o <dir>`` and normalize its output names
"""

from __future__ import annotations

import json
import http.client
import os
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any


ssl._create_default_https_context = ssl._create_unverified_context

API_KEY = os.environ.get("MINERU_API_KEY") or os.environ.get("LITKB_853_MINERU_API_KEY")
API_BASE_URL = os.environ.get("LITKB_853_MINERU_BASE_URL", "https://mineru.net").rstrip("/")


def _legacy_mineru_class() -> Any | None:
    """Return the old Precision Extract SDK class when that package is installed."""
    try:
        import httpx
        from mineru import MinerU
    except Exception:
        return None

    original_get = httpx.get
    original_post = httpx.post

    def _get(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("verify", False)
        return original_get(*args, **kwargs)

    def _post(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("verify", False)
        return original_post(*args, **kwargs)

    httpx.get = _get
    httpx.post = _post
    return MinerU


def save_result(result: Any, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    markdown = getattr(result, "markdown", "")
    md_path = output_dir / "full.md"
    md_path.write_text(markdown, encoding="utf-8")
    print(f"  full.md: {len(markdown)} chars")

    content_list = getattr(result, "content_list", None)
    if content_list:
        cl_path = output_dir / "content_list.json"
        cl_path.write_text(
            json.dumps(content_list, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  content_list.json: {len(content_list)} entries")

    images = getattr(result, "images", None)
    if images:
        img_dir = output_dir / "images"
        img_dir.mkdir(exist_ok=True)
        for i, img in enumerate(images):
            try:
                if isinstance(img, dict):
                    name = img.get("filename", f"image_{i}.png")
                    data = img.get("data")
                else:
                    name = getattr(img, "filename", f"image_{i}.png")
                    data = getattr(img, "data", None)
                if data:
                    (img_dir / name).write_bytes(data)
            except Exception:
                pass
        print("  images/: saved")

    manifest = {
        "pdf_path": str(getattr(result, "pdf_path", "")),
        "md_chars": len(markdown),
        "mineru_mode": "legacy_sdk",
    }
    (output_dir / "parse_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_legacy_sdk(pdf_path: Path, output_dir: Path) -> bool:
    MinerU = _legacy_mineru_class()
    if MinerU is None:
        return False

    if not API_KEY:
        print("ERROR: MINERU_API_KEY or LITKB_853_MINERU_API_KEY is not set")
        sys.exit(1)

    client = MinerU(API_KEY)
    batch_id = client.submit(str(pdf_path))
    print(f"Batch ID: {batch_id}")

    retries = int(os.environ.get("LITKB_853_MINERU_RETRIES", "8"))
    wait_seconds = int(os.environ.get("LITKB_853_MINERU_POLL_SECONDS", "15"))
    for retry in range(retries):
        time.sleep(wait_seconds)
        try:
            results = client.get_batch(batch_id)
            result = results[0]
            state = result.state
            print(f"  [{retry + 1}] state={state}")
            if state == "done":
                save_result(result, output_dir)
                print("Done.")
                return True
            if state == "failed":
                print(f"ERROR: MinerU failed - {getattr(result, 'error', 'unknown')}")
                sys.exit(1)
        except Exception as exc:
            print(f"  [{retry + 1}] retry after error: {exc}")

    print("ERROR: Timeout waiting for MinerU")
    sys.exit(1)


def _mineru_cli_path() -> str:
    exe = "mineru.exe" if os.name == "nt" else "mineru"
    sibling = Path(sys.executable).with_name(exe)
    if sibling.exists():
        return str(sibling)
    found = shutil.which("mineru")
    if found:
        return found
    raise FileNotFoundError("mineru CLI not found. Install it with: python -m pip install mineru")


def _copy_first(candidates: list[Path], destination: Path) -> Path:
    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(candidate)

    for src in unique:
        if src.exists() and src.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, destination)
            return src

    raise FileNotFoundError(
        f"Could not find MinerU output for {destination.name}. Checked: "
        + ", ".join(str(p) for p in unique)
    )


def _normalize_cli_outputs(cli_output_root: Path, pdf_path: Path, output_dir: Path) -> None:
    stem = pdf_path.stem
    md_candidates = list(cli_output_root.rglob(f"{stem}.md"))
    md_candidates += list(cli_output_root.rglob("*.md"))
    content_candidates = list(cli_output_root.rglob(f"{stem}_content_list.json"))
    content_candidates += list(cli_output_root.rglob("*_content_list.json"))

    md_src = _copy_first(md_candidates, output_dir / "full.md")
    content_src = _copy_first(content_candidates, output_dir / "content_list.json")
    manifest = {
        "pdf_path": str(pdf_path),
        "mineru_mode": "cli",
        "mineru_markdown": str(md_src),
        "mineru_content_list": str(content_src),
    }
    (output_dir / "parse_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"  full.md: copied from {md_src}")
    print(f"  content_list.json: copied from {content_src}")


def _request_json(url: str, *, method: str = "GET", token: str | None = None, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "*/*"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"MinerU API HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"MinerU API request failed: {exc}") from exc

    data = json.loads(raw)
    if data.get("code") not in (0, "0", None):
        raise RuntimeError(f"MinerU API error: {json.dumps(data, ensure_ascii=False)}")
    return data


def _upload_to_presigned_url(upload_url: str, pdf_path: Path) -> None:
    data = pdf_path.read_bytes()
    # Do not add Content-Type here. MinerU returns an OSS pre-signed URL whose
    # signature is header-sensitive; adding any unsigned header breaks upload.
    parsed = urllib.parse.urlparse(upload_url)
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.netloc, timeout=300)
    try:
        conn.putrequest("PUT", path, skip_host=False, skip_accept_encoding=True)
        conn.putheader("Content-Length", str(len(data)))
        conn.endheaders()
        conn.send(data)
        response = conn.getresponse()
        detail = response.read().decode("utf-8", errors="replace")
        if response.status >= 300:
            raise RuntimeError(f"MinerU upload HTTP {response.status}: {detail}")
    finally:
        conn.close()


class _RetryableDownload(RuntimeError):
    """Internal marker: a transient download problem worth retrying."""


def _safe_unlink(path: Path) -> None:
    try:
        os.unlink(_filesystem_path(path))
    except OSError:
        pass


def _curl_path() -> str | None:
    return shutil.which("curl.exe") or shutil.which("curl")


def _is_zipfile(path: Path) -> bool:
    return zipfile.is_zipfile(_filesystem_path(path))


def _replace_file(source: Path, destination: Path) -> None:
    os.replace(_filesystem_path(source), _filesystem_path(destination))


def _download_zip_with_curl(url: str, destination: Path, *, timeout: int) -> bool:
    curl = _curl_path()
    if not curl:
        return False

    tmp_path = destination.with_name(destination.name + ".curl.part")
    _safe_unlink(tmp_path)
    cmd = [
        curl,
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--retry",
        "5",
        "--retry-delay",
        "2",
        "--connect-timeout",
        "60",
        "--max-time",
        str(timeout),
        "--output",
        str(tmp_path),
        url,
    ]
    proc = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        _safe_unlink(tmp_path)
        detail = (proc.stderr or proc.stdout or "").strip()[-500:]
        raise _RetryableDownload(f"curl fallback failed with exit {proc.returncode}: {detail}")
    if not _is_zipfile(tmp_path):
        _safe_unlink(tmp_path)
        raise _RetryableDownload("curl fallback response was not a valid zip")
    _replace_file(tmp_path, destination)
    return True


def _download_zip(url: str, destination: Path, *, max_retries: int = 6, timeout: int = 600) -> None:
    """Download the MinerU result zip, retrying transient network failures.

    The result zip is served from an OSS/CDN endpoint.  On flaky or filtered
    networks the TLS handshake can abort with
    ``SSL: UNEXPECTED_EOF_WHILE_READING`` or the body can arrive truncated.  A
    single urlopen turns any such hiccup into a hard failure even though the
    expensive upload + parse already succeeded, so we retry with exponential
    backoff, stream to a temp file, and verify it is a real zip before
    committing it into place.
    """
    retryable = (
        ssl.SSLError,                 # includes SSLEOFError (UNEXPECTED_EOF_WHILE_READING)
        urllib.error.URLError,        # connection-level failures (HTTPError handled first, below)
        TimeoutError,
        ConnectionError,              # ConnectionReset / Aborted / BrokenPipe
        http.client.IncompleteRead,
        http.client.RemoteDisconnected,
        _RetryableDownload,
    )
    tmp_path = destination.with_name(destination.name + ".part")
    last_exc: BaseException | None = None

    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers={"Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as response:
                with open(_filesystem_path(tmp_path), "wb") as fh:
                    shutil.copyfileobj(response, fh, 65536)  # stream in 64 KiB chunks
            if not _is_zipfile(tmp_path):
                raise _RetryableDownload("response was not a valid zip (truncated or error page)")
            _replace_file(tmp_path, destination)  # atomic on the same volume
            if attempt > 1:
                print(f"MinerU Open API: zip download succeeded on attempt {attempt}")
            return
        except urllib.error.HTTPError as exc:
            # HTTPError is a subclass of URLError, so it must be caught first.
            # 4xx (e.g. 403 from an expired pre-signed URL) will not fix
            # themselves -> fail fast.  429 / 5xx are worth retrying.
            _safe_unlink(tmp_path)
            if exc.code != 429 and not (500 <= exc.code < 600):
                detail = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"MinerU zip download HTTP {exc.code}: {detail}") from exc
            last_exc = exc
        except retryable as exc:
            _safe_unlink(tmp_path)
            last_exc = exc

        if attempt == max_retries:
            break
        wait = min(2 ** (attempt - 1), 30)  # 1, 2, 4, 8, 16, 30s ...
        print(
            f"MinerU Open API: zip download attempt {attempt}/{max_retries} failed "
            f"({type(last_exc).__name__}: {last_exc}); retrying in {wait}s..."
        )
        time.sleep(wait)

    if last_exc is not None and _curl_path():
        print("MinerU Open API: urllib zip download failed; trying curl fallback...")
        try:
            if _download_zip_with_curl(url, destination, timeout=timeout):
                print("MinerU Open API: zip download succeeded with curl fallback")
                return
        except _RetryableDownload as exc:
            last_exc = exc

    raise RuntimeError(
        f"MinerU zip download failed after {max_retries} attempts: {last_exc}"
    ) from last_exc


def _filesystem_path(path: Path) -> str:
    resolved = path.resolve()
    raw = str(resolved)
    if os.name != "nt" or raw.startswith("\\\\?\\"):
        return raw
    if raw.startswith("\\\\"):
        return "\\\\?\\UNC\\" + raw[2:]
    return "\\\\?\\" + raw


def _safe_zip_target(destination: Path, name: str) -> Path | None:
    posix_name = name.replace("\\", "/")
    pure = PurePosixPath(posix_name)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        return None
    return destination.joinpath(*pure.parts)


def _extract_zip_safely(zip_path: Path, destination: Path) -> None:
    """Extract a MinerU zip while handling missing dir entries and long Windows paths."""
    os.makedirs(_filesystem_path(destination), exist_ok=True)
    with zipfile.ZipFile(_filesystem_path(zip_path)) as zf:
        for info in zf.infolist():
            target = _safe_zip_target(destination, info.filename)
            if target is None:
                print(f"MinerU Open API: skipped unsafe zip entry {info.filename!r}")
                continue
            if info.is_dir():
                os.makedirs(_filesystem_path(target), exist_ok=True)
                continue
            os.makedirs(_filesystem_path(target.parent), exist_ok=True)
            with zf.open(info) as src:
                with open(_filesystem_path(target), "wb") as dst:
                    shutil.copyfileobj(src, dst, 65536)


def run_open_api(pdf_path: Path, output_dir: Path) -> None:
    if not API_KEY:
        raise RuntimeError("LITKB_853_MINERU_API_KEY or MINERU_API_KEY is required for MinerU Open API mode")

    model = os.environ.get("LITKB_853_MINERU_MODEL", "vlm")
    language = os.environ.get("LITKB_853_MINERU_LANG", "en")
    retries = int(os.environ.get("LITKB_853_MINERU_RETRIES", "120"))
    wait_seconds = int(os.environ.get("LITKB_853_MINERU_POLL_SECONDS", "5"))
    no_cache = os.environ.get("LITKB_853_MINERU_NO_CACHE", "0") == "1"

    output_dir.mkdir(parents=True, exist_ok=True)
    api_dir = output_dir / "_mineru_open_api"
    if api_dir.exists():
        shutil.rmtree(api_dir)
    api_dir.mkdir(parents=True, exist_ok=True)

    data_id = pdf_path.stem[:128]
    upload_req = {
        "files": [{"name": pdf_path.name, "data_id": data_id}],
        "model_version": model,
        "language": language,
        "no_cache": no_cache,
    }
    print(f"MinerU Open API: requesting upload URL, model={model}, language={language}")
    upload_res = _request_json(
        f"{API_BASE_URL}/api/v4/file-urls/batch",
        method="POST",
        token=API_KEY,
        payload=upload_req,
    )
    upload_data = upload_res.get("data") or {}
    batch_id = upload_data.get("batch_id")
    file_urls = upload_data.get("file_urls") or upload_data.get("file_url") or []
    if isinstance(file_urls, dict):
        file_urls = [file_urls]
    if not batch_id or not file_urls:
        raise RuntimeError(f"Unexpected MinerU upload response: {json.dumps(upload_res, ensure_ascii=False)}")

    first_url = file_urls[0]
    upload_url = first_url.get("url") if isinstance(first_url, dict) else str(first_url)
    if not upload_url:
        raise RuntimeError(f"Missing MinerU upload URL: {json.dumps(upload_res, ensure_ascii=False)}")

    print(f"MinerU Open API: uploading PDF for batch {batch_id}")
    _upload_to_presigned_url(upload_url, pdf_path)

    result_url = f"{API_BASE_URL}/api/v4/extract-results/batch/{batch_id}"
    final_result: dict[str, Any] | None = None
    for retry in range(retries):
        time.sleep(wait_seconds)
        poll_res = _request_json(result_url, token=API_KEY)
        data = poll_res.get("data") or {}
        results = data.get("extract_result") or []
        if isinstance(results, dict):
            results = [results]
        item = next((r for r in results if r.get("data_id") == data_id), results[0] if results else {})
        state = item.get("state") or data.get("state") or "unknown"
        progress = item.get("extract_progress") or {}
        pages = ""
        if progress:
            pages = f" {progress.get('extracted_pages', '?')}/{progress.get('total_pages', '?')} pages"
        print(f"  [{retry + 1}] state={state}{pages}")
        if state == "done":
            final_result = item
            break
        if state == "failed":
            raise RuntimeError(f"MinerU Open API failed: {item.get('err_msg') or json.dumps(item, ensure_ascii=False)}")

    if final_result is None:
        raise RuntimeError(f"Timeout waiting for MinerU Open API batch {batch_id}")

    zip_url = final_result.get("full_zip_url")
    if not zip_url:
        raise RuntimeError(f"MinerU Open API done without full_zip_url: {json.dumps(final_result, ensure_ascii=False)}")

    zip_path = api_dir / "result.zip"
    print(f"MinerU Open API: downloading result zip")
    _download_zip(zip_url, zip_path)
    extract_dir = api_dir / "result"
    _extract_zip_safely(zip_path, extract_dir)

    _normalize_cli_outputs(extract_dir, pdf_path, output_dir)
    manifest_path = output_dir / "parse_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        {
            "mineru_mode": "open_api",
            "mineru_batch_id": batch_id,
            "mineru_model": model,
            "mineru_data_id": data_id,
        }
    )
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def run_cli(pdf_path: Path, output_dir: Path) -> None:
    cli = _mineru_cli_path()
    backend = os.environ.get("LITKB_853_MINERU_BACKEND", "pipeline")
    method = os.environ.get("LITKB_853_MINERU_METHOD", "auto")
    lang = os.environ.get("LITKB_853_MINERU_LANG", "en")
    api_url = os.environ.get("LITKB_853_MINERU_API_URL")
    server_url = os.environ.get("LITKB_853_MINERU_SERVER_URL")

    cli_output_root = output_dir / "_mineru_cli"
    if cli_output_root.exists():
        shutil.rmtree(cli_output_root)
    cli_output_root.mkdir(parents=True, exist_ok=True)

    cmd = [
        cli,
        "-p",
        str(pdf_path),
        "-o",
        str(cli_output_root),
        "-b",
        backend,
        "-m",
        method,
        "-l",
        lang,
    ]
    if api_url:
        cmd += ["--api-url", api_url]
    if server_url:
        cmd += ["-u", server_url]

    print("MinerU CLI:", " ".join(cmd))
    proc = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.stdout:
        print(proc.stdout)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)

    _normalize_cli_outputs(cli_output_root, pdf_path, output_dir)


def _resolve_pdf_path(raw: str) -> Path:
    """Resolve the PDF path, with a Windows fallback for non-ASCII directories.

    On Chinese/Japanese Windows, user-profile paths like ``C:\\Users\\陈同学\\…``
    can fail to resolve through subprocess argument passing.  When the literal
    path doesn't exist we try the Windows 8.3 short-name form (``GetShortPathNameW``)
    which is pure ASCII and immune to codepage issues.
    """
    path = Path(raw).resolve()
    if path.exists():
        return path

    # Fallback: try the un-resolved form (maybe .resolve() itself broke it)
    literal = Path(raw)
    if literal.exists():
        return literal

    # Windows short-path fallback (8.3 names, e.g. C:\Users\CHENXX~1\…)
    if os.name == "nt":
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(512)
            ret = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, 512)
            if ret and ret < 512:
                short = Path(buf.value)
                if short.exists():
                    print(f"  resolved via short path: {short}")
                    return short
        except Exception:
            pass

    return path  # return as-is; caller will report the "not found" error


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python src/parsing/run_mineru.py <pdf_path> [output_dir]")
        sys.exit(1)

    pdf_path = _resolve_pdf_path(sys.argv[1])
    output_dir = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else Path.cwd() / "01_raw_parse"

    if not pdf_path.exists():
        print(f"ERROR: PDF not found: {pdf_path}")
        print(f"  argv[1] was: {sys.argv[1]!r}")
        parent = pdf_path.parent
        if parent.exists():
            print(f"  parent dir exists, contents: {list(parent.iterdir())}")
        else:
            print(f"  parent dir does not exist: {parent}")
        sys.exit(1)

    print(f"PDF: {pdf_path}")
    print(f"Output: {output_dir}")

    mode = os.environ.get("LITKB_853_MINERU_MODE", "").strip().lower()
    if mode in {"api", "open_api", "cloud", "remote"}:
        run_open_api(pdf_path, output_dir)
        return

    force_cli = os.environ.get("LITKB_853_MINERU_FORCE_CLI", "0") == "1"
    if not force_cli and run_legacy_sdk(pdf_path, output_dir):
        return

    run_cli(pdf_path, output_dir)


if __name__ == "__main__":
    main()
