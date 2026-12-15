"""Localhost HTTP server for interactive OCTolyzer review, editing, and recomputation.

Binds strictly to ``127.0.0.1`` with a per-session random token required on all
mutating ``POST`` endpoints. Standalone HTML files on disk are never modified;
server metadata is injected only into HTTP responses.
"""

from __future__ import annotations

import http.server
import json
import os
import re
import secrets
import threading
import traceback
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from octolyzer import corrections
from octolyzer.review import builder

MANIFEST_PATTERN = re.compile(
    r'<script\s+type="application/json"\s+id="octolyzer-manifest">([\s\S]*?)</script>'
)
QC_FILENAME = "qc_review.csv"
CONFIG_FILENAME = "configuration_used.txt"


def _read_analysis_directory(output_dir: Path, explicit_input: Path | None = None) -> Path | None:
    if explicit_input is not None:
        return Path(explicit_input).expanduser().resolve()
    config_path = output_dir / CONFIG_FILENAME
    if not config_path.is_file():
        return None
    for line in config_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        if key.strip() == "analysis_directory" and value.strip():
            return Path(value.strip()).expanduser()
    return None


def _read_manifest_from_html(html_path: Path) -> dict[str, Any] | None:
    try:
        head = html_path.read_bytes()[: builder.MANIFEST_WINDOW].decode("utf-8", errors="replace")
    except OSError:
        return None
    match = MANIFEST_PATTERN.search(head)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def _safe_scan_name(raw_name: str) -> str | None:
    name = urllib.parse.unquote(raw_name).strip()
    if not name or "/" in name or "\\" in name or ".." in name or "\x00" in name:
        return None
    return name


class ReviewServer:
    """Manage a background localhost HTTP server for one OCTolyzer output folder."""

    def __init__(
        self,
        output_directory: str | Path,
        *,
        analysis_directory: str | Path | None = None,
        port: int = 0,
    ):
        self.output_dir = Path(output_directory).expanduser().resolve()
        self.analysis_dir = _read_analysis_directory(
            self.output_dir,
            Path(analysis_directory) if analysis_directory is not None else None,
        )
        self.token = secrets.token_urlsafe(24)
        self._recompute_lock = threading.Lock()
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._requested_port = int(port)

    @property
    def port(self) -> int:
        if self._server is None:
            return 0
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    @property
    def running(self) -> bool:
        return self._server is not None and self._thread is not None and self._thread.is_alive()

    def start(self) -> str:
        if self.running:
            return self.url

        hub_path = self.output_dir / builder.HUB_FILENAME
        if not hub_path.is_file():
            builder.write_hub(self.output_dir)

        server_ref = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _format: str, *_args: Any) -> None:
                return

            def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                if urllib.parse.urlsplit(self.path).path in ("/api/status", "/api/activate"):
                    self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send_bytes(status, body, "application/json; charset=utf-8")

            def _inject_server_config(self, html_text: str) -> bytes:
                config_json = json.dumps(
                    {
                        "token": server_ref.token,
                        "folder": server_ref.output_dir.name,
                        "canRecompute": True,
                    },
                    separators=(",", ":"),
                )
                helper = (
                    "window.__OCTOLYZER_SERVER__=Object.assign("
                    f"{config_json},"
                    "{request:function(p,m,b){"
                    "var o={method:m||'GET',headers:{}};"
                    "if(b!==undefined){o.headers['Content-Type']='application/json';"
                    "o.headers['X-OCTolyzer-Token']=this.token;o.body=JSON.stringify(b);}"
                    "return window.fetch(p,o).then(function(r){return r.json().then(function(d){"
                    "if(!r.ok)throw new Error((d&&d.error)||('HTTP '+r.status));return d;});});"
                    "}});"
                )
                snippet = f"<script>{helper}</script>\n"
                if "</head>" in html_text:
                    html_text = html_text.replace("</head>", snippet + "</head>", 1)
                else:
                    html_text = snippet + html_text
                return html_text.encode("utf-8")

            def _read_json_body(self) -> dict[str, Any] | None:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    return None
                if length < 0 or length > 64 * 1024 * 1024:
                    return None
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return None
                return data if isinstance(data, dict) else None

            def _check_token(self) -> bool:
                provided = self.headers.get("X-OCTolyzer-Token", "")
                if not secrets.compare_digest(provided, server_ref.token):
                    self._send_json(403, {"error": "Invalid session token."})
                    return False
                return True

            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path

                if path in ("/", "/review.html"):
                    hub = server_ref.output_dir / builder.HUB_FILENAME
                    if not hub.is_file():
                        builder.write_hub(server_ref.output_dir)
                    body = self._inject_server_config(hub.read_text(encoding="utf-8"))
                    self._send_bytes(200, body, "text/html; charset=utf-8")
                    return

                if path.startswith("/review/") and path.endswith(".html"):
                    stem = _safe_scan_name(path[len("/review/") : -len(".html")])
                    if not stem:
                        self._send_json(400, {"error": "Invalid scan name."})
                        return
                    html_file = server_ref.output_dir / builder.REVIEW_DIRECTORY / f"{stem}.html"
                    if not html_file.is_file():
                        self._send_json(404, {"error": f"Review file not found for {stem}."})
                        return
                    body = self._inject_server_config(html_file.read_text(encoding="utf-8"))
                    self._send_bytes(200, body, "text/html; charset=utf-8")
                    return

                if path == "/api/scans":
                    review_dir = server_ref.output_dir / builder.REVIEW_DIRECTORY
                    entries = []
                    if review_dir.is_dir():
                        for html_file in sorted(review_dir.glob("*.html")):
                            manifest = _read_manifest_from_html(html_file)
                            if manifest is not None:
                                entries.append(
                                    {
                                        "filename": html_file.stem,
                                        "url": f"/review/{urllib.parse.quote(html_file.stem)}.html",
                                        "manifest": manifest,
                                        "has_corrections": corrections.has_any_corrections(
                                            server_ref.output_dir / html_file.stem
                                        ),
                                    }
                                )
                    self._send_json(
                        200,
                        {
                            "folder": server_ref.output_dir.name,
                            "entries": entries,
                        },
                    )
                    return

                if path == "/api/qc":
                    qc_path = server_ref.output_dir / QC_FILENAME
                    text = qc_path.read_text(encoding="utf-8") if qc_path.is_file() else ""
                    self._send_json(200, {"csv": text})
                    return

                if path == "/api/status":
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "folder": server_ref.output_dir.name,
                            "editable": True,
                            "schema": builder.SCHEMA_VERSION,
                            "output": str(server_ref.output_dir),
                            "hub": (server_ref.output_dir / builder.HUB_FILENAME).as_uri(),
                            "url": server_ref.url,
                        },
                    )
                    return

                if path == "/api/activate":
                    query = urllib.parse.parse_qs(parsed.query)
                    hub_values = query.get("hub")
                    if len(hub_values or []) != 1:
                        self._send_json(400, {"error": "Expected one local review.html hub URL."})
                        return
                    hub_url = hub_values[0]
                    hub_parts = urllib.parse.urlsplit(hub_url)
                    if hub_parts.scheme.lower() != "file" or hub_parts.netloc not in ("", "localhost"):
                        self._send_json(400, {"error": "The hub must be a local file:// URL."})
                        return
                    raw_path = urllib.request.url2pathname(urllib.parse.unquote(hub_parts.path))
                    if os.name == "nt" and raw_path.startswith("/") and len(raw_path) > 2 and raw_path[2] == ":":
                        raw_path = raw_path[1:]
                    hub_path = Path(raw_path).expanduser().resolve()
                    output_dir = hub_path.parent
                    if hub_path.name != builder.HUB_FILENAME:
                        self._send_json(400, {"error": "The selected file is not review.html."})
                        return
                    if not hub_path.is_file() or not (output_dir / builder.REVIEW_DIRECTORY).is_dir():
                        self._send_json(400, {"error": "The selected folder is not an OCTolyzer review output."})
                        return

                    server_ref.output_dir = output_dir
                    server_ref.analysis_dir = _read_analysis_directory(output_dir)
                    if server_ref.analysis_dir is not None and server_ref.analysis_dir.is_dir():
                        from octolyzer.review.__main__ import build_all

                        stale = False
                        review_dir = output_dir / builder.REVIEW_DIRECTORY
                        if review_dir.is_dir():
                            for scan_html in review_dir.glob("*.html"):
                                manifest = _read_manifest_from_html(scan_html)
                                if manifest is None or int(manifest.get("schema") or 0) < builder.SCHEMA_VERSION:
                                    stale = True
                                    break
                        if stale:
                            build_all(
                                output_dir,
                                server_ref.analysis_dir,
                                force=True,
                                verbose=False,
                            )
                            for scan_html in review_dir.glob("*.html"):
                                manifest = _read_manifest_from_html(scan_html)
                                if manifest is not None and int(manifest.get("schema") or 0) >= builder.SCHEMA_VERSION:
                                    continue
                                vol_path = server_ref.analysis_dir / f"{scan_html.stem}.vol"
                                if vol_path.is_file():
                                    builder.build_failed_stub(vol_path, output_dir)
                    builder.write_hub(output_dir)
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "output": str(output_dir),
                            "folder": output_dir.name,
                            "hub": hub_path.as_uri(),
                            "url": server_ref.url,
                            "schema": builder.SCHEMA_VERSION,
                        },
                    )
                    return

                if path == "/api/bootstrap.js":
                    query = urllib.parse.parse_qs(parsed.query)
                    callback = (query.get("callback") or [""])[0]
                    hub_values = query.get("hub")
                    if (
                        re.fullmatch(r"[A-Za-z_$][A-Za-z0-9_$]*", callback) is None
                        or len(hub_values or []) != 1
                    ):
                        self._send_bytes(400, b"", "text/javascript; charset=utf-8")
                        return
                    hub_url = hub_values[0]
                    hub_parts = urllib.parse.urlsplit(hub_url)
                    raw_path = ""
                    if hub_parts.scheme.lower() == "file" and hub_parts.netloc in ("", "localhost"):
                        raw_path = urllib.request.url2pathname(urllib.parse.unquote(hub_parts.path))
                        if os.name == "nt" and raw_path.startswith("/") and len(raw_path) > 2 and raw_path[2] == ":":
                            raw_path = raw_path[1:]
                    hub_path = Path(raw_path).expanduser().resolve() if raw_path else None
                    output_dir = hub_path.parent if hub_path is not None else None
                    if (
                        hub_path is None
                        or hub_path.name != builder.HUB_FILENAME
                        or not hub_path.is_file()
                        or not (output_dir / builder.REVIEW_DIRECTORY).is_dir()
                    ):
                        payload = {"ok": False, "error": "Invalid OCTolyzer review.html path."}
                    else:
                        if server_ref.output_dir.resolve() != output_dir:
                            server_ref.output_dir = output_dir
                            server_ref.analysis_dir = _read_analysis_directory(output_dir)
                            builder.write_hub(output_dir)
                        payload = {
                            "ok": True,
                            "output": str(output_dir),
                            "url": server_ref.url,
                            "schema": builder.SCHEMA_VERSION,
                        }
                    script = f"window[{json.dumps(callback)}]({json.dumps(payload)});".encode("utf-8")
                    self._send_bytes(200, script, "text/javascript; charset=utf-8")
                    return

                if path.startswith("/api/scans/") and path.endswith("/corrections"):
                    raw_scan = path[len("/api/scans/") : -len("/corrections")]
                    scan = _safe_scan_name(raw_scan)
                    if not scan:
                        self._send_json(400, {"error": "Invalid scan name."})
                        return
                    data = corrections.load_corrections(
                        server_ref.output_dir / scan,
                        include_masks=True,
                        include_baseline=True,
                    )
                    self._send_json(200, data)
                    return

                self._send_json(404, {"error": "Not found."})

            def do_POST(self) -> None:
                if not self._check_token():
                    return
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path
                body = self._read_json_body()
                if body is None:
                    self._send_json(400, {"error": "Invalid JSON body."})
                    return

                if path == "/api/qc":
                    csv_text = body.get("csv")
                    if not isinstance(csv_text, str):
                        self._send_json(400, {"error": "Expected string field 'csv'."})
                        return
                    qc_path = server_ref.output_dir / QC_FILENAME
                    tmp_path = qc_path.with_suffix(".csv.tmp")
                    tmp_path.write_text(csv_text, encoding="utf-8")
                    tmp_path.replace(qc_path)
                    self._send_json(200, {"ok": True})
                    return

                if path.startswith("/api/scans/") and path.endswith("/corrections"):
                    raw_scan = path[len("/api/scans/") : -len("/corrections")]
                    scan = _safe_scan_name(raw_scan)
                    if not scan:
                        self._send_json(400, {"error": "Invalid scan name."})
                        return
                    scan_dir = server_ref.output_dir / scan
                    if not scan_dir.is_dir():
                        self._send_json(404, {"error": f"Scan folder not found: {scan}"})
                        return
                    saved = corrections.save_corrections(scan_dir, body)
                    self._send_json(200, {"ok": True, "corrections": saved})
                    return

                if path.startswith("/api/scans/") and path.endswith("/recompute"):
                    raw_scan = path[len("/api/scans/") : -len("/recompute")]
                    scan = _safe_scan_name(raw_scan)
                    if not scan:
                        self._send_json(400, {"error": "Invalid scan name."})
                        return
                    scan_dir = server_ref.output_dir / scan
                    if not scan_dir.is_dir():
                        self._send_json(404, {"error": f"Scan folder not found: {scan}"})
                        return

                    if isinstance(body.get("corrections"), dict):
                        corrections.save_corrections(scan_dir, body["corrections"])

                    vol_path = server_ref._find_vol_file(scan)
                    if vol_path is None:
                        self._send_json(
                            404,
                            {
                                "error": (
                                    f"Could not locate {scan}.vol in the input folder. "
                                    "Check configuration_used.txt or pass --input."
                                )
                            },
                        )
                        return

                    try:
                        from octolyzer import main as octolyzer_main

                        with server_ref._recompute_lock:
                            result = octolyzer_main.recompute_scan(
                                vol_path,
                                server_ref.output_dir,
                                collate=bool(body.get("collate", True)),
                                verbose=False,
                            )
                    except Exception as exc:
                        debug_path = scan_dir / f"{scan}_recompute_debug.log"
                        try:
                            debug_path.write_text(traceback.format_exc(), encoding="utf-8")
                        except OSError:
                            pass
                        self._send_json(
                            500,
                            {
                                "error": f"{type(exc).__name__}: {exc}",
                                "debug_log": debug_path.name,
                            },
                        )
                        return

                    html_file = server_ref.output_dir / builder.REVIEW_DIRECTORY / f"{scan}.html"
                    manifest = _read_manifest_from_html(html_file) if html_file.is_file() else None
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "filename": scan,
                            "result": result,
                            "manifest": manifest,
                            "has_corrections": corrections.has_any_corrections(scan_dir),
                            "choroid_metrics": corrections.choroid_edit_metrics(scan_dir),
                        },
                    )
                    return

                self._send_json(404, {"error": "Not found."})

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", self._requested_port), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def _find_vol_file(self, scan: str) -> Path | None:
        if self.analysis_dir is not None:
            candidate = self.analysis_dir / f"{scan}.vol"
            if candidate.is_file():
                return candidate
        # Fallback: re-read configuration_used.txt in case it was updated
        analysis_dir = _read_analysis_directory(self.output_dir)
        if analysis_dir is not None:
            candidate = analysis_dir / f"{scan}.vol"
            if candidate.is_file():
                self.analysis_dir = analysis_dir
                return candidate
        return None

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
