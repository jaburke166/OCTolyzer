"""Handle ``octolyzer://`` URLs and register the OS protocol association."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import signal
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from octolyzer.review import builder as review_builder

SCHEME = "octolyzer"
REVIEW_ACTION = "open-review"
DEFAULT_REVIEW_PORT = 18765


def repository_root() -> Path:
    return REPOSITORY_ROOT


def output_directory_from_url(uri: str) -> Path:
    """Resolve and validate the OCTolyzer output folder encoded in a protocol URL."""
    parsed = urllib.parse.urlsplit(uri)
    if parsed.scheme.lower() != SCHEME or parsed.netloc.lower() != REVIEW_ACTION:
        raise ValueError(f"Unsupported OCTolyzer URL: {uri}")

    query = urllib.parse.parse_qs(parsed.query)
    output_values = query.get("output")
    hub_values = query.get("hub")
    if len(output_values or []) == 1:
        output_dir = Path(output_values[0]).expanduser()
    elif len(hub_values or []) == 1:
        hub_uri = hub_values[0]
        hub_parts = urllib.parse.urlsplit(hub_uri)
        if hub_parts.scheme.lower() != "file":
            raise ValueError("The review hub must be a local file:// URL.")
        if hub_parts.netloc not in ("", "localhost"):
            raise ValueError("Network file URLs are not supported.")
        raw_path = urllib.request.url2pathname(urllib.parse.unquote(hub_parts.path))
        if os.name == "nt" and raw_path.startswith("/") and len(raw_path) > 2 and raw_path[2] == ":":
            raw_path = raw_path[1:]
        output_dir = Path(raw_path).parent
    else:
        raise ValueError("The protocol URL did not contain an output folder.")

    output_dir = output_dir.resolve()
    if not output_dir.is_dir():
        raise ValueError(f"Output folder does not exist: {output_dir}")
    if not (output_dir / "review.html").is_file() or not (output_dir / "review").is_dir():
        raise ValueError(
            f"{output_dir} is not an OCTolyzer output folder with review files."
        )
    return output_dir


def protocol_url(output_directory: str | os.PathLike[str]) -> str:
    output = Path(output_directory).expanduser().resolve()
    return f"{SCHEME}://{REVIEW_ACTION}?{urllib.parse.urlencode({'output': str(output)})}"


def _server_record_path(output_dir: Path) -> Path:
    digest = hashlib.sha256(str(output_dir).encode("utf-8")).hexdigest()[:24]
    if os.name == "nt":
        cache = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "OCTolyzer" / "protocol"
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "octolyzer" / "protocol"
    return cache / f"{digest}.json"


def _reuse_existing_server(output_dir: Path) -> str | None:
    record_path = _server_record_path(output_dir)
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if Path(str(record.get("output", ""))) != output_dir:
            return None
        url = str(record.get("url") or "")
        if not url.startswith("http://127.0.0.1:"):
            return None
        with urllib.request.urlopen(url + "api/status", timeout=0.5) as response:
            status = json.loads(response.read().decode("utf-8"))
        return url if status.get("ok") else None
    except (OSError, ValueError, urllib.error.URLError, json.JSONDecodeError):
        return None


def _write_server_record(output_dir: Path, url: str) -> Path:
    record_path = _server_record_path(output_dir)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = record_path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"output": str(output_dir), "url": url, "pid": os.getpid()}),
        encoding="utf-8",
    )
    temporary.replace(record_path)
    return record_path


def _review_daemon_record() -> Path:
    if os.name == "nt":
        cache = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "OCTolyzer"
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "octolyzer"
    return cache / "review-daemon.json"


def _saved_review_output() -> Path | None:
    try:
        payload = json.loads(_review_daemon_record().read_text(encoding="utf-8"))
        output = Path(str(payload.get("output") or "")).expanduser().resolve()
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    if (output / "review.html").is_file() and (output / "review").is_dir():
        return output
    return None


def _status_url(port: int = DEFAULT_REVIEW_PORT) -> str:
    return f"http://127.0.0.1:{port}"


def _read_review_daemon_status() -> dict[str, object] | None:
    try:
        with urllib.request.urlopen(_status_url() + "/api/status", timeout=0.5) as response:
            status = json.loads(response.read().decode("utf-8"))
        return status if status.get("ok") else None
    except (OSError, ValueError, urllib.error.URLError, json.JSONDecodeError):
        return None


def _stop_recorded_review_daemon() -> None:
    record_path = _review_daemon_record()
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        pid = int(record.get("pid") or 0)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return
    if pid <= 0:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False)
        else:
            os.kill(pid, signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        return
    for _ in range(20):
        if _read_review_daemon_status() is None:
            break
        time.sleep(0.1)


def ensure_background_review_server(
    output_directory: str | os.PathLike[str],
    *,
    python_executable: str | os.PathLike[str] | None = None,
) -> str:
    """Keep one detached ReviewServer alive for standalone review.html discovery."""
    output = Path(output_directory).expanduser().resolve()
    if not (output / "review.html").is_file() or not (output / "review").is_dir():
        raise ValueError(f"Review files are not available in {output}.")

    existing = _read_review_daemon_status()
    if (
        existing
        and int(existing.get("schema") or 0) >= review_builder.SCHEMA_VERSION
        and Path(str(existing.get("output") or "")).resolve() == output
    ):
        return str(existing.get("url") or _status_url() + "/")

    if existing:
        _stop_recorded_review_daemon()

    root = repository_root()
    python = Path(python_executable or sys.executable).expanduser()
    command = [
        str(python),
        "-m",
        "octolyzer.review",
        str(output),
        "--serve",
        "--port",
        str(DEFAULT_REVIEW_PORT),
        "--no-browser",
    ]
    kwargs: dict[str, object] = {
        "cwd": root,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "start_new_session": os.name != "nt",
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NO_WINDOW
        )
    process = subprocess.Popen(command, **kwargs)
    record_path = _review_daemon_record()
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(
        json.dumps({"pid": process.pid, "output": str(output), "url": _status_url() + "/"}),
        encoding="utf-8",
    )

    for _ in range(100):
        status = _read_review_daemon_status()
        if status and Path(str(status.get("output") or "")).resolve() == output:
            return str(status.get("url") or _status_url() + "/")
        if process.poll() is not None:
            break
        time.sleep(0.1)
    raise RuntimeError("The background OCTolyzer ReviewServer did not become ready.")


def _handler_python(root: Path) -> Path:
    if os.name == "nt":
        executable = root / ".venv" / "Scripts" / "pythonw.exe"
        if not executable.is_file():
            executable = root / ".venv" / "Scripts" / "python.exe"
    else:
        executable = root / ".venv" / "bin" / "python"
    if not executable.is_file():
        raise FileNotFoundError(f"OCTolyzer .venv Python is missing: {executable}")
    return executable


def register_protocol_handler(
    root: str | os.PathLike[str] | None = None,
    *,
    platform_name: str | None = None,
) -> Path:
    """Register a per-user handler that launches with the repository's .venv."""
    root_path = Path(root or repository_root()).expanduser().resolve()
    python = _handler_python(root_path)
    platform = (platform_name or sys.platform).lower()

    if platform.startswith("win") or platform == "nt":
        return _register_windows(root_path, python)
    if platform == "darwin":
        return _register_macos(root_path, python)
    return _register_linux(root_path, python)


def _register_windows(root: Path, python: Path) -> Path:
    import winreg

    key_path = r"Software\Classes\octolyzer"
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key_path) as key:
        winreg.SetValueEx(key, "", 0, winreg.REG_SZ, "URL:OCTolyzer Review Protocol")
        winreg.SetValueEx(key, "URL Protocol", 0, winreg.REG_SZ, "")
    command = f'"{python}" "{root / "gui" / "protocol.py"}" "%1"'
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key_path + r"\shell\open\command") as key:
        winreg.SetValueEx(key, "", 0, winreg.REG_SZ, command)
    return root / "OCTolyzer.bat"


def _register_macos(root: Path, python: Path) -> Path:
    app = (
        Path.home()
        / "Library"
        / "Application Support"
        / "OCTolyzer"
        / "OCTolyzer Review Handler.app"
    )
    plist = app / "Contents" / "Info.plist"
    app.parent.mkdir(parents=True, exist_ok=True)
    script = app.parent / "OCTolyzerReviewHandler.applescript"
    (app.parent / "protocol.log").write_text("", encoding="utf-8")
    launcher = root / "OCTolyzer.command"
    if not launcher.is_file():
        launcher = root / "gui" / "launchers" / "OCTolyzer.command"
    pending_uri = app.parent / "pending-protocol-uri"
    script.write_text(
        "on open location this_URL\n"
        f'  do shell script "printf %s " & quoted form of this_URL & '
        f'" > " & quoted form of "{pending_uri}"\n'
        f'  do shell script "/usr/bin/open " & quoted form of "{launcher}"\n'
        "end open location\n",
        encoding="utf-8",
    )
    osacompile = shutil.which("osacompile")
    if osacompile is None:
        raise FileNotFoundError("macOS osacompile is required to register octolyzer://.")
    if app.exists():
        shutil.rmtree(app)
    subprocess.run([osacompile, "-o", str(app), str(script)], check=True)
    with plist.open("rb") as stream:
        payload = plistlib.load(stream)
    payload.update(
        {
            "CFBundleDisplayName": "OCTolyzer Review Handler",
            "CFBundleIdentifier": "org.octolyzer.review-handler",
            "CFBundleName": "OCTolyzer Review Handler",
            "CFBundleShortVersionString": "1.0",
            "CFBundleURLTypes": [
                {
                    "CFBundleURLName": "OCTolyzer review",
                    "CFBundleURLSchemes": [SCHEME],
                }
            ],
            "LSBackgroundOnly": True,
        }
    )
    with plist.open("wb") as stream:
        plistlib.dump(payload, stream)
    launch_services = Path(
        "/System/Library/Frameworks/CoreServices.framework/Frameworks/"
        "LaunchServices.framework/Support/lsregister"
    )
    if launch_services.is_file():
        subprocess.run([str(launch_services), "-f", str(app)], check=False)
    return app


def _shell_quote(value: Path) -> str:
    text = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def _register_linux(root: Path, python: Path) -> Path:
    data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    applications = data_home / "applications"
    applications.mkdir(parents=True, exist_ok=True)
    desktop = applications / "octolyzer-review.desktop"
    desktop.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=OCTolyzer Review Handler\n"
        f"Exec={_shell_quote(python)} {_shell_quote(root / 'gui' / 'protocol.py')} %u\n"
        "Terminal=false\n"
        "NoDisplay=true\n"
        "MimeType=x-scheme-handler/octolyzer;\n",
        encoding="utf-8",
    )
    if shutil.which("xdg-mime"):
        subprocess.run(
            ["xdg-mime", "default", desktop.name, "x-scheme-handler/octolyzer"],
            check=False,
        )
    return desktop


def run_protocol(uri: str) -> int:
    from octolyzer.review.server import ReviewServer

    output_dir = output_directory_from_url(uri)
    existing = _reuse_existing_server(output_dir)
    if existing:
        webbrowser.open(existing)
        return 0

    server = ReviewServer(output_dir, port=DEFAULT_REVIEW_PORT)
    url = server.start()
    record_path = _write_server_record(output_dir, url)
    webbrowser.open(url)
    try:
        while server.running:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if int(record.get("pid", -1)) == os.getpid():
                record_path.unlink()
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    return 0


def run_review_service() -> int:
    """Run the persistent per-user ReviewServer supervisor."""
    from octolyzer.review.server import ReviewServer

    active_server: ReviewServer | None = None
    active_output: Path | None = None
    while True:
        output = _saved_review_output()
        if output is None:
            if active_server is not None:
                active_server.stop()
                active_server = None
                active_output = None
            time.sleep(5.0)
            continue
        if active_server is None or active_output != output or not active_server.running:
            if active_server is not None:
                active_server.stop()
            active_server = ReviewServer(output, port=DEFAULT_REVIEW_PORT)
            try:
                url = active_server.start()
                active_output = output
                _review_daemon_record().write_text(
                    json.dumps({"pid": os.getpid(), "output": str(output), "url": url}),
                    encoding="utf-8",
                )
            except (OSError, ValueError):
                active_server = None
                active_output = None
                time.sleep(5.0)
                continue
        time.sleep(2.0)


def register_review_service(
    root: str | os.PathLike[str] | None = None,
    *,
    platform_name: str | None = None,
) -> Path:
    """Install an always-on per-user service that restores the latest review output."""
    root_path = Path(root or repository_root()).expanduser().resolve()
    python = _handler_python(root_path)
    script = root_path / "gui" / "protocol.py"
    platform = (platform_name or sys.platform).lower()

    if platform.startswith("win") or platform == "nt":
        command = f'"{python}" "{script}" --restore-review-service'
        subprocess.run(
            [
                "schtasks", "/Create", "/TN", "OCTolyzer Review Service",
                "/TR", command, "/SC", "ONLOGON", "/RL", "LIMITED", "/F",
            ],
            check=False,
        )
        subprocess.run(["schtasks", "/Run", "/TN", "OCTolyzer Review Service"], check=False)
        return root_path / "OCTolyzer.bat"

    if platform == "darwin":
        label = "org.octolyzer.review-service"
        agents = Path.home() / "Library" / "LaunchAgents"
        agents.mkdir(parents=True, exist_ok=True)
        plist_path = agents / f"{label}.plist"
        log_dir = Path.home() / "Library" / "Logs" / "OCTolyzer"
        log_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "Label": label,
            "ProgramArguments": [str(python), str(script), "--restore-review-service"],
            "WorkingDirectory": str(root_path),
            "RunAtLoad": True,
            "KeepAlive": True,
            "StandardOutPath": str(log_dir / "review-service.log"),
            "StandardErrorPath": str(log_dir / "review-service.log"),
            "EnvironmentVariables": {"PYTHONUNBUFFERED": "1"},
        }
        with plist_path.open("wb") as stream:
            plistlib.dump(payload, stream)
        uid = os.getuid()
        subprocess.run(["launchctl", "bootout", f"gui/{uid}", str(plist_path)], check=False)
        subprocess.run(["launchctl", "bootstrap", f"gui/{uid}", str(plist_path)], check=False)
        subprocess.run(["launchctl", "kickstart", "-k", f"gui/{uid}/{label}"], check=False)
        return plist_path

    systemd_dir = Path.home() / ".config" / "systemd" / "user"
    systemd_dir.mkdir(parents=True, exist_ok=True)
    service_path = systemd_dir / "octolyzer-review.service"
    service_path.write_text(
        "[Unit]\n"
        "Description=OCTolyzer Review Service\n"
        "After=graphical-session.target\n\n"
        "[Service]\n"
        f"ExecStart={python} {script} --restore-review-service\n"
        f"WorkingDirectory={root_path}\n"
        "Restart=always\n"
        "RestartSec=5\n\n"
        "[Install]\n"
        "WantedBy=default.target\n",
        encoding="utf-8",
    )
    if shutil.which("systemctl"):
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
        subprocess.run(["systemctl", "--user", "enable", "--now", "octolyzer-review.service"], check=False)
    return service_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Register or run the OCTolyzer review URL handler.")
    parser.add_argument("--register", action="store_true", help="Register the octolyzer:// handler.")
    parser.add_argument(
        "--register-review-service",
        action="store_true",
        help="Install the per-user always-on review service.",
    )
    parser.add_argument(
        "--restore-review-service",
        action="store_true",
        help="Run the review service supervisor using the last saved output.",
    )
    parser.add_argument("uri", nargs="?", help="octolyzer://open-review URL.")
    args = parser.parse_args(argv)
    if args.register:
        print(f"Registered OCTolyzer protocol handler: {register_protocol_handler()}")
        return 0
    if args.register_review_service:
        print(f"Registered OCTolyzer review service: {register_review_service()}")
        return 0
    if args.restore_review_service:
        return run_review_service()
    if not args.uri:
        parser.error("Provide an octolyzer:// URL or use --register.")
    try:
        return run_protocol(args.uri)
    except (OSError, ValueError) as exc:
        print(f"Unable to open OCTolyzer review: {exc}", file=sys.stderr)
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".html",
            prefix="octolyzer-review-error-",
            encoding="utf-8",
            delete=False,
        ) as page:
            page.write(
                "<!doctype html><html><head><meta charset=\"utf-8\">"
                "<title>OCTolyzer Review</title></head><body>"
                "<h1>Unable to start OCTolyzer editing</h1><p>"
                f"{html.escape(str(exc))}</p>"
                "<p>Open the review.html file in its original OCTolyzer output folder "
                "and try Start editing again.</p></body></html>"
            )
            webbrowser.open(Path(page.name).as_uri())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
