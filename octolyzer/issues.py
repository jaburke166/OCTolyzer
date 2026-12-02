"""Coded, user-friendly issue reporting for OCTolyzer.

Every warning or error OCTolyzer shows to a user has a stable code such as
``SLO-W202`` (area ``SLO``, severity ``W`` for warning, number ``202``). The
registry below is the single source of truth for what each code means and what
the user should do about it; ``python -m octolyzer.issues --markdown`` renders
it as the reference document shipped in ``instructions/error_codes.md``.

Typical use inside the pipeline::

    with issues.scope("scan01.vol", save_path):
        ...
        line = issues.report("SLO-W202")
        logging_list.append(line)
        if verbose:
            print(line)

``report`` records a structured :class:`Issue` in the active scope and returns
the one-line, human-readable message, e.g.::

    [SLO-W202] SLO: Fovea not found. Check the SLO image: eye side and
    fovea-centred measurements may be unreliable.

Technical details of unexpected exceptions (the traceback) are never shown in
the user-facing log: :func:`report_exception` writes them to a debug log file
and the message points to it.
"""

from __future__ import annotations

import argparse
import contextlib
import contextvars
import json
import os
import re
import sys
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

SEVERITIES = {"E": "error", "W": "warning", "I": "info"}
SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}
AREAS = {
    "CFG": "Configuration",
    "LOAD": "Loading files",
    "SLO": "SLO image analysis",
    "OCT": "OCT B-scan analysis",
    "MAP": "Thickness maps and grids",
    "OUT": "Saving results",
    "SYS": "System",
}
CODE_PATTERN = re.compile(r"^(?P<area>[A-Z]+)-(?P<severity>[EWI])(?P<number>\d{3})$")
LINE_PATTERN = re.compile(r"^\s*\[(?P<code>[A-Z]+-(?P<severity>[EWI])\d{3})\]")


@dataclass(frozen=True)
class Code:
    """Definition of one issue code.

    ``title`` and ``hint`` are :meth:`str.format` templates: the keyword
    arguments given to :func:`report` fill them in. ``location`` is the default
    place shown before the title (``"SLO"``, ``"Peripapillary B-scan"``, ...);
    when B-scans are given to :func:`report` they take its place.
    ``fatal`` marks errors after which the file has no measurements.
    ``per_bscan`` marks issues about one B-scan: they pick up the B-scan being
    processed from :func:`context` / :func:`set_context`.
    """

    code: str
    title: str
    hint: str = ""
    location: str = ""
    fatal: bool = False
    per_bscan: bool = False

    @property
    def severity(self) -> str:
        return SEVERITIES[self.code.split("-")[1][0]]

    @property
    def area(self) -> str:
        return self.code.split("-")[0]


_CATALOGUE = (
    # Configuration
    Code("CFG-E001", "Configuration file is invalid: {reason}",
         "Correct this setting in the configuration and run the analysis again.",
         "Configuration"),
    Code("CFG-W002", "{reason}", "", "Configuration"),

    # Loading files
    Code("LOAD-E001", "Input folder not found ({path})",
         "Choose an existing folder that contains the .vol files to analyse.", "Input"),
    Code("LOAD-E002", "No .vol files found in {path}",
         "Check the input folder. OCTolyzer analyses Heidelberg .vol exports only.", "Input"),
    Code("LOAD-E003", "File could not be read",
         "The file may be corrupt, incomplete or an unsupported scan type. "
         "Try exporting it again from Heyex.", "File", fatal=True),
    Code("LOAD-E006", "Unsupported image input",
         "Provide a path to an image file or an image array.", "File", fatal=True),
    Code("LOAD-I004", "OCT angiography scan skipped",
         "OCT-A scans are not supported.", "File"),
    Code("LOAD-I005", "Already analysed: previous results loaded",
         "Delete this file's output folder to analyse it again.", "File"),
    Code("LOAD-W010", "File only contains the ILM and BM boundaries",
         "Only whole-retina thickness can be measured. Segment the inner retinal "
         "layers in Heyex to measure them.", "OCT"),
    Code("LOAD-W012", "Inner retinal layer segmentation missing ({n_missing} of {n_scans} B-scans)",
         "Inner layer results for these B-scans may be incomplete. "
         "Segment the inner retinal layers in Heyex.", "OCT"),
    Code("LOAD-W013", "Inner retinal layers missing in over half of the B-scans",
         "Only the whole retina is analysed. Segment the inner retinal layers in "
         "Heyex to analyse them.", "OCT"),
    Code("LOAD-W014", "Retinal layer segmentations could not be read",
         "Retinal layers are ignored for this file. Check scan quality and the layer "
         "segmentations in Heyex.", "OCT"),

    # SLO
    Code("SLO-E200", "SLO analysis failed",
         "OCT analysis continues without SLO measurements.", "SLO"),
    Code("SLO-W201", "Optic disc not found",
         "Check the SLO image. Optic disc measurements are not available.", "SLO"),
    Code("SLO-W202", "Fovea not found",
         "Check the SLO image: eye side and fovea-centred measurements may be unreliable.",
         "SLO"),
    Code("SLO-W203", "{eye} eye assumed ({reason})",
         "Check that the eye (left/right) is correct.", "SLO"),
    Code("SLO-W204", "Artery-vein ratio above 1{zones}",
         "Arteries and veins may be swapped. Check the artery-vein segmentation.", "SLO"),
    Code("SLO-W205", "Pixel scale {scale} is not valid ({reason})",
         "SLO measurements are given in pixels instead of microns.", "SLO"),
    Code("SLO-I206", "Manual annotation used ({what})",
         "SLO measurements were recomputed from your annotation.", "SLO"),

    # OCT
    Code("OCT-E300", "OCT analysis failed",
         "This file was skipped and has no measurements. If it keeps happening, "
         "send the debug log to the OCTolyzer team.", "File", fatal=True),
    Code("OCT-W301", "Fovea not found",
         "Measurements for this B-scan are set to -1. Check the scan is fovea-centred.",
         "OCT", per_bscan=True),
    Code("OCT-W302", "Scan narrower than requested measurement region ({requested} mm > {available} mm)",
         "Measuring 1500 microns either side of the fovea instead.", "OCT"),
    Code("OCT-W320", "{layer} segmentation too short for the {roi} micron region",
         "Measurements set to -1. Extend the segmentation or reduce linescan_roi_distance.",
         "OCT", per_bscan=True),
    Code("OCT-W321", "{layer} segmentation missing ({percent}% of the scan width)",
         "Thickness was interpolated across the gap. Check the segmentation.",
         "Peripapillary B-scan"),
    Code("OCT-W322", "{layer} segmentation could not be saved",
         "Saved as blank (NA) in the segmentation output.", "OCT", per_bscan=True),
    Code("OCT-W323", "{layer} segmentation shorter than the {roi} micron region",
         "The {side} measurement point was moved {pixels} pixels inwards; values may be "
         "slightly under-estimated.", "OCT", per_bscan=True),
    Code("OCT-W330", "Scan off-centre from the optic disc ({percent}% of disc diameter)",
         "Check the scan placement and the optic disc segmentation.", "Peripapillary B-scan"),
    Code("OCT-W331", "No SLO available: peripapillary grid centred on the B-scan",
         "The grid is likely off-centre. Enable SLO analysis for accurate alignment.",
         "Peripapillary B-scan"),
    Code("OCT-W332", "Scan is not fovea-centred (AV-line scan)",
         "Thickness and area are not measured for this scan type; images are saved instead.",
         "OCT"),
    Code("OCT-W333", "Overview image not available for a {n_scans}-B-scan {pattern}",
         "Measurements are unaffected. Please report this scan pattern on GitHub.", "OCT"),
    Code("OCT-I340", "Manual fovea annotation used",
         "OCT measurements were recomputed from your annotation.", "OCT"),
    Code("OCT-I341", "Manual choroid boundary annotation used",
         "OCT measurements were recomputed from your annotation.", "OCT"),

    # Maps and grids
    Code("MAP-W401", "{layer} segmentation missing",
         "This B-scan is left empty in the thickness map.", "Map", per_bscan=True),
    Code("MAP-W402", "Large gaps in {n_maps} thickness map(s) (worst: {worst})",
         "Missing values were filled in from neighbouring points. Check these maps; "
         "the affected grid regions are listed per map.", "Maps"),
    Code("MAP-W403", "{grid} grid ({size} mm) does not fit in the scan",
         "The whole image was measured, centred on the image rather than the fovea.", "Map"),
    Code("MAP-W404", "Fovea not found: map centred on the scan",
         "The grid may be off-centre. Check fovea detection.", "Map"),
    Code("MAP-W405", "{layer} thickness could not be measured",
         "This B-scan is left empty in the thickness map.", "Map", per_bscan=True),
    Code("MAP-I406", "Square grid extends past the scan in {n_maps} map(s)",
         "Edge cells partly outside the scanned area were filled in from neighbouring "
         "points. This is expected for wide grids.", "Maps"),
    Code("MAP-I407", "Small gaps filled in {n_maps} thickness map(s) (at most {worst_percent}% of a region)",
         "Values were filled in from neighbouring points; results are reliable.", "Maps"),

    # Saving results
    Code("OUT-E501", "Review file could not be saved",
         "Analysis results are unaffected.", "Output"),
    Code("OUT-E502", "Review hub could not be written",
         "Analysis results are unaffected.", "Output"),
    Code("OUT-I510", "Removed results of {n_scans} scan(s) no longer in the input folder",
         "Their result folders, segmentation images and review files were deleted. "
         "Turn off 'clean_output' to keep results of removed scans.", "Output"),
    Code("OUT-I511", "Moved manual annotations of {n_scans} removed scan(s) to removed_annotations",
         "They are moved back automatically if the scan is added to the input folder again. "
         "Delete the folder when they are no longer needed.", "Output"),
    Code("OUT-I512", "Restored manual annotations for {n_scans} scan(s) added back to the input folder",
         "The annotations are used when these scans are analysed.", "Output"),
    Code("OUT-W513", "Could not remove old result {path}",
         "Close the file if it is open (e.g. in Excel or a browser), wait for cloud sync "
         "to finish, then run again or delete it by hand.", "Output"),

    # System
    Code("SYS-E900", "Unexpected error",
         "If it keeps happening, send the debug log to the OCTolyzer team.", "", fatal=True),
)

REGISTRY: dict[str, Code] = {code.code: code for code in _CATALOGUE}


# ----------------------------------------------------------------------------
# Layer names
# ----------------------------------------------------------------------------

LAYER_SEQUENCE = (
    "ILM", "RNFL", "GCL", "IPL", "INL", "OPL", "ELM",
    "PR1", "PR2", "RPE", "BM", "CHORupper", "CHORlower",
)
_LAYER_NAMES = {
    "ILM_BM": "Retina",
    "retina": "Retina",
    "ILM_ELM": "Inner retina",
    "ELM_BM": "Outer retina",
    "OPL_ELM": "ONL",
    "CHORupper_CHORlower": "Choroid",
    "choroid": "Choroid",
    "choroid_vessel": "Choroid vessel",
}


def layer_name(key) -> str:
    """Return a readable layer name for a layer key such as ``ILM_RNFL``."""
    if key is None:
        return ""
    key = str(key)
    if key in _LAYER_NAMES:
        return _LAYER_NAMES[key]
    if "_" in key:
        upper, lower = key.split("_", 1)
        if upper in LAYER_SEQUENCE and lower in LAYER_SEQUENCE:
            if LAYER_SEQUENCE.index(lower) - LAYER_SEQUENCE.index(upper) == 1:
                return lower
            return f"{upper}-{lower}"
    return key


# ----------------------------------------------------------------------------
# Issues and scopes
# ----------------------------------------------------------------------------

@dataclass
class Issue:
    code: str
    severity: str
    message: str
    hint: str = ""
    location: str = ""
    file: str = ""
    bscans: list = field(default_factory=list)
    layer: str = ""
    detail: str = ""
    debug_log: str = ""
    fatal: bool = False
    details: list = field(default_factory=list)

    def line(self) -> str:
        text = f"[{self.code}] "
        if self.location:
            text += f"{self.location}: "
        text += self.message
        if not text.endswith((".", "!", "?")):
            text += "."
        if self.hint:
            text += f" {self.hint}"
        if self.debug_log:
            text += f" Technical details: {self.debug_log}"
        return text

    def to_dict(self) -> dict:
        return asdict(self)


class Scope:
    """Collects the issues reported while one file is being analysed."""

    def __init__(self, file: str = "", save_path=None):
        self.file = file
        self.save_path = save_path
        self.issues: list[Issue] = []
        self.context: dict = {}
        self.pending: dict = {}


class Run:
    """Collects issues across all files of a batch run."""

    def __init__(self, output_directory=None):
        self.output_directory = output_directory
        self.issues: list[Issue] = []
        self.files: list[str] = []


_scope: contextvars.ContextVar = contextvars.ContextVar("octolyzer_issue_scope", default=None)
_run: Run | None = None


def start_run(output_directory=None) -> Run:
    """Begin collecting issues for a batch run writing to ``output_directory``."""
    global _run
    _run = Run(output_directory)
    return _run


def current_run() -> Run | None:
    return _run


def end_run() -> Run | None:
    global _run
    run, _run = _run, None
    return run


@contextlib.contextmanager
def scope(file: str = "", save_path=None):
    """Attach every issue reported inside the block to ``file``."""
    file = os.path.basename(str(file)) if file else ""
    parent = _scope.get()
    if parent is not None and parent.file == file:
        # Nested scope for the same file (e.g. main.run around analyse.analyse):
        # share the collector so nothing is reported twice.
        if save_path is not None and parent.save_path is None:
            parent.save_path = save_path
        yield parent
        return
    new_scope = Scope(file, save_path)
    token = _scope.set(new_scope)
    if _run is not None and file and file not in _run.files:
        _run.files.append(file)
    try:
        yield new_scope
    finally:
        _scope.reset(token)


@contextlib.contextmanager
def context(**values):
    """Add default fields (e.g. ``bscan=3, layer="ILM_RNFL"``) for nested reports."""
    current = _scope.get()
    if current is None:
        yield
        return
    previous = dict(current.context)
    current.context.update({key: value for key, value in values.items() if value is not None})
    try:
        yield
    finally:
        current.context = previous


def set_context(**values) -> None:
    """Set default fields for later reports in the current scope (see :func:`context`)."""
    current = _scope.get()
    if current is not None:
        current.context.update({key: value for key, value in values.items() if value is not None})


def clear_context(*keys) -> None:
    current = _scope.get()
    if current is not None:
        for key in keys:
            current.context.pop(key, None)


def context_value(key, default=None):
    """Current value of a context field (see :func:`set_context`)."""
    current = _scope.get()
    return current.context.get(key, default) if current is not None else default


def accumulate(key: str, item) -> None:
    """Hold ``item`` until :func:`take` gathers everything stored under ``key``.

    Used to turn many small findings (e.g. gaps in each thickness map) into
    one combined issue per file.
    """
    current = _scope.get()
    if current is not None:
        current.pending.setdefault(key, []).append(item)


def take(key: str) -> list:
    current = _scope.get()
    return current.pending.pop(key, []) if current is not None else []


def current_scope() -> Scope | None:
    return _scope.get()


def _location(code: Code, bscans, location, fields) -> str:
    if location is not None:
        return location
    if bscans:
        bscans = sorted({int(b) for b in bscans})
        if len(bscans) == 1:
            return f"B-scan {bscans[0]}"
        if len(bscans) > 12:
            shown = ", ".join(str(b) for b in bscans[:10])
            return f"B-scans {shown} and {len(bscans) - 10} more"
        return "B-scans " + ", ".join(str(b) for b in bscans)
    return code.location.format(**fields) if code.location else ""


def _format(template: str, fields: dict) -> str:
    try:
        return template.format(**fields)
    except (KeyError, IndexError, ValueError):
        # Never let a reporting problem stop an analysis.
        return template


def make_issue(code: str, *, bscan=None, bscans=None, layer=None, location=None,
               file=None, detail="", debug_log="", details=None, **fields) -> Issue:
    """Build (but do not record) an :class:`Issue` for ``code``."""
    if code not in REGISTRY:
        raise ValueError(f"Unknown OCTolyzer issue code: {code}")
    definition = REGISTRY[code]
    current = _scope.get()
    ctx = dict(current.context) if current is not None else {}
    if bscan is None and bscans is None and definition.per_bscan:
        bscan = ctx.get("bscan")
    if layer is None and "{layer}" in definition.title:
        layer = ctx.get("layer")
    slices = list(bscans or [])
    if bscan is not None:
        slices.append(bscan)
    slices = sorted({int(b) for b in slices})
    fields = {**{k: v for k, v in ctx.items() if k not in ("bscan", "bscans", "layer")}, **fields}
    fields["layer"] = layer_name(layer) if layer is not None else "Layer"
    message = _format(definition.title, fields)
    hint = _format(definition.hint, fields)
    if file is None:
        file = current.file if current is not None else ""
    return Issue(
        code=code,
        severity=definition.severity,
        message=message[:1].upper() + message[1:] if message else message,
        hint=hint,
        location=_location(definition, slices, location, fields),
        file=file or "",
        bscans=slices,
        layer=layer_name(layer) if layer is not None else "",
        detail=detail,
        debug_log=debug_log,
        details=[str(d) for d in (details or [])],
        fatal=definition.fatal,
    )


def _same(a: Issue, b: Issue) -> bool:
    return (a.code, a.file, a.location, a.message) == (b.code, b.file, b.location, b.message)


def record(issue: Issue) -> Issue:
    """Store ``issue`` in the current scope and run (identical repeats are kept once)."""
    current = _scope.get()
    if current is not None:
        if any(_same(issue, other) for other in current.issues):
            return issue
        current.issues.append(issue)
    if _run is not None:
        _run.issues.append(issue)
    return issue


def report(code: str, **kwargs) -> str:
    """Record an issue and return its one-line, user-facing message."""
    return record(make_issue(code, **kwargs)).line()


def _debug_log_path(file: str) -> Path | None:
    current = _scope.get()
    stem = Path(file).stem if file else "octolyzer"
    if current is not None and current.save_path and os.path.isdir(str(current.save_path)):
        return Path(current.save_path) / f"{stem}_debug.log"
    if _run is not None and _run.output_directory and os.path.isdir(str(_run.output_directory)):
        return Path(_run.output_directory) / "octolyzer_debug.log"
    return None


def _display_path(path: Path) -> str:
    if _run is not None and _run.output_directory:
        try:
            return str(path.relative_to(Path(_run.output_directory)))
        except ValueError:
            pass
    return str(path)


def write_debug(exc: BaseException, heading: str, file: str = "") -> Path | None:
    """Append the full traceback of ``exc`` to the debug log; return its path."""
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    stamp = datetime.now().isoformat(timespec="seconds")
    block = f"===== {stamp} {heading} {file}\n{text}\n"
    targets = []
    path = _debug_log_path(file)
    if path is not None:
        targets.append(path)
    if _run is not None and _run.output_directory and os.path.isdir(str(_run.output_directory)):
        run_log = Path(_run.output_directory) / "octolyzer_debug.log"
        if run_log not in targets:
            targets.append(run_log)
    for target in targets:
        try:
            with open(target, "a", encoding="utf-8") as handle:
                handle.write(block)
        except OSError:
            pass
    return path


def report_exception(code: str, exc: BaseException, **kwargs) -> str:
    """Record ``code`` for an unexpected exception and write its traceback to a debug log."""
    current = _scope.get()
    file = kwargs.get("file") or (current.file if current is not None else "")
    path = write_debug(exc, code, file)
    detail = f"{type(exc).__name__}: {exc}"
    return report(code, detail=detail, debug_log=_display_path(path) if path else "", **kwargs)


# ----------------------------------------------------------------------------
# Summaries and serialisation
# ----------------------------------------------------------------------------

def to_records(issues) -> list[dict]:
    return [issue.to_dict() if isinstance(issue, Issue) else dict(issue) for issue in issues]


def file_status(issues) -> str:
    records = to_records(issues)
    if any(r.get("fatal") for r in records):
        return "failed"
    if any(r.get("severity") in ("error", "warning") for r in records):
        return "warnings"
    return "ok"


def summarise(files, issues) -> dict:
    """Return per-file statuses and counts for a run."""
    records = to_records(issues)
    by_file = {name: [] for name in files}
    for record_ in records:
        by_file.setdefault(record_.get("file", ""), []).append(record_)
    statuses = {name: file_status(items) for name, items in by_file.items() if name}
    return {
        "files": statuses,
        "counts": {
            "files": len(statuses),
            "ok": sum(1 for s in statuses.values() if s == "ok"),
            "warnings": sum(1 for s in statuses.values() if s == "warnings"),
            "failed": sum(1 for s in statuses.values() if s == "failed"),
            "errors": sum(1 for r in records if r.get("severity") == "error"),
            "warning_issues": sum(1 for r in records if r.get("severity") == "warning"),
        },
    }


def write_json(path, issues, files=None) -> Path:
    records = to_records(issues)
    files = list(files) if files is not None else sorted({r["file"] for r in records if r["file"]})
    payload = {"version": 1, "summary": summarise(files, records), "issues": records}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_json(path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": 1, "summary": {}, "issues": []}


def summary_lines(files, issues) -> list[str]:
    """Plain-text run summary for the end of the processing log."""
    records = to_records(issues)
    summary = summarise(files, records)
    counts = summary["counts"]
    lines = [
        "",
        "=" * 60,
        "RUN SUMMARY",
        f"{counts['files']} file(s): {counts['ok']} OK, {counts['warnings']} with warnings, "
        f"{counts['failed']} failed.",
    ]
    for name, status in summary["files"].items():
        shown = [r for r in records if r.get("file") == name and r.get("severity") != "info"]
        if not shown:
            continue
        lines.append("")
        lines.append(f"{name} ({status.upper()}):")
        shown.sort(key=lambda r: SEVERITY_ORDER.get(r.get("severity"), 3))
        for r in shown:
            lines.append("  " + Issue(**r).line())
            lines.extend(f"      - {d}" for d in r.get("details") or [])
    lines.append("=" * 60)
    lines.append("Error codes are explained in instructions/error_codes.md.")
    return lines


# ----------------------------------------------------------------------------
# Reference document
# ----------------------------------------------------------------------------

def catalogue_markdown() -> str:
    """Render the code registry as Markdown."""
    lines = [
        "# OCTolyzer error and warning codes",
        "",
        "<!-- Generated by `python -m octolyzer.issues --markdown instructions/error_codes.md`. "
        "Do not edit by hand. -->",
        "",
        "Every message OCTolyzer shows in its log has a code such as `SLO-W202`:",
        "",
        "- the first part is the area of the analysis (see the headings below);",
        "- the letter is the severity: **E** error, **W** warning, **I** information;",
        "- the number identifies the exact issue.",
        "",
        "**Errors** mean part or all of a file could not be analysed. **Warnings** mean results "
        "were produced but should be checked. **Information** messages record decisions "
        "OCTolyzer made for you.",
        "",
        "Technical details of unexpected errors are saved in `<file>_debug.log` inside the "
        "file's output folder, and in `octolyzer_debug.log` in the output folder.",
        "",
    ]
    for area, title in AREAS.items():
        codes = [c for c in _CATALOGUE if c.area == area]
        if not codes:
            continue
        lines += [f"## {area}: {title}", "", "| Code | Severity | Message | What to do |", "|---|---|---|---|"]
        for c in codes:
            message = re.sub(r"\{(\w+)\}", r"<\1>", c.title).replace("|", "\\|")
            hint = re.sub(r"\{(\w+)\}", r"<\1>", c.hint).replace("|", "\\|")
            severity = c.severity.capitalize() + (" (file skipped)" if c.fatal else "")
            lines.append(f"| `{c.code}` | {severity} | {message} | {hint} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="OCTolyzer issue codes")
    parser.add_argument("--markdown", nargs="?", const="-", metavar="PATH",
                        help="write the code reference as Markdown (to PATH or stdout)")
    args = parser.parse_args(argv)
    if args.markdown is None:
        for c in _CATALOGUE:
            print(f"{c.code}\t{c.severity}\t{c.title}")
        return 0
    text = catalogue_markdown()
    if args.markdown == "-":
        sys.stdout.write(text)
    else:
        Path(args.markdown).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
