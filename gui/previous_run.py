"""Validation and inspection helpers for reopening an OCTolyzer output folder."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from octolyzer.config_loader import Config, ConfigError, parse_config, validate_config
from octolyzer.review.builder import HUB_FILENAME, MANIFEST_WINDOW, REVIEW_DIRECTORY, SCHEMA_VERSION

CONFIG_FILENAME = "configuration_used.txt"
COLLATED_FILENAME = "analysis_output.xlsx"
MANIFEST_PATTERN = re.compile(
    r'<script type="application/json" id="octolyzer-manifest">([\s\S]*?)</script>'
)


@dataclass(frozen=True)
class PreviousRun:
    output_directory: Path
    config: Config
    scan_count: int
    review_count: int
    stale_review_count: int
    has_hub: bool
    warnings: tuple[str, ...] = ()

    @property
    def analysis_directory(self) -> Path | None:
        value = self.config.analysis_directory.strip()
        return Path(value).expanduser() if value else None

    @property
    def needs_review_build(self) -> bool:
        return not self.has_hub or self.review_count < self.scan_count or self.stale_review_count > 0


def _result_stems(output_directory: Path) -> list[str]:
    stems: list[str] = []
    for child in output_directory.iterdir():
        if not child.is_dir() or child.name in {
            REVIEW_DIRECTORY,
            "oct_segmentations",
            "slo_segmentations",
            "removed_annotations",
        }:
            continue
        workbook = child / f"{child.name}_output.xlsx"
        if workbook.is_file():
            stems.append(child.name)
    return stems


def _review_status(output_directory: Path) -> tuple[int, int]:
    review_directory = output_directory / REVIEW_DIRECTORY
    if not review_directory.is_dir():
        return 0, 0
    valid = stale = 0
    for html_file in review_directory.glob("*.html"):
        try:
            head = html_file.read_bytes()[:MANIFEST_WINDOW].decode("utf-8", errors="replace")
            match = MANIFEST_PATTERN.search(head)
            if not match:
                continue
            manifest = json.loads(match.group(1))
            valid += 1
            if int(manifest.get("schema") or 0) < SCHEMA_VERSION:
                stale += 1
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return valid, stale


def inspect_previous_run(output_directory: str | Path) -> PreviousRun:
    """Validate and describe an existing OCTolyzer output folder."""
    output = Path(output_directory).expanduser().resolve()
    if not output.is_dir():
        raise ConfigError(f"Output folder does not exist: {output}")

    config_path = output / CONFIG_FILENAME
    collated_path = output / COLLATED_FILENAME
    result_stems = _result_stems(output)
    if not config_path.is_file() and not collated_path.is_file() and not result_stems:
        raise ConfigError(
            f"{output} is not an OCTolyzer output folder. It must contain "
            f"{CONFIG_FILENAME}, {COLLATED_FILENAME}, or per-scan result folders."
        )

    raw = parse_config(config_path) if config_path.is_file() else parse_config(
        Path(__file__).resolve().parents[1] / "config.txt"
    )
    raw["output_directory"] = str(output)
    config = validate_config(
        raw,
        check_analysis_directory=False,
        require_directories=False,
    )
    review_count, stale_review_count = _review_status(output)

    warnings = list(config.warnings)
    if not result_stems:
        warnings.append("No per-scan result workbooks were found in this output folder.")
    if not config_path.is_file():
        warnings.append(f"{CONFIG_FILENAME} is missing; default settings were restored.")
    if config.analysis_directory and not Path(config.analysis_directory).is_dir():
        warnings.append(
            f"The saved input folder is unavailable: {config.analysis_directory}"
        )

    return PreviousRun(
        output_directory=output,
        config=config,
        scan_count=len(result_stems),
        review_count=review_count,
        stale_review_count=stale_review_count,
        has_hub=(output / HUB_FILENAME).is_file(),
        warnings=tuple(warnings),
    )
