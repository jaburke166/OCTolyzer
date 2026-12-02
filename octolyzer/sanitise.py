"""Remove results of scans that are no longer in the input folder.

Run before every batch so the output folder only describes the .vol files
currently being analysed. Collated outputs (``analysis_output.xlsx``,
``issues.json``, ``analysis_log.txt``) are rebuilt from the input folder by
``main.run`` anyway; this module handles the per-scan leftovers:

- ``<output>/<scan>/``                  result folder
- ``<output>/oct_segmentations/<scan>.png``
- ``<output>/slo_segmentations/<scan>.png``
- ``<output>/review/<scan>.html``

Everything is deleted permanently except manual annotation files
(``*.nii.gz``), which took effort to make: those are moved to
``<output>/removed_annotations/<scan>/`` and moved back automatically if the
scan returns to the input folder.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from octolyzer import issues

ARCHIVE_DIRECTORY = "removed_annotations"
REVIEW_DIRECTORY = "review"
COMPOSITE_DIRECTORIES = ("oct_segmentations", "slo_segmentations")
RESERVED = {ARCHIVE_DIRECTORY, REVIEW_DIRECTORY, *COMPOSITE_DIRECTORIES}
ANNOTATION_SUFFIX = ".nii.gz"
CORRECTIONS_DIRECTORY = "corrections"


def _stems(vol_paths) -> set[str]:
    return {Path(path).name.split(".")[0] for path in vol_paths}


def _is_result_folder(folder: Path) -> bool:
    """An OCTolyzer result folder holds files named ``<scan>_*`` and no raw scans.

    Folders with .vol files inside are never treated as results, so input data
    kept under the output folder is safe.
    """
    prefix = f"{folder.name}_"
    try:
        if any(folder.rglob("*.vol")):
            return False
        return any(child.name.startswith(prefix) for child in folder.iterdir())
    except OSError:
        return False


def find_stale(vol_paths, output_dir) -> dict[str, list[Path]]:
    """Map each scan no longer in the input to its leftover outputs (exact names only)."""
    output = Path(output_dir)
    keep = _stems(vol_paths)
    stale: dict[str, list[Path]] = {}

    def add(stem, path):
        if stem not in keep:
            stale.setdefault(stem, []).append(path)

    if not output.is_dir():
        return stale
    for child in sorted(output.iterdir()):
        if child.is_dir() and child.name not in RESERVED and _is_result_folder(child):
            add(child.name, child)
    for directory, suffix in ((REVIEW_DIRECTORY, ".html"),
                              *((name, ".png") for name in COMPOSITE_DIRECTORIES)):
        folder = output / directory
        if folder.is_dir():
            for child in sorted(folder.glob(f"*{suffix}")):
                if child.is_file():
                    add(child.name[:-len(suffix)], child)
    return stale


def _free_name(folder: Path, name: str) -> Path:
    target = folder / name
    if not target.exists():
        return target
    base = name[:-len(ANNOTATION_SUFFIX)] if name.endswith(ANNOTATION_SUFFIX) else Path(name).stem
    ext = name[len(base):]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = folder / f"{base}_{stamp}{ext}"
    counter = 1
    while target.exists():
        target = folder / f"{base}_{stamp}_{counter}{ext}"
        counter += 1
    return target


def _move_annotations(source: Path, target: Path) -> int:
    count = 0
    annotations = sorted(p for p in source.rglob(f"*{ANNOTATION_SUFFIX}") if p.is_file())
    if annotations:
        target.mkdir(parents=True, exist_ok=True)
    for path in annotations:
        shutil.move(str(path), str(_free_name(target, path.name)))
        count += 1

    corrections_src = source / CORRECTIONS_DIRECTORY
    if corrections_src.is_dir():
        corrections_dst = target / CORRECTIONS_DIRECTORY
        corrections_dst.mkdir(parents=True, exist_ok=True)
        for item in sorted(corrections_src.iterdir()):
            if item.is_file():
                shutil.move(str(item), str(_free_name(corrections_dst, item.name)))
                count += 1
        try:
            if not any(corrections_src.iterdir()):
                corrections_src.rmdir()
        except OSError:
            pass
    return count


def _remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def clean_output(vol_paths, output_dir, enabled=True) -> list[str]:
    """Delete results of scans no longer in the input; archive their annotations.

    Returns the user-facing log lines. Never raises: a file that cannot be
    removed is reported (OUT-W513) and the run continues.
    """
    if not enabled:
        return []
    if not vol_paths:
        # Never empty the output folder because the input folder looks empty
        return []
    output = Path(output_dir)
    lines: list[str] = []
    removed, archived = [], []
    for stem, paths in find_stale(vol_paths, output).items():
        failed = False
        for path in paths:
            try:
                if path.is_dir():
                    count = _move_annotations(path, output / ARCHIVE_DIRECTORY / stem)
                    if count:
                        archived.append(f"{stem}: {count} file(s)")
                _remove(path)
            except OSError as error:
                failed = True
                lines.append(issues.report("OUT-W513", path=os.path.relpath(path, output),
                                           detail=f"{type(error).__name__}: {error}"))
        if not failed:
            removed.append(stem)
    if removed:
        lines.append(issues.report("OUT-I510", n_scans=len(removed), details=removed))
        lines.extend(f"    - {stem}" for stem in removed)
    if archived:
        lines.append(issues.report("OUT-I511", n_scans=len(archived), details=archived))
        lines.extend(f"    - {entry}" for entry in archived)
    return lines


def restore_annotations(vol_paths, output_dir) -> list[str]:
    """Move archived annotations back for scans that are in the input again."""
    archive = Path(output_dir) / ARCHIVE_DIRECTORY
    if not archive.is_dir():
        return []
    lines: list[str] = []
    restored = []
    for stem in sorted(_stems(vol_paths)):
        source = archive / stem
        if not source.is_dir():
            continue
        try:
            count = _move_annotations(source, Path(output_dir) / stem)
            shutil.rmtree(source)
        except OSError as error:
            lines.append(issues.report("OUT-W513", path=os.path.relpath(source, output_dir),
                                       detail=f"{type(error).__name__}: {error}"))
            continue
        if count:
            restored.append(f"{stem}: {count} file(s)")
    try:
        if not any(archive.iterdir()):
            archive.rmdir()
    except OSError:
        pass
    if restored:
        lines.append(issues.report("OUT-I512", n_scans=len(restored), details=restored))
        lines.extend(f"    - {entry}" for entry in restored)
    return lines
