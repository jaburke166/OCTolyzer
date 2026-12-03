"""Read, write, and track interactive segmentation corrections per scan.

Corrections live under ``<output_dir>/<scan>/corrections/``:

- ``corrections.json``: point overrides (``slo_fovea``, ``oct_fovea``),
  per-slice choroid boundary curves (``choroid_boundaries``), and audit
  timestamps (``updated_at``, ``applied_at``, ``reviewer``).
- ``slo_binary.png``: lossless 8-bit binary vessel mask (0 or 255).
- ``slo_avod.png``: lossless 8-bit artery/vein/optic-disc mask
  (0 = background, 127 = vein, 191 = artery, 255 = optic disc).

Legacy ITK-Snap ``*.nii.gz`` files remain supported alongside this format.
"""

from __future__ import annotations

import base64
import datetime
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

CORRECTIONS_DIR = "corrections"
MANIFEST_FILENAME = "corrections.json"
SLO_BINARY_FILENAME = "slo_binary.png"
SLO_AVOD_FILENAME = "slo_avod.png"
OCT_VESSEL_DIRNAME = "choroid_vessels"
BASELINE_FILENAME = "baseline_choroid.npz"
BASELINE_METADATA_FILENAME = "baseline_choroid.json"
SCHEMA_VERSION = 1

AVOD_ARTERY = 191
AVOD_VEIN = 127
AVOD_DISC = 255


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def corrections_dir(scan_dir: str | Path) -> Path:
    return Path(scan_dir) / CORRECTIONS_DIR


def manifest_path(scan_dir: str | Path) -> Path:
    return corrections_dir(scan_dir) / MANIFEST_FILENAME


def slo_binary_path(scan_dir: str | Path) -> Path:
    return corrections_dir(scan_dir) / SLO_BINARY_FILENAME


def slo_avod_path(scan_dir: str | Path) -> Path:
    return corrections_dir(scan_dir) / SLO_AVOD_FILENAME


def baseline_choroid_path(scan_dir: str | Path) -> Path:
    return corrections_dir(scan_dir) / BASELINE_FILENAME


def baseline_choroid_metadata_path(scan_dir: str | Path) -> Path:
    return corrections_dir(scan_dir) / BASELINE_METADATA_FILENAME


def oct_vessels_directory(scan_dir: str | Path) -> Path:
    return corrections_dir(scan_dir) / OCT_VESSEL_DIRNAME


def ensure_choroid_baseline(
    scan_dir: str | Path,
    boundary_arrays: dict[str, Any],
    *,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    scale_z: float = 0.0,
) -> bool:
    """Freeze the first automatic choroid segmentation, if one is available."""
    path = baseline_choroid_path(scan_dir)
    if path.is_file():
        return False
    upper = np.asarray(boundary_arrays.get("CHORupper") or [], dtype=np.float64)
    lower = np.asarray(boundary_arrays.get("CHORlower") or [], dtype=np.float64)
    if upper.ndim != 2 or lower.ndim != 2 or upper.shape != lower.shape:
        return False
    if not np.any(np.isfinite(upper)) or not np.any(np.isfinite(lower)):
        return False
    folder = corrections_dir(scan_dir)
    folder.mkdir(parents=True, exist_ok=True)
    current = read_manifest(scan_dir)
    np.savez_compressed(path, CHORupper=upper, CHORlower=lower)
    baseline_choroid_metadata_path(scan_dir).write_text(
        json.dumps(
            {
                "schema": SCHEMA_VERSION,
                "created_at": _utc_now(),
                "scale_x_um": float(scale_x),
                "scale_y_um": float(scale_y),
                "scale_z_um": float(scale_z),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return True


def load_choroid_baseline(scan_dir: str | Path) -> dict[str, np.ndarray] | None:
    path = baseline_choroid_path(scan_dir)
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            upper = np.asarray(archive["CHORupper"], dtype=np.float64)
            lower = np.asarray(archive["CHORlower"], dtype=np.float64)
    except (OSError, KeyError, ValueError):
        return None
    if upper.ndim != 2 or lower.shape != upper.shape:
        return None
    return {"CHORupper": upper, "CHORlower": lower}


def _baseline_scale(scan_dir: str | Path) -> tuple[float, float, float]:
    metadata_path = baseline_choroid_metadata_path(scan_dir)
    if metadata_path.is_file():
        try:
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
            return (
                float(data.get("scale_x_um") or 1.0),
                float(data.get("scale_y_um") or 1.0),
                float(data.get("scale_z_um") or 0.0),
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return 1.0, 1.0, 0.0


def choroid_edit_metrics(scan_dir: str | Path) -> dict[str, Any]:
    """Compare latest curves against the immutable first automatic segmentation."""
    manifest = read_manifest(scan_dir)
    edited = _sanitize_choroid_boundaries(manifest.get("choroid_boundaries"))
    baseline = load_choroid_baseline(scan_dir)
    total_bscans = (
        int(next(iter(baseline.values())).shape[0])
        if baseline
        else int(manifest.get("choroid_total_bscans") or 0)
    )
    summary: dict[str, Any] = {
        "available": baseline is not None,
        "relative_thickness_change_pct": None,
        "net_area_change_pct": None,
        "latest_region_area_mm2": None,
        "region_iou": None,
        "dice_coefficient": None,
        "latest_choroid_volume_mm3": None,
        "edited_bscans": len(edited),
        "total_bscans": total_bscans,
    }
    if baseline is None:
        return summary

    original_upper = baseline["CHORupper"].copy()
    original_lower = baseline["CHORlower"].copy()
    latest_upper = original_upper.copy()
    latest_lower = original_lower.copy()
    for slice_index, layers in edited.items():
        index = int(slice_index)
        if 0 <= index < latest_upper.shape[0]:
            if "CHORupper" in layers:
                latest_upper[index, : len(layers["CHORupper"])] = layers["CHORupper"]
            if "CHORlower" in layers:
                latest_lower[index, : len(layers["CHORlower"])] = layers["CHORlower"]

    scale_x, scale_y, scale_z = _baseline_scale(scan_dir)
    pixel_area_um2 = max(scale_x, 1e-12) * max(scale_y, 1e-12)
    original_thickness = original_lower - original_upper
    latest_thickness = latest_lower - latest_upper
    valid_original = np.isfinite(original_thickness) & (original_thickness > 0)
    valid_latest = np.isfinite(latest_thickness) & (latest_thickness > 0)
    valid_both = valid_original & valid_latest
    if not np.any(valid_both):
        return summary

    original_area_px = float(original_thickness[valid_both].sum())
    latest_area_px = float(latest_thickness[valid_both].sum())
    intersection_px = float(
        np.maximum(
            0.0,
            np.minimum(original_lower[valid_both], latest_lower[valid_both])
            - np.maximum(original_upper[valid_both], latest_upper[valid_both]),
        ).sum()
    )
    union_px = original_area_px + latest_area_px - intersection_px
    latest_slice_areas_mm2 = []
    for row in latest_thickness:
        valid = np.isfinite(row) & (row > 0)
        latest_slice_areas_mm2.append(float(row[valid].sum() * pixel_area_um2 / 1_000_000.0))

    summary.update(
        {
            "relative_thickness_change_pct": (
                float(
                    np.mean(
                        (latest_thickness[valid_both] / original_thickness[valid_both] - 1.0)
                        * 100.0
                    )
                )
                if original_area_px > 0
                else None
            ),
            "net_area_change_pct": (
                ((latest_area_px - original_area_px) / original_area_px) * 100.0
                if original_area_px > 0
                else None
            ),
            "latest_region_area_mm2": (
                float(np.mean(latest_slice_areas_mm2))
                if latest_slice_areas_mm2
                else None
            ),
            "region_iou": float(intersection_px / union_px) if union_px > 0 else None,
            "dice_coefficient": (
                float(2.0 * intersection_px / (original_area_px + latest_area_px))
                if original_area_px + latest_area_px > 0
                else None
            ),
            "latest_choroid_volume_mm3": (
                float(np.trapezoid(latest_slice_areas_mm2) * scale_z / 1000.0)
                if len(latest_slice_areas_mm2) > 1 and scale_z > 0
                else None
            ),
        }
    )
    return summary


def legacy_nifti_annotations(scan_dir: str | Path, fname: str) -> list[Path]:
    """Return un-used legacy ITK-Snap ``.nii.gz`` annotation paths for a scan."""
    folder = Path(scan_dir)
    if not folder.is_dir():
        return []
    slo = set(folder.glob(f"{fname}*slo*.nii.gz")) - set(folder.glob(f"{fname}*slo*_used.nii.gz"))
    oct_ = set(folder.glob(f"{fname}*oct*.nii.gz")) - set(folder.glob(f"{fname}*oct*_used.nii.gz"))
    return sorted(oct_ | slo)


def read_manifest(scan_dir: str | Path) -> dict[str, Any]:
    path = manifest_path(scan_dir)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def has_any_corrections(scan_dir: str | Path) -> bool:
    """Return True if the scan has any saved interactive corrections."""
    data = read_manifest(scan_dir)
    if any(
        data.get(key) is not None
        for key in ("slo_fovea", "oct_fovea", "choroid_boundaries")
    ):
        if data.get("choroid_boundaries") == {}:
            pass
        else:
            return True
    if data.get("slo_fovea") is not None or data.get("oct_fovea") is not None:
        return True
    if isinstance(data.get("choroid_boundaries"), dict) and len(data["choroid_boundaries"]) > 0:
        return True
    return (
        slo_binary_path(scan_dir).is_file()
        or slo_avod_path(scan_dir).is_file()
        or (
            oct_vessels_directory(scan_dir).is_dir()
            and any(oct_vessels_directory(scan_dir).glob("*.png"))
        )
    )


def has_pending_corrections(scan_dir: str | Path, fname: str | None = None) -> bool:
    """Return True if interactive corrections or legacy NIfTI files need recomputation."""
    if fname is not None and legacy_nifti_annotations(scan_dir, fname):
        return True
    if not has_any_corrections(scan_dir):
        return False
    data = read_manifest(scan_dir)
    updated_at = data.get("updated_at")
    applied_at = data.get("applied_at")
    if not updated_at:
        return True
    return applied_at != updated_at


def pending_correction_kinds(scan_dir: str | Path) -> dict[str, bool]:
    """Summarize which interactive correction kinds exist for a scan."""
    data = read_manifest(scan_dir)
    choroid = data.get("choroid_boundaries")
    return {
        "slo_fovea": _valid_point(data.get("slo_fovea")),
        "slo_binary": slo_binary_path(scan_dir).is_file(),
        "slo_avod": slo_avod_path(scan_dir).is_file(),
        "oct_fovea": _valid_point(data.get("oct_fovea")),
        "choroid_boundaries": isinstance(choroid, dict) and len(choroid) > 0,
        "oct_vessels": bool(
            oct_vessels_directory(scan_dir).is_dir()
            and any(oct_vessels_directory(scan_dir).glob("*.png"))
        ),
    }


def _valid_point(value: Any) -> bool:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return False
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(x) and np.isfinite(y))


def _decode_png_base64(data_uri_or_b64: str) -> np.ndarray:
    text = data_uri_or_b64.strip()
    if "," in text and text.startswith("data:"):
        text = text.split(",", 1)[1]
    raw = base64.b64decode(text)
    with Image.open(io.BytesIO(raw)) as image:
        return np.array(image.convert("L"), dtype=np.uint8)


def _encode_png_base64(path: Path) -> str | None:
    if not path.is_file():
        return None
    raw = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _normalize_binary_array(arr: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(arr) > 127, 255, 0).astype(np.uint8)


def _normalize_avod_array(arr: np.ndarray) -> np.ndarray:
    """Snap grayscale values to the canonical AVOD levels (0, 127, 191, 255)."""
    raw = np.asarray(arr, dtype=np.int16)
    out = np.zeros(raw.shape, dtype=np.uint8)
    out[raw >= 64] = AVOD_VEIN
    out[raw >= 160] = AVOD_ARTERY
    out[raw >= 224] = AVOD_DISC
    return out


def _sanitize_choroid_boundaries(boundaries: Any) -> dict[str, dict[str, list[float | None]]]:
    if not isinstance(boundaries, dict):
        return {}
    cleaned: dict[str, dict[str, list[float | None]]] = {}
    for slice_key, layers in boundaries.items():
        try:
            slice_idx = str(int(slice_key))
        except (TypeError, ValueError):
            continue
        if not isinstance(layers, dict):
            continue
        entry: dict[str, list[float | None]] = {}
        for layer_name in ("CHORupper", "CHORlower"):
            values = layers.get(layer_name)
            if isinstance(values, list) and len(values) > 0:
                entry[layer_name] = [
                    None if v is None or not np.isfinite(float(v)) else round(float(v), 2)
                    for v in values
                ]
        if entry:
            cleaned[slice_idx] = entry
    return cleaned


def load_corrections(
    scan_dir: str | Path,
    *,
    include_masks: bool = False,
    include_baseline: bool = False,
) -> dict[str, Any]:
    """Load saved corrections for a scan (suitable for JSON API responses)."""
    data = read_manifest(scan_dir)
    result: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "updated_at": data.get("updated_at"),
        "applied_at": data.get("applied_at"),
        "reviewer": data.get("reviewer") or "",
        "slo_fovea": data.get("slo_fovea") if _valid_point(data.get("slo_fovea")) else None,
        "oct_fovea": data.get("oct_fovea") if _valid_point(data.get("oct_fovea")) else None,
        "oct_fovea_slice": data.get("oct_fovea_slice"),
        "choroid_boundaries": _sanitize_choroid_boundaries(data.get("choroid_boundaries")),
        "has_slo_binary": slo_binary_path(scan_dir).is_file(),
        "has_slo_avod": slo_avod_path(scan_dir).is_file(),
        "oct_vessel_slices": [
            int(path.stem)
            for path in sorted(oct_vessels_directory(scan_dir).glob("*.png"))
            if path.stem.isdigit()
        ],
        "choroid_metrics": choroid_edit_metrics(scan_dir),
    }
    if include_masks:
        result["slo_binary_png"] = _encode_png_base64(slo_binary_path(scan_dir))
        result["slo_avod_png"] = _encode_png_base64(slo_avod_path(scan_dir))
        result["oct_vessel_pngs"] = {
            str(int(path.stem)): _encode_png_base64(path)
            for path in sorted(oct_vessels_directory(scan_dir).glob("*.png"))
            if path.stem.isdigit()
        }
    if include_baseline:
        baseline = load_choroid_baseline(scan_dir)
        result["choroid_baseline"] = (
            {key: values.tolist() for key, values in baseline.items()}
            if baseline is not None
            else None
        )
    return result


def save_corrections(scan_dir: str | Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Save or update interactive corrections for a scan and mark them pending."""
    folder = corrections_dir(scan_dir)
    folder.mkdir(parents=True, exist_ok=True)
    current = read_manifest(scan_dir)

    if isinstance(payload.get("choroid_baseline"), dict):
        scale = payload.get("choroid_scale") or [1.0, 1.0, 0.0]
        if len(scale) == 3:
            ensure_choroid_baseline(
                scan_dir,
                payload["choroid_baseline"],
                scale_x=float(scale[0]),
                scale_y=float(scale[1]),
                scale_z=float(scale[2]),
            )
    if payload.get("choroid_total_bscans") is not None:
        current["choroid_total_bscans"] = int(payload["choroid_total_bscans"])

    reset = payload.get("reset")
    if reset == "all":
        current = {}
        for mask_file in (slo_binary_path(scan_dir), slo_avod_path(scan_dir)):
            if mask_file.is_file():
                mask_file.unlink()
    elif isinstance(reset, list):
        for key in reset:
            if key in ("slo_fovea", "oct_fovea", "oct_fovea_slice", "choroid_boundaries"):
                current.pop(key, None)
            elif key == "slo_binary" and slo_binary_path(scan_dir).is_file():
                slo_binary_path(scan_dir).unlink()
            elif key == "slo_avod" and slo_avod_path(scan_dir).is_file():
                slo_avod_path(scan_dir).unlink()
            elif key == "oct_vessels" and oct_vessels_directory(scan_dir).is_dir():
                for path in oct_vessels_directory(scan_dir).glob("*.png"):
                    path.unlink()

    if "slo_fovea" in payload:
        val = payload["slo_fovea"]
        if val is None:
            current.pop("slo_fovea", None)
        elif _valid_point(val):
            current["slo_fovea"] = [round(float(val[0]), 2), round(float(val[1]), 2)]

    if "oct_fovea" in payload:
        val = payload["oct_fovea"]
        if val is None:
            current.pop("oct_fovea", None)
            current.pop("oct_fovea_slice", None)
        elif _valid_point(val):
            current["oct_fovea"] = [round(float(val[0]), 2), round(float(val[1]), 2)]
            if "oct_fovea_slice" in payload and payload["oct_fovea_slice"] is not None:
                current["oct_fovea_slice"] = int(payload["oct_fovea_slice"])

    if "choroid_boundaries" in payload:
        val = payload["choroid_boundaries"]
        if val is None:
            current.pop("choroid_boundaries", None)
        else:
            existing = _sanitize_choroid_boundaries(current.get("choroid_boundaries"))
            incoming = _sanitize_choroid_boundaries(val)
            existing.update(incoming)
            if existing:
                current["choroid_boundaries"] = existing
            else:
                current.pop("choroid_boundaries", None)

    if "slo_binary_png" in payload:
        val = payload["slo_binary_png"]
        if val is None:
            if slo_binary_path(scan_dir).is_file():
                slo_binary_path(scan_dir).unlink()
        elif isinstance(val, str) and val:
            arr = _normalize_binary_array(_decode_png_base64(val))
            Image.fromarray(arr, mode="L").save(slo_binary_path(scan_dir))
    elif "slo_binary_array" in payload and payload["slo_binary_array"] is not None:
        arr = _normalize_binary_array(payload["slo_binary_array"])
        Image.fromarray(arr, mode="L").save(slo_binary_path(scan_dir))

    if "slo_avod_png" in payload:
        val = payload["slo_avod_png"]
        if val is None:
            if slo_avod_path(scan_dir).is_file():
                slo_avod_path(scan_dir).unlink()
        elif isinstance(val, str) and val:
            arr = _normalize_avod_array(_decode_png_base64(val))
            Image.fromarray(arr, mode="L").save(slo_avod_path(scan_dir))
    elif "slo_avod_array" in payload and payload["slo_avod_array"] is not None:
        arr = _normalize_avod_array(payload["slo_avod_array"])
        Image.fromarray(arr, mode="L").save(slo_avod_path(scan_dir))

    if "oct_vessel_pngs" in payload:
        directory = oct_vessels_directory(scan_dir)
        directory.mkdir(parents=True, exist_ok=True)
        pngs = payload["oct_vessel_pngs"] or {}
        if isinstance(pngs, dict):
            for slice_key, data_uri in pngs.items():
                try:
                    slice_index = int(slice_key)
                except (TypeError, ValueError):
                    continue
                target = directory / f"{slice_index:03d}.png"
                if data_uri is None:
                    if target.is_file():
                        target.unlink()
                elif isinstance(data_uri, str) and data_uri:
                    arr = _normalize_binary_array(_decode_png_base64(data_uri))
                    Image.fromarray(arr, mode="L").save(target)

    if payload.get("reviewer") is not None:
        current["reviewer"] = str(payload["reviewer"])

    current["version"] = SCHEMA_VERSION
    current["updated_at"] = _utc_now()
    current["applied_at"] = None

    manifest_path(scan_dir).write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    return load_corrections(scan_dir)


def mark_corrections_applied(scan_dir: str | Path) -> None:
    """Mark saved interactive corrections as applied to the scan's outputs."""
    path = manifest_path(scan_dir)
    if not path.is_file():
        return
    data = read_manifest(scan_dir)
    if not data:
        return
    data["applied_at"] = data.get("updated_at") or _utc_now()
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_slo_binary_mask(scan_dir: str | Path) -> np.ndarray:
    """Load saved binary vessel correction as float array in {0.0, 1.0}."""
    with Image.open(slo_binary_path(scan_dir)) as image:
        arr = np.array(image.convert("L"), dtype=np.float32)
    return (arr > 127).astype(np.float32)


def load_oct_vessel_masks(scan_dir: str | Path) -> dict[int, np.ndarray]:
    """Load per-slice corrected B-scan choroid vessel masks."""
    masks = {}
    for path in sorted(oct_vessels_directory(scan_dir).glob("*.png")):
        if not path.stem.isdigit():
            continue
        with Image.open(path) as image:
            arr = np.array(image.convert("L"), dtype=np.float32)
        masks[int(path.stem)] = (arr > 127).astype(np.float32)
    return masks


def load_slo_avod_channels(scan_dir: str | Path) -> np.ndarray:
    """Load saved AVOD correction as 4-channel (H, W, 4) array: [artery, disc, vein, any]."""
    with Image.open(slo_avod_path(scan_dir)) as image:
        avod = _normalize_avod_array(np.array(image.convert("L"), dtype=np.uint8))
    return np.concatenate(
        [
            (avod[..., np.newaxis] == AVOD_ARTERY),
            (avod[..., np.newaxis] == AVOD_DISC),
            (avod[..., np.newaxis] == AVOD_VEIN),
            (avod[..., np.newaxis] > 0),
        ],
        axis=-1,
    )


def point_to_fovea_mask(point: tuple[float, float] | list[float], shape: tuple[int, int], radius: int = 8) -> np.ndarray:
    """Render a circular binary mask centred at (x, y) for pipeline/file compatibility."""
    h, w = int(shape[0]), int(shape[1])
    mask = np.zeros((h, w), dtype=np.float32)
    cx, cy = float(point[0]), float(point[1])
    yy, xx = np.ogrid[:h, :w]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    mask[dist2 <= radius ** 2] = 1.0
    if mask.sum() == 0:
        ix = int(np.clip(round(cx), 0, w - 1))
        iy = int(np.clip(round(cy), 0, h - 1))
        mask[iy, ix] = 1.0
    return mask


def traces_to_region_mask(
    upper_y: np.ndarray | list[float | None],
    lower_y: np.ndarray | list[float | None],
    img_shape: tuple[int, int],
) -> np.ndarray:
    """Build a binary choroid region mask from per-column upper and lower y-coordinates."""
    h, w = int(img_shape[0]), int(img_shape[1])
    mask = np.zeros((h, w), dtype=np.float32)
    upper = np.array([np.nan if v is None else float(v) for v in upper_y], dtype=np.float64)
    lower = np.array([np.nan if v is None else float(v) for v in lower_y], dtype=np.float64)
    cols = min(w, len(upper), len(lower))
    for x in range(cols):
        y0, y1 = upper[x], lower[x]
        if not (np.isfinite(y0) and np.isfinite(y1)):
            continue
        top = int(np.clip(round(min(y0, y1)), 0, h - 1))
        bot = int(np.clip(round(max(y0, y1)), 0, h - 1))
        if bot >= top:
            mask[top : bot + 1, x] = 1.0
    return mask
