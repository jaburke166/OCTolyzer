"""Tests for interactive segmentation corrections, sanitise archiving, and ReviewServer."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from octolyzer import corrections, sanitise
from octolyzer.review.server import ReviewServer


def _png_data_uri(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="L").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class CorrectionsStoreTests(unittest.TestCase):
    def test_save_load_and_mark_applied_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan_dir = Path(tmp) / "Scan_1"
            scan_dir.mkdir()

            self.assertFalse(corrections.has_any_corrections(scan_dir))
            self.assertFalse(corrections.has_pending_corrections(scan_dir, "Scan_1"))

            binary = np.zeros((16, 16), dtype=np.uint8)
            binary[4:8, 4:8] = 255
            avod = np.zeros((16, 16), dtype=np.uint8)
            avod[2:5, 2:5] = corrections.AVOD_ARTERY
            avod[6:9, 6:9] = corrections.AVOD_VEIN
            avod[10:14, 10:14] = corrections.AVOD_DISC
            oct_vessel = np.zeros((16, 16), dtype=np.uint8)
            oct_vessel[1:6, 3:8] = 255

            saved = corrections.save_corrections(
                scan_dir,
                {
                    "reviewer": "BM",
                    "slo_fovea": [120.4, 240.6],
                    "oct_fovea": [384.0, 210.0],
                    "oct_fovea_slice": 0,
                    "choroid_boundaries": {
                        "0": {"CHORupper": [100.0, 101.0], "CHORlower": [150.0, 152.0]}
                    },
                    "slo_binary_png": _png_data_uri(binary),
                    "slo_avod_png": _png_data_uri(avod),
                    "oct_vessel_pngs": {"0": _png_data_uri(oct_vessel)},
                },
            )
            self.assertEqual(saved["slo_fovea"], [120.4, 240.6])
            self.assertEqual(saved["oct_fovea"], [384.0, 210.0])
            self.assertTrue(saved["has_slo_binary"])
            self.assertTrue(saved["has_slo_avod"])
            self.assertEqual(saved["oct_vessel_slices"], [0])
            self.assertTrue(corrections.has_pending_corrections(scan_dir, "Scan_1"))

            bin_loaded = corrections.load_slo_binary_mask(scan_dir)
            self.assertEqual(bin_loaded.shape, (16, 16))
            self.assertEqual(int(bin_loaded.sum()), 16)

            avod_channels = corrections.load_slo_avod_channels(scan_dir)
            self.assertEqual(avod_channels.shape, (16, 16, 4))
            self.assertEqual(int(avod_channels[..., 0].sum()), 9)   # artery
            self.assertEqual(int(avod_channels[..., 1].sum()), 16)  # disc
            self.assertEqual(int(avod_channels[..., 2].sum()), 9)   # vein
            loaded_oct_vessels = corrections.load_oct_vessel_masks(scan_dir)
            self.assertEqual(set(loaded_oct_vessels), {0})
            self.assertEqual(int(loaded_oct_vessels[0].sum()), 25)

            corrections.mark_corrections_applied(scan_dir)
            self.assertFalse(corrections.has_pending_corrections(scan_dir, "Scan_1"))

    def test_legacy_nifti_still_triggers_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan_dir = Path(tmp) / "Scan_1"
            scan_dir.mkdir()
            nifti = scan_dir / "Scan_1_slo_avod_map.nii.gz"
            nifti.write_bytes(b"fake")
            self.assertTrue(corrections.has_pending_corrections(scan_dir, "Scan_1"))
            nifti.rename(scan_dir / "Scan_1_slo_avod_map_used.nii.gz")
            self.assertFalse(corrections.has_pending_corrections(scan_dir, "Scan_1"))

    def test_traces_to_region_mask_builds_filled_band(self):
        mask = corrections.traces_to_region_mask([10, 10, 10, None], [15, 15, 15, None], (30, 4))
        self.assertEqual(mask.shape, (30, 4))
        self.assertTrue(np.all(mask[10:16, 0:3] == 1.0))
        self.assertEqual(float(mask[:, 3].sum()), 0.0)

    def test_choroid_metrics_always_compare_latest_to_frozen_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            scan_dir = Path(tmp) / "Scan_1"
            scan_dir.mkdir()
            baseline = {
                "CHORupper": [[10.0] * 4, [10.0] * 4],
                "CHORlower": [[20.0] * 4, [20.0] * 4],
            }
            corrections.ensure_choroid_baseline(
                scan_dir, baseline, scale_x=10.0, scale_y=10.0, scale_z=100.0
            )
            corrections.save_corrections(
                scan_dir,
                {
                    "choroid_total_bscans": 2,
                    "choroid_boundaries": {
                        "0": {"CHORupper": [10.0] * 4, "CHORlower": [15.0] * 4}
                    },
                },
            )
            first = corrections.choroid_edit_metrics(scan_dir)
            self.assertAlmostEqual(first["relative_thickness_change_pct"], -25.0, places=6)
            self.assertAlmostEqual(first["net_area_change_pct"], -25.0, places=6)
            self.assertAlmostEqual(first["dice_coefficient"], 6.0 / 7.0, places=6)
            self.assertAlmostEqual(first["region_iou"], 0.75, places=6)

            # A second edit must still be compared to the immutable baseline,
            # not to the first edited version.
            corrections.save_corrections(
                scan_dir,
                {
                    "choroid_boundaries": {
                        "0": {"CHORupper": [10.0] * 4, "CHORlower": [12.0] * 4}
                    }
                },
            )
            second = corrections.choroid_edit_metrics(scan_dir)
            self.assertAlmostEqual(second["relative_thickness_change_pct"], -40.0, places=6)
            self.assertEqual(second["edited_bscans"], 1)
            self.assertEqual(second["total_bscans"], 2)

    def test_sanitise_archives_and_restores_corrections_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            output_dir.mkdir()
            keep_vol = input_dir / "Keep.vol"
            keep_vol.touch()

            removed_scan = output_dir / "Removed"
            removed_scan.mkdir()
            (removed_scan / "Removed_output.xlsx").write_bytes(b"xlsx")
            corrections.save_corrections(removed_scan, {"slo_fovea": [10, 20]})

            sanitise.clean_output([keep_vol], output_dir)
            self.assertFalse(removed_scan.exists())
            archived = output_dir / sanitise.ARCHIVE_DIRECTORY / "Removed" / "corrections" / "corrections.json"
            self.assertTrue(archived.is_file())

            returned_vol = input_dir / "Removed.vol"
            returned_vol.touch()
            sanitise.restore_annotations([keep_vol, returned_vol], output_dir)
            restored = output_dir / "Removed" / "corrections" / "corrections.json"
            self.assertTrue(restored.is_file())


class ReviewServerTests(unittest.TestCase):
    def _build_dummy_output(self, root: Path) -> Path:
        output_dir = root / "output"
        (output_dir / "review").mkdir(parents=True)
        (output_dir / "Scan_1").mkdir()
        (output_dir / "review.html").write_text(
            "<!doctype html><html><head></head><body>hub</body></html>", encoding="utf-8"
        )
        manifest = json.dumps({"filename": "Scan_1", "scan_type": "H-line", "eye": "Right", "flags": []})
        (output_dir / "review" / "Scan_1.html").write_text(
            f'<!doctype html><html><head><script type="application/json" id="octolyzer-manifest">{manifest}</script></head><body>viewer</body></html>',
            encoding="utf-8",
        )
        input_dir = root / "input"
        input_dir.mkdir()
        (input_dir / "Scan_1.vol").write_bytes(b"vol")
        (output_dir / "configuration_used.txt").write_text(
            f"analysis_directory: {input_dir}\noutput_directory: {output_dir}\n",
            encoding="utf-8",
        )
        return output_dir

    def test_server_endpoints_and_token_enforcement(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = self._build_dummy_output(Path(tmp))
            server = ReviewServer(output_dir)
            url = server.start()
            try:
                with urllib.request.urlopen(url) as resp:
                    html = resp.read().decode("utf-8")
                    self.assertIn("window.__OCTOLYZER_SERVER__", html)

                with urllib.request.urlopen(f"{url}api/scans") as resp:
                    scans = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(scans["entries"]), 1)
                    self.assertEqual(scans["entries"][0]["filename"], "Scan_1")

                with urllib.request.urlopen(f"{url}api/status") as resp:
                    status = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "*")
                    self.assertEqual(status["output"], str(output_dir.resolve()))
                    self.assertTrue(status["hub"].endswith("/review.html"))

                bootstrap_url = (
                    f"{url}api/bootstrap.js?"
                    + urllib.parse.urlencode(
                        {
                            "hub": (output_dir / "review.html").as_uri(),
                            "callback": "__octolyzerBootstrap_1234_abcd",
                        }
                    )
                )
                with urllib.request.urlopen(bootstrap_url) as resp:
                    script = resp.read().decode("utf-8")
                    self.assertIn('window["__octolyzerBootstrap_1234_abcd"]', script)
                    self.assertIn('"ok": true', script)


                # Missing token must be rejected with 403
                bad_req = urllib.request.Request(
                    f"{url}api/qc",
                    data=b'{"csv":"Filename\\n"}',
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req)
                self.assertEqual(ctx.exception.code, 403)

                # Valid token writes qc_review.csv
                qc_req = urllib.request.Request(
                    f"{url}api/qc",
                    data=json.dumps({"csv": "Filename,verdict\r\nScan_1.vol,pass\r\n"}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-OCTolyzer-Token": server.token},
                    method="POST",
                )
                with urllib.request.urlopen(qc_req) as resp:
                    self.assertEqual(resp.status, 200)
                self.assertIn("Scan_1.vol,pass", (output_dir / "qc_review.csv").read_text(encoding="utf-8"))

                # Save corrections & recompute endpoint
                fake_main = unittest.mock.MagicMock(
                    recompute_scan=unittest.mock.MagicMock(return_value={"filename": "Scan_1"})
                )
                with patch.dict("sys.modules", {"octolyzer.main": fake_main}):
                    rec_req = urllib.request.Request(
                        f"{url}api/scans/Scan_1/recompute",
                        data=json.dumps({"corrections": {"slo_fovea": [50, 60]}}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-OCTolyzer-Token": server.token},
                        method="POST",
                    )
                    with urllib.request.urlopen(rec_req) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(payload["ok"])
                fake_main.recompute_scan.assert_called_once()
                self.assertEqual(corrections.load_corrections(output_dir / "Scan_1")["slo_fovea"], [50.0, 60.0])
                other_output = Path(tmp) / "other-output"
                (other_output / "review").mkdir(parents=True)
                (other_output / "review.html").write_text(
                    "<!doctype html><html><head></head><body>other</body></html>",
                    encoding="utf-8",
                )
                with urllib.request.urlopen(
                    f"{url}api/activate?"
                    + urllib.parse.urlencode({"hub": (other_output / "review.html").as_uri()})
                ) as resp:
                    switched = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(switched["ok"])
                    self.assertEqual(switched["output"], str(other_output.resolve()))
                with urllib.request.urlopen(f"{url}api/status") as resp:
                    switched_status = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(switched_status["output"], str(other_output.resolve()))
            finally:
                server.stop()


if __name__ == "__main__":
    unittest.main()
