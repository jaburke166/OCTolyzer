import tempfile
import unittest
from pathlib import Path
from unittest import mock

from octolyzer import issues, sanitise


def _touch(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _scan_outputs(output: Path, stem: str) -> list[Path]:
    """Create the per-scan files OCTolyzer writes."""
    return [
        _touch(output / stem / f"{stem}_output.xlsx"),
        _touch(output / stem / "thickness_maps" / f"{stem}_ILM_BM_map.npy"),
        _touch(output / "oct_segmentations" / f"{stem}.png"),
        _touch(output / "slo_segmentations" / f"{stem}.png"),
        _touch(output / "review" / f"{stem}.html"),
    ]


class CleanOutputTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.input = root / "input"
        self.output = root / "output"
        self.input.mkdir()
        self.output.mkdir()
        issues.start_run(self.output)

    def tearDown(self):
        issues.end_run()
        self._tmp.cleanup()

    def vols(self, *stems):
        return [_touch(self.input / f"{stem}.vol") for stem in stems]

    def test_removed_scan_is_deleted_and_kept_scans_untouched(self):
        kept = _scan_outputs(self.output, "Ppole_10")
        removed = _scan_outputs(self.output, "Ppole_1")
        _touch(self.output / "analysis_output.xlsx")
        lines = sanitise.clean_output(self.vols("Ppole_10"), self.output)
        self.assertTrue(all(path.exists() for path in kept))
        self.assertFalse(any(path.exists() for path in removed))
        self.assertFalse((self.output / "Ppole_1").exists())
        self.assertTrue((self.output / "analysis_output.xlsx").exists())
        self.assertTrue(lines[0].startswith("[OUT-I510]"))
        self.assertIn("    - Ppole_1", lines)
        run = issues.end_run()
        self.assertEqual(run.issues[0].details, ["Ppole_1"])

    def test_manual_annotations_are_archived_and_restored(self):
        _scan_outputs(self.output, "Radial_1")
        annotation = _touch(self.output / "Radial_1" / "Radial_1_oct_annotation.nii.gz", "a")
        used = _touch(self.output / "Radial_1" / "Radial_1_slo_avod_used.nii.gz", "b")
        _touch(self.output / "removed_annotations" / "Radial_1" / annotation.name, "older")
        lines = sanitise.clean_output(self.vols("Other"), self.output)
        self.assertTrue(any(line.startswith("[OUT-I511]") for line in lines))
        archive = self.output / "removed_annotations" / "Radial_1"
        names = sorted(path.name for path in archive.iterdir())
        self.assertEqual(len(names), 3)  # older copy kept, new one renamed
        self.assertIn(used.name, names)
        self.assertEqual((archive / annotation.name).read_text(), "older")
        self.assertFalse((self.output / "Radial_1").exists())

        lines = sanitise.restore_annotations(self.vols("Other", "Radial_1"), self.output)
        self.assertTrue(lines[0].startswith("[OUT-I512]"))
        restored = sorted(path.name for path in (self.output / "Radial_1").iterdir())
        self.assertEqual(restored, names)
        self.assertFalse((self.output / "removed_annotations").exists())

    def test_unknown_and_reserved_folders_are_left_alone(self):
        notes = _touch(self.output / "my_notes" / "todo.txt")
        raw = _touch(self.output / "raw" / "raw_scan.vol")
        archived = _touch(self.output / "removed_annotations" / "Gone" / "Gone_oct.nii.gz")
        _touch(self.output / "oct_segmentations" / "readme.txt")
        self.assertEqual(sanitise.clean_output(self.vols("Kept"), self.output), [])
        self.assertTrue(notes.exists() and raw.exists() and archived.exists())
        self.assertTrue((self.output / "oct_segmentations" / "readme.txt").exists())

    def test_nothing_happens_without_input_files_or_when_disabled(self):
        removed = _scan_outputs(self.output, "Ppole_1")
        self.assertEqual(sanitise.clean_output([], self.output), [])
        self.assertEqual(sanitise.clean_output(self.vols("Kept"), self.output, enabled=False), [])
        self.assertTrue(all(path.exists() for path in removed))

    def test_a_failure_is_reported_and_the_rest_is_cleaned(self):
        _scan_outputs(self.output, "Locked")
        gone = _scan_outputs(self.output, "Gone")
        real_rmtree = sanitise.shutil.rmtree

        def rmtree(path, *args, **kwargs):
            if Path(path).name == "Locked":
                raise PermissionError("in use")
            return real_rmtree(path, *args, **kwargs)

        with mock.patch.object(sanitise.shutil, "rmtree", side_effect=rmtree):
            lines = sanitise.clean_output(self.vols("Kept"), self.output)
        self.assertTrue(any(line.startswith("[OUT-W513]") and "Locked" in line for line in lines))
        self.assertFalse(any(path.exists() for path in gone))
        self.assertTrue((self.output / "Locked").exists())
        removed = next(i for i in issues.end_run().issues if i.code == "OUT-I510")
        self.assertEqual(removed.details, ["Gone"])


if __name__ == "__main__":
    unittest.main()
