import json
import tempfile
import unittest
from pathlib import Path

from gui.previous_run import inspect_previous_run
from octolyzer.review import builder
from octolyzer.config_loader import parse_config


class PreviousRunTests(unittest.TestCase):
    def _output(self, root: Path) -> Path:
        output = root / "output"
        scan = output / "scan_a"
        scan.mkdir(parents=True)
        (scan / "scan_a_output.xlsx").write_bytes(b"xlsx")
        (output / "analysis_output.xlsx").write_bytes(b"xlsx")
        source = parse_config(Path("config.txt"))
        source["analysis_directory"] = str(root / "input")
        source["output_directory"] = str(output)
        (output / "configuration_used.txt").write_text(
            "".join(f"{key}: {value}\n" for key, value in source.items()),
            encoding="utf-8",
        )
        return output

    def test_inspect_restores_saved_config_and_selected_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = self._output(Path(tmp))
            run = inspect_previous_run(output)
            self.assertEqual(run.output_directory, output.resolve())
            self.assertEqual(run.scan_count, 1)
            self.assertEqual(run.config.output_directory, str(output.resolve()))
            self.assertTrue(run.needs_review_build)

    def test_inspect_detects_hub_and_review_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = self._output(Path(tmp))
            review = output / "review"
            review.mkdir()
            manifest = {
                "schema": builder.SCHEMA_VERSION,
                "filename": "scan_a",
            }
            (review / "scan_a.html").write_text(
                '<script type="application/json" id="octolyzer-manifest">'
                + json.dumps(manifest)
                + "</script>",
                encoding="utf-8",
            )
            builder.write_hub(output)

            run = inspect_previous_run(output)
            self.assertTrue(run.has_hub)
            self.assertEqual(run.review_count, 1)
            self.assertFalse(run.needs_review_build)

    def test_old_schema_marks_review_for_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = self._output(Path(tmp))
            review = output / "review"
            review.mkdir()
            manifest = {"schema": builder.SCHEMA_VERSION - 1, "filename": "scan_a"}
            (review / "scan_a.html").write_text(
                '<script type="application/json" id="octolyzer-manifest">'
                + json.dumps(manifest)
                + "</script>",
                encoding="utf-8",
            )
            builder.write_hub(output)

            run = inspect_previous_run(output)
            self.assertEqual(run.stale_review_count, 1)
            self.assertTrue(run.needs_review_build)


if __name__ == "__main__":
    unittest.main()
