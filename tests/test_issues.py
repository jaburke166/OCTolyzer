import json
import re
import string
import tempfile
import unittest
from pathlib import Path

from octolyzer import issues

ROOT = Path(__file__).resolve().parents[1]


class RegistryTests(unittest.TestCase):
    def test_codes_are_well_formed_and_unique(self):
        codes = [code.code for code in issues._CATALOGUE]
        self.assertEqual(len(codes), len(set(codes)))
        for code in issues._CATALOGUE:
            match = issues.CODE_PATTERN.match(code.code)
            self.assertIsNotNone(match, code.code)
            self.assertIn(match.group("area"), issues.AREAS)
            if code.fatal:
                self.assertEqual(code.severity, "error", code.code)

    def test_every_code_used_in_the_pipeline_is_registered(self):
        pattern = re.compile(r"""report(?:_exception)?\(\s*["']([A-Z]+-[EWI]\d{3})["']""")
        used = set()
        for path in (ROOT / "octolyzer").rglob("*.py"):
            used.update(pattern.findall(path.read_text(encoding="utf-8")))
        self.assertTrue(used)
        self.assertEqual(sorted(used - set(issues.REGISTRY)), [])

    def test_templates_only_use_named_fields(self):
        for code in issues._CATALOGUE:
            for template in (code.title, code.hint, code.location):
                for _text, name, _spec, _conv in string.Formatter().parse(template):
                    if name is not None:
                        self.assertRegex(name, r"^[a-z_]+$", code.code)

    def test_reference_document_is_up_to_date(self):
        document = ROOT / "instructions" / "error_codes.md"
        self.assertEqual(document.read_text(encoding="utf-8"), issues.catalogue_markdown(),
                         "Run: python -m octolyzer.issues --markdown instructions/error_codes.md")


class ReportTests(unittest.TestCase):
    def tearDown(self):
        issues.end_run()

    def test_message_is_plain_language_with_code_and_location(self):
        with issues.scope("scan01.vol") as scope:
            line = issues.report("MAP-W401", bscan=34, layer="ILM_RNFL")
        self.assertTrue(line.startswith("[MAP-W401] B-scan 34: RNFL segmentation missing."))
        self.assertEqual(scope.issues[0].file, "scan01.vol")
        self.assertEqual(scope.issues[0].bscans, [34])
        self.assertEqual(scope.issues[0].severity, "warning")

    def test_slo_location_and_multiple_bscans(self):
        self.assertTrue(issues.report("SLO-W202").startswith("[SLO-W202] SLO: Fovea not found."))
        line = issues.report("LOAD-W012", bscans=[7, 3, 34], n_missing=3, n_scans=49)
        self.assertIn("B-scans 3, 7, 34: Inner retinal layer segmentation missing (3 of 49 B-scans)", line)

    def test_context_applies_only_to_bscan_issues(self):
        with issues.scope("scan01.vol") as scope:
            issues.set_context(bscan=5, layer="CHORupper_CHORlower")
            issues.report("OCT-W320", roi=3000)
            issues.report("SLO-W204", zones="")
            issues.clear_context("bscan", "layer")
            issues.report("OCT-W301")
        first, second, third = scope.issues
        self.assertEqual(first.location, "B-scan 5")
        self.assertIn("Choroid segmentation too short", first.message)
        self.assertEqual(second.location, "SLO")
        self.assertEqual(third.location, "OCT")

    def test_layer_names(self):
        self.assertEqual(issues.layer_name("ILM_RNFL"), "RNFL")
        self.assertEqual(issues.layer_name("ILM_BM"), "Retina")
        self.assertEqual(issues.layer_name("CHORupper_CHORlower"), "Choroid")
        self.assertEqual(issues.layer_name("GCL_RPE"), "GCL-RPE")
        self.assertEqual(issues.layer_name("custom"), "custom")

    def test_unknown_code_is_rejected(self):
        with self.assertRaises(ValueError):
            issues.report("OCT-W999")

    def test_missing_template_field_does_not_raise(self):
        self.assertIn("OCT-W302", issues.report("OCT-W302"))

    def test_scopes_are_isolated_and_repeats_are_kept_once(self):
        issues.start_run()
        with issues.scope("a.vol") as first:
            issues.report("SLO-W202")
            issues.report("SLO-W202")
            with issues.scope("a.vol") as nested:
                issues.report("OCT-W331")
        with issues.scope("b.vol") as second:
            issues.report("SLO-W201")
        self.assertIs(first, nested)
        self.assertEqual([i.code for i in first.issues], ["SLO-W202", "OCT-W331"])
        self.assertEqual([i.code for i in second.issues], ["SLO-W201"])
        run = issues.end_run()
        self.assertEqual(run.files, ["a.vol", "b.vol"])
        self.assertEqual(len(run.issues), 3)

    def test_exception_details_go_to_the_debug_log(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "scan01").mkdir()
            issues.start_run(output)
            with issues.scope("scan01.vol", output / "scan01") as scope:
                try:
                    {}["missing"]
                except KeyError as error:
                    line = issues.report_exception("OCT-E300", error)
            self.assertNotIn("Traceback", line)
            self.assertIn("[OCT-E300] File: OCT analysis failed.", line)
            self.assertIn("scan01_debug.log", line)
            debug = (output / "scan01" / "scan01_debug.log").read_text(encoding="utf-8")
            self.assertIn("Traceback", debug)
            self.assertIn("KeyError", debug)
            self.assertIn("Traceback", (output / "octolyzer_debug.log").read_text(encoding="utf-8"))
            self.assertEqual(scope.issues[0].detail, "KeyError: 'missing'")
            self.assertTrue(scope.issues[0].fatal)

    def test_summary_and_json(self):
        issues.start_run()
        with issues.scope("ok.vol"):
            issues.report("LOAD-I005")
        with issues.scope("warn.vol"):
            issues.report("SLO-W202")
        with issues.scope("bad.vol"):
            issues.report("LOAD-E003")
        run = issues.end_run()
        summary = issues.summarise(run.files, run.issues)
        self.assertEqual(summary["files"], {"ok.vol": "ok", "warn.vol": "warnings", "bad.vol": "failed"})
        lines = issues.summary_lines(run.files, run.issues)
        text = "\n".join(lines)
        self.assertIn("3 file(s): 1 OK, 1 with warnings, 1 failed.", text)
        self.assertIn("bad.vol (FAILED):", text)
        self.assertNotIn("LOAD-I005", text)
        with tempfile.TemporaryDirectory() as directory:
            path = issues.write_json(Path(directory) / "issues.json", run.issues, run.files)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["summary"]["counts"]["failed"], 1)
            self.assertEqual(len(payload["issues"]), 3)
            self.assertEqual(issues.read_json(path), payload)
        self.assertEqual(issues.read_json(Path("/nonexistent/issues.json"))["issues"], [])

    def test_utils_print_error_is_friendly(self):
        try:
            from octolyzer import utils
        except ImportError as error:  # pragma: no cover - optional heavy dependencies
            self.skipTest(str(error))
        try:
            raise RuntimeError("boom")
        except RuntimeError as error:
            log = utils.print_error(error, verbose=False)
        self.assertEqual(len(log), 1)
        self.assertTrue(log[0].startswith("[SYS-E900]"))


class MapGapTests(unittest.TestCase):
    def setUp(self):
        try:
            from octolyzer.measure.bscan.thickness_maps import grid
        except ImportError as error:  # pragma: no cover - optional heavy dependencies
            self.skipTest(str(error))
        self.grid = grid

    def test_gaps_are_combined_per_file_by_size_and_grid_edge(self):
        grid = self.grid
        with issues.scope("scan.vol") as scope:
            regions = {
                "ILM_RNFL": [(0.4, "8.1", True), (0.0, "8.2", True)],          # below threshold: silent
                "choroid": [(53.8, "5.8", True), (12.0, "5.7", False)],          # edge + small interior
                "choroid_vessel": [(72.2, "5.7", False), (2.0, "4.4", False)],   # large interior
                "ILM_BM": [(6.0, "central", False)],                             # central: always a warning
            }
            for layer, found in regions.items():
                issues.set_context(layer=layer)
                issues.accumulate("map_gaps", {"layer": issues.context_value("layer"),
                                               "grid": "square", "regions": found})
            lines = grid.report_map_gaps()
        codes = {issue.code: issue for issue in scope.issues}
        self.assertEqual(sorted(codes), ["MAP-I406", "MAP-I407", "MAP-W402"])
        large = codes["MAP-W402"]
        self.assertEqual(large.location, "Maps")
        self.assertIn("2 thickness map(s)", large.message)
        self.assertIn("worst: Choroid vessel, square grid 5.7 72.2%", large.message)
        self.assertEqual(large.details, ["Choroid vessel, square grid: 5.7 72.2%",
                                         "Retina, square grid: central 6%"])
        self.assertEqual(codes["MAP-I407"].details, ["Choroid, square grid: 5.7 12%"])
        self.assertEqual(codes["MAP-I406"].details, ["Choroid, square grid: 5.8 53.8%"])
        self.assertIn("    - Choroid vessel, square grid: 5.7 72.2%", lines)
        self.assertEqual(grid.report_map_gaps(), [])

    def test_square_edge_cells(self):
        edges = self.grid._square_edge_cells(["1.1", "1.4", "4.4", "8.5", "5.8", "5.7"], {"N_grid": 8})
        self.assertEqual(edges, {"1.1", "1.4", "8.5", "5.8"})


class CollateIssuesTests(unittest.TestCase):
    def test_issues_dataframe_lists_errors_first(self):
        try:
            from octolyzer import collate_data
        except ImportError as error:  # pragma: no cover
            self.skipTest(str(error))
        warning = issues.make_issue("MAP-W401", bscan=34, layer="ILM_RNFL", file="a.vol").to_dict()
        error = issues.make_issue("LOAD-E003", file="b.vol").to_dict()
        frame = collate_data.issues_dataframe({"a.vol": {"issues": [warning]}, "b.vol": {"issues": [error]},
                                               "c.vol": {}})
        self.assertEqual(list(frame.columns), collate_data.ISSUE_COLUMNS)
        self.assertEqual(list(frame["Code"]), ["LOAD-E003", "MAP-W401"])
        self.assertEqual(frame.loc[1, "B-scans"], "34")
        self.assertEqual(frame.loc[1, "Layer"], "RNFL")
        combined = issues.make_issue("MAP-W402", file="a.vol", n_maps=2, worst="x",
                                     details=["Retina, ETDRS grid: central 6%", "Choroid, ETDRS grid: outer nasal 30%"])
        frame = collate_data.issues_dataframe({"a.vol": {"issues": [combined.to_dict()]}})
        self.assertEqual(list(frame["Details"]), combined.details)
        self.assertTrue(collate_data.issues_dataframe({}).empty)


if __name__ == "__main__":
    unittest.main()
