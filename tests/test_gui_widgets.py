import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch

try:
    from PySide6.QtCore import QEvent, QEventLoop, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication, QCheckBox

    from gui.app import REVIEW_HUB_FILENAME, MainWindow, UiState
    from gui.config_editor import (ConfigEditor, ModernComboBox, ModernSpinBox,
                                   ToggleSwitch)
    from gui.environment import EnvironmentProbe
    from gui.map_selector import MapSelectionDialog, MapSelector
except ImportError:
    QApplication = None


@unittest.skipUnless(QApplication is not None, "PySide6 is required for widget tests")
class GuiWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def test_map_selector_preserves_order_and_selected_count(self):
        selector = MapSelector(["ILM_RPE", "RNFL_PR1", "GCL_RPE"])
        selector.set_selected_maps({"GCL_RPE", "ILM_RPE"})

        self.assertEqual(selector.selected_maps(), ("ILM_RPE", "GCL_RPE"))
        self.assertEqual(selector.select_button.text(), "Select maps (2)")

    def test_map_dialog_filters_and_selects_visible_maps(self):
        dialog = MapSelectionDialog(["ILM_RPE", "RNFL_PR1", "GCL_RPE"], set())
        self.assertEqual(dialog.minimumWidth(), 560)
        self.assertEqual(dialog.map_list.itemWidget(dialog.map_list.item(0)).minimumHeight(), 28)
        self.assertEqual(dialog.map_list.item(0).text(), "")
        dialog.search_edit.setText("ilm")
        dialog._set_visible_checked(True)

        self.assertTrue(dialog.map_list.item(0).isHidden() is False)
        self.assertTrue(dialog.map_list.item(1).isHidden())
        self.assertEqual(dialog.selected_maps(), ("ILM_RPE",))
        first_row = dialog.map_list.itemWidget(dialog.map_list.item(0))
        self.assertIsInstance(first_row.checkbox, QCheckBox)
        self.assertEqual(first_row.checkbox.text(), "ILM_RPE")
        first_row.mousePressEvent(
            QMouseEvent(
                QEvent.Type.MouseButtonPress,
                QPointF(2, 2),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        self.assertEqual(dialog.selected_maps(), ())
        self.assertIn("0 selected", dialog.count_label.text())
        dialog.reject()

    def test_map_dialog_selected_only_and_empty_filter_state(self):
        dialog = MapSelectionDialog(["ILM_RPE", "RNFL_PR1"], {"RNFL_PR1"})

        dialog.selected_only_checkbox.setChecked(True)
        self.assertTrue(dialog.map_list.item(0).isHidden())
        self.assertFalse(dialog.map_list.item(1).isHidden())
        self.assertIn("1 selected", dialog.count_label.text())

        dialog.search_edit.setText("GCL")
        self.assertEqual(dialog._list_layout.currentIndex(), 1)
        self.assertIn("No selected maps match", dialog.empty_label.text())
        dialog.reject()

    def test_boolean_settings_use_switches_and_requested_defaults(self):
        editor = ConfigEditor(Path("config.txt"))

        for key in ("robust_run", "analyse_all_maps"):
            self.assertIsInstance(editor.widgets[key], ToggleSwitch)
            self.assertEqual(editor.widgets[key].size().width(), 48)
            self.assertTrue(editor.widgets[key].isChecked())
            self.assertEqual(editor.values()[key], "1")
        self.assertIsInstance(editor.widgets["choroid_measure_type"], ModernComboBox)
        self.assertIsInstance(editor.widgets["linescan_roi_distance"], ModernSpinBox)
        self.assertEqual(editor.widgets["choroid_measure_type"].width(), 180)
        self.assertEqual(editor.widgets["linescan_roi_distance"].width(), 180)
        self.assertEqual(editor.widgets["choroid_measure_type"].currentText(), "perpendicular")
        editor.deleteLater()

    def test_review_files_are_always_enabled_without_gui_toggle(self):
        editor = ConfigEditor(Path("config.txt"))
        self.assertNotIn("save_review_html", editor.widgets)
        self.assertNotIn("save_review_html", editor.values())
        editor.deleteLater()

    def test_template_paths_are_empty_by_default(self):
        editor = ConfigEditor(Path("config.txt"))

        self.assertEqual(editor.values()["analysis_directory"], "")
        self.assertEqual(editor.values()["output_directory"], "")
        editor.deleteLater()

    def test_config_editor_uses_compact_map_control_and_inline_path_validation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            editor = ConfigEditor(Path("config.txt"))
            editor.widgets["analysis_directory"].line_edit.setText(temporary_directory)
            output_directory = str(Path(temporary_directory) / "new-output")
            editor.widgets["output_directory"].line_edit.setText(output_directory)
            editor.widgets["custom_maps"].set_selected_maps({"RNFL_PR1"})
            self.application.processEvents()

            self.assertIsInstance(editor.widgets["custom_maps"], MapSelector)
            self.assertEqual(editor.values()["custom_maps"], "RNFL_PR1")
            self.assertTrue(editor.widgets["analysis_directory"].line_edit.property("invalid") is False)
            self.assertTrue(editor.widgets["output_directory"].line_edit.property("invalid") is False)
            self.assertEqual(editor.path_status_labels["output_directory"].text(), "Will be created")
            self.assertTrue(editor.validation_label.property("valid"))
            editor.deleteLater()

    def test_main_window_discovery_is_async_and_run_checks_on_demand(self):
        window = MainWindow(Path.cwd())
        self.assertEqual(window.ui_state, UiState.DISCOVERING)
        self.assertFalse(window.run_button.isEnabled())

        loop = QEventLoop()
        if window.discovery_thread is not None:
            window.discovery_thread.finished.connect(loop.quit)
            loop.exec()
        self.application.processEvents()

        self.assertEqual(window.discovery_thread, None)
        self.assertGreater(len(window.candidates), 0)
        self.assertNotIn("|", window.environment_combo.currentText())
        # Input/output folders are blank by default, so the run button stays
        # disabled until the user fills in both paths.
        self.assertFalse(window.run_button.isEnabled())
        with tempfile.TemporaryDirectory() as temporary_directory:
            window.config_editor.widgets["analysis_directory"].line_edit.setText(temporary_directory)
            output_directory = str(Path(temporary_directory) / "output")
            window.config_editor.widgets["output_directory"].line_edit.setText(output_directory)
            self.application.processEvents()
            self.assertTrue(window.run_button.isEnabled())
        self.assertEqual(window.main_splitter.orientation(), Qt.Orientation.Horizontal)
        window.resize(1440, 760)
        window.show()
        self.application.processEvents()
        window._set_default_splitter_sizes()
        left_width, right_width = window.main_splitter.sizes()
        self.assertAlmostEqual(left_width / (left_width + right_width), 0.3, delta=0.02)
        self.assertFalse(hasattr(window, "recheck_button"))
        window.current_probe = EnvironmentProbe(
            window.candidates[0].executable,
            python_implementation="CPython",
            ok=True,
        )
        window._config_valid = False
        window._update_ready_state(probe_message="Compatible")
        self.assertEqual(window.ui_state, UiState.SELECTED)
        self.assertFalse(window.run_button.isEnabled())
        window.close()
        self.application.processEvents()

    def test_review_button_is_enabled_once_review_files_exist(self):
        window = MainWindow(Path.cwd())
        loop = QEventLoop()
        if window.discovery_thread is not None:
            window.discovery_thread.finished.connect(loop.quit)
            loop.exec()
        self.application.processEvents()

        with tempfile.TemporaryDirectory() as temporary_directory:
            window.config_editor.widgets["output_directory"].line_edit.setText(temporary_directory)
            window._update_action_state()
            self.assertFalse(window.review_button.isEnabled())

            hub = Path(temporary_directory) / REVIEW_HUB_FILENAME
            hub.write_text("<!doctype html>", encoding="utf-8")
            window._update_action_state()
            self.assertTrue(window.review_button.isEnabled())
            with patch("gui.app.QDesktopServices.openUrl") as open_url, patch.object(
                window, "_choose_input_directory", return_value=None
            ) as choose:
                window.open_review()
            choose.assert_called_once()
            opened = open_url.call_args[0][0]
            self.assertTrue(opened.toString().startswith("http://127.0.0.1:"))
        window.close()
        self.application.processEvents()

    def test_log_colours_and_filters_coded_lines(self):
        from gui.issue_log import IssueLogView, SeverityFilterBar, line_category

        self.assertEqual(line_category("[SLO-W202] SLO: Fovea not found."), "warning")
        self.assertEqual(line_category("[OCT-E300] File: OCT analysis failed."), "error")
        self.assertEqual(line_category("[LOAD-I005] File: Already analysed."), "info")
        self.assertEqual(line_category("Loading models..."), "progress")

        view = IssueLogView()
        bar = SeverityFilterBar(view)
        view.append_output("Loading models...\n[SLO-W202] SLO: Fovea")
        self.assertEqual(view.toPlainText(), "Loading models...")
        view.append_output(" not found.\n[OCT-E300] File: failed.\nAnalysing: 10%\rAnalysing: 50%\n")
        self.assertEqual(view.counts(), {"error": 1, "warning": 1, "info": 0, "progress": 2})
        self.assertIn("Analysing: 50%", view.toPlainText())
        self.assertNotIn("10%", view.toPlainText())
        block = view.document().findBlockByNumber(1)
        colour = block.begin().fragment().charFormat().foreground().color().name()
        self.assertEqual(colour, "#f3c766")

        bar.buttons["progress"].setChecked(False)
        bar.buttons["warning"].setChecked(False)
        self.assertEqual(view.toPlainText(), "[OCT-E300] File: failed.")
        self.assertIn("Loading models...", view.full_text())
        bar.buttons["warning"].setChecked(True)
        self.assertIn("[SLO-W202] SLO: Fovea not found.", view.toPlainText())
        bar.deleteLater()
        view.deleteLater()
        self.application.processEvents()

    def test_issue_summary_lists_run_issues(self):
        from octolyzer import issues

        from gui.issue_log import IssueSummaryDialog, run_summary, summary_message

        window = MainWindow(Path.cwd())
        loop = QEventLoop()
        if window.discovery_thread is not None:
            window.discovery_thread.finished.connect(loop.quit)
            loop.exec()
        self.application.processEvents()
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory)
            (output / "a").mkdir()
            (output / "a" / "a_debug.log").write_text("Traceback", encoding="utf-8")
            records = [
                issues.make_issue("MAP-W401", bscan=34, layer="ILM_RNFL", file="a.vol"),
                issues.make_issue("OCT-E300", file="b.vol", debug_log="a/a_debug.log"),
                issues.make_issue("LOAD-I005", file="c.vol"),
            ]
            issues.write_json(output / "issues.json", records, ["a.vol", "b.vol", "c.vol"])
            counts = run_summary(output)
            self.assertEqual(counts["failed"], 1)
            self.assertEqual(summary_message(counts), "3 file(s): 1 failed, 1 with warnings.")

            dialog = IssueSummaryDialog(output, Path.cwd())
            tree = dialog.tree
            # Grouped by file name, sorted alphabetically; info messages hidden
            self.assertEqual([tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())],
                             ["a.vol", "b.vol"])
            first = tree.topLevelItem(0).child(0)
            self.assertEqual(first.text(0), "B-scan 34")
            self.assertEqual(first.text(1), "MAP-W401")
            self.assertEqual(first.text(2), "RNFL segmentation missing")
            self.assertEqual(tree.topLevelItem(1).text(1), "Failed")
            self.assertEqual(tree.topLevelItem(1).text(2), "1 error(s)")
            self.assertTrue(tree.topLevelItem(0).isExpanded())
            dialog.collapse_button.click()
            self.assertFalse(tree.topLevelItem(0).isExpanded())
            dialog.expand_button.click()
            self.assertTrue(tree.topLevelItem(1).isExpanded())
            tree.setCurrentItem(tree.topLevelItem(1).child(0))
            self.assertTrue(dialog.debug_button.isEnabled())
            tree.setCurrentItem(first)
            self.assertFalse(dialog.debug_button.isEnabled())
            tree.setCurrentItem(tree.topLevelItem(0))
            self.assertFalse(dialog.debug_button.isEnabled())
            dialog.reject()
            dialog.deleteLater()

            window.config_editor.widgets["output_directory"].line_edit.setText(temporary_directory)
            window._run_started_at = 0
            with patch.object(window, "show_issue_summary") as show_summary:
                window._analysis_completed(0, False)
            show_summary.assert_called_once()
            self.assertTrue(window.issues_button.isEnabled())
            self.assertEqual(window.issues_button.text(), "2")
            self.assertIn("1 failed", window.activity_label.text())
        window.close()
        self.application.processEvents()

    def test_run_starts_environment_check_when_probe_is_missing(self):
        window = MainWindow(Path.cwd())
        loop = QEventLoop()
        if window.discovery_thread is not None:
            window.discovery_thread.finished.connect(loop.quit)
            loop.exec()
        self.application.processEvents()

        with tempfile.TemporaryDirectory() as temporary_directory:
            window.config_editor.widgets["analysis_directory"].line_edit.setText(temporary_directory)
            output_directory = str(Path(temporary_directory) / "output")
            window.config_editor.widgets["output_directory"].line_edit.setText(output_directory)
            self.application.processEvents()

            window.current_probe = None
            window._config_valid = True
            window._update_ready_state()
            with patch.object(window, "check_environment") as check_environment:
                window.run_analysis()

        check_environment.assert_called_once_with()
        self.assertTrue(window._run_after_environment_check)
        window.close()
        self.application.processEvents()

    def test_load_previous_run_restores_config_and_enables_review(self):
        from octolyzer.config_loader import parse_config
        from octolyzer.review.builder import SCHEMA_VERSION, write_hub

        window = MainWindow(Path.cwd())
        loop = QEventLoop()
        if window.discovery_thread is not None:
            window.discovery_thread.finished.connect(loop.quit)
            loop.exec()
        self.application.processEvents()

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_directory = root / "input"
            output_directory = root / "output"
            scan_directory = output_directory / "scan_a"
            input_directory.mkdir()
            scan_directory.mkdir(parents=True)
            (input_directory / "scan_a.vol").touch()
            (scan_directory / "scan_a_output.xlsx").write_bytes(b"xlsx")
            (output_directory / "analysis_output.xlsx").write_bytes(b"xlsx")
            values = parse_config(Path("config.txt"))
            values["analysis_directory"] = str(input_directory)
            values["output_directory"] = str(output_directory)
            (output_directory / "configuration_used.txt").write_text(
                "".join(f"{key}: {value}\n" for key, value in values.items()),
                encoding="utf-8",
            )
            review_directory = output_directory / "review"
            review_directory.mkdir()
            (review_directory / "scan_a.html").write_text(
                '<script type="application/json" id="octolyzer-manifest">'
                + json.dumps({"schema": SCHEMA_VERSION, "filename": "scan_a"})
                + "</script>",
                encoding="utf-8",
            )
            write_hub(output_directory)

            window._load_previous_run_path(output_directory)

            self.assertEqual(
                Path(str(window.config_editor.values()["output_directory"])),
                output_directory.resolve(),
            )
            self.assertEqual(
                Path(str(window.config_editor.values()["analysis_directory"])).resolve(),
                input_directory.resolve(),
            )
            self.assertTrue(window.review_button.isEnabled())
            self.assertTrue(window.open_output_button.isEnabled())
            self.assertEqual(window.loaded_run.output_directory, output_directory.resolve())

        window.close()
        self.application.processEvents()


if __name__ == "__main__":
    unittest.main()
