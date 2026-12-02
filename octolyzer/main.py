import os
import sys

SCRIPT_PATH = os.path.realpath(os.path.dirname(__file__))
MODULE_PATH = os.path.split(SCRIPT_PATH)[0]
PACKAGE_PATH = os.path.split(MODULE_PATH)[0]
sys.path.append(SCRIPT_PATH)
sys.path.append(MODULE_PATH)
sys.path.append(PACKAGE_PATH)

import shutil
import sys
import time
import argparse
import pandas as pd
import pprint
import numpy as np
from tqdm import tqdm
from pathlib import Path, PosixPath, WindowsPath

from octolyzer import analyse, collate_data, config_loader, corrections, issues, review, sanitise, utils
from octolyzer.segment.octseg import choroidalyzer_inference, deepgpet_inference
from octolyzer.segment.sloseg import slo_inference, avo_inference, fov_inference
from octolyzer.measure.bscan.thickness_maps import grid


# Abbreviated versions of different layers in the OCT
KEY_LAYER_DICT = {"ILM": "Inner Limiting Membrane",
                  "GCL": "Ganglion Cell Layer",
                  "RNFL": "Retinal Nerve Fiber Layer",
                  "IPL": "Inner Plexiform Layer",
                  "INL": "Inner Nuclear Layer",
                  "OPL": "Outer Plexiform Layer",
                  "ELM": "External Limiting Membrane", # Outer nuclear layer
                  "PR1": "Photoreceptor Layer 1",
                  "PR2": "Photoreceptor Layer 2",
                  "RPE": "Retinal Pigment Epithelium",
                  "BM": "Bruch's Membrane Complex", 
                  "CHORupper": "Choroid - Sclera boundary",
                  "CHORlower": "Bruch's Membrane - Choroid boundary"}

def run(args, config_path=None):
    """
    Analyze .vol files from a specified directory using the OCT and SLO analysis pipeline.

    This function processes OCT and SLO data from Heidelberg `.vol` files. It performs segmentation,
    measurement, and data collation based on the configuration provided in the `args` dictionary input.
    Results and logs are saved to the specified output directory.

    Parameters:
    ----------
    args : dict
        Configuration dictionary containing the following keys:
        - `analysis_directory` (str): Path to the directory containing `.vol` files.
        - `output_directory` (str): Path to the directory where results will be saved.
        - `robust_run` (int): 1 to skip files with unexpected errors; 0 to halt and allow debugging.
        - `save_individual_segmentations` (int): Save segmentation masks per individual (1 to save, 0 to skip).
        - `save_individual_images` (int): Save SLO/OCT images for each individual (1 to save, 0 to skip).
        - `save_review_html` (int, optional): Save an interactive review file per scan (default 1).
        - `clean_output` (int, optional): Before the run, delete results of scans no longer in
          `analysis_directory`; their manual annotations move to `removed_annotations` (default 1).
        - `preprocess_bscans` (int): Preprocess B-scans to enhance choroid visibility (1 to enable, 0 to disable).
        - `analyse_choroid` (int): Include choroid-related results (1 to include, 0 to exclude).
        - `analyse_slo` (int): Analyze the accompanying SLO image (1 to include, 0 to exclude).
        - `custom_maps` (list[str]): Retinal thickness maps such as `ILM_OPL`.
        - `analyse_all_maps` (int): Analyze all retinal layer thickness maps for Ppole data (1 to enable, 0 to disable).
        - `analyse_square_grid` (int): Analyze the square posterior pole grid (1 to enable, 0 to disable).
        - `choroid_measure_type` (str): Type of choroid measurement ("perpendicular" or "vertical").
        - `linescan_roi_distance` (int): Distance in microns for structure measurement around the fovea.
    config_path : str or os.PathLike, optional
        Configuration file copied to the output directory as `configuration_used.txt`.

    Outputs:
    -------
    - Results saved in the `output_directory`:
        - Individual segmentation masks and raw images, if specified.
        - Segmentation visualisations to demonstrate features measured.
        - Consolidated Excel file with metadata, SLO, and OCT measurements.
        - Configuration file (`configuration_used.txt`) copied for reproducibility.
        - Log files for individual and batch processing.

    Notes:
    -----
    - If `robust_run` is set to 1, unexpected errors for specific files will be logged, and analysis will continue with other files.
    - Choroid analysis can be toggled with `analyse_choroid`.
    - Composite SLO visualisations, if enabled, are saved in the `slo_segmentations` subdirectory.
    - Composite OCT visualisations are saved in the `oct_segmentations` subdirectory.

    Examples:
    --------
    >>> args = {
    ...     "analysis_directory": "/path/to/input",
    ...     "output_directory": "/path/to/output",
    ...     "robust_run": 1,
    ...     "save_individual_segmentations": 1,
    ...     "save_individual_images": 1,
    ...     "preprocess_bscans": 1,
    ...     "analyse_choroid": 1,
    ...     "analyse_slo": 1,
    ...     "custom_maps": [],
    ...     "analyse_all_maps": 0,
    ...     "analyse_square_grid": 0,
    ...     "choroid_measure_type": "perpendicular",
    ...     "linescan_roi_distance": 3000
    ... }
    >>> run(args)
    """

    # analysis directory
    analysis_directory = args["analysis_directory"]
    if not os.path.exists(analysis_directory):
        print(issues.report("LOAD-E001", path=analysis_directory))
        sys.exit(1)

    # Detect .vol files from analysis_directory
    vol_paths = sorted(Path(analysis_directory).glob("*.vol"))
    N = len(vol_paths)
    if N > 0:
        print(f"Found {len(vol_paths)} file(s) to analyse.")
    else:
        print(issues.report("LOAD-E002", path=analysis_directory))
        return

    # output directory
    save_directory = args["output_directory"]
    if not os.path.exists(save_directory):
        print(f"Creating output folder {save_directory}.")
        os.makedirs(save_directory, exist_ok=True)

    # Collect coded issues (warnings/errors) across every file of this run
    issues.start_run(save_directory)

    # Remove results of scans no longer in the input folder (manual annotations
    # are archived), and bring back annotations of scans that have returned
    if args.get("clean_output", 1):
        for line in sanitise.clean_output(vol_paths, save_directory) + sanitise.restore_annotations(vol_paths, save_directory):
            print(line)

    # Copy the config file over into the folder to take a screenshot of the configuration used during this batch processing
    if config_path is None:
        config_path = os.path.join(MODULE_PATH, 'config.txt')
    shutil.copy(config_path, os.path.join(save_directory, 'configuration_used.txt'))

    # This is a particularly helpful parameter when running large batches, and ignored
    # any unexpected errors from a particular file. Setting it as 0 will throw up errors
    # for debugging
    robust_run = args["robust_run"]
    analyse_slo_flag = args['analyse_slo'] 
    collate_segs = True
    analyse_choroid = bool(args['analyse_choroid'])

    # create segmentations directory if specified
    if analyse_slo_flag:
        slo_segmentation_directory = os.path.join(save_directory, "slo_segmentations")
        if collate_segs:
            os.makedirs(slo_segmentation_directory, exist_ok=True)
    oct_segmentation_directory = os.path.join(save_directory, "oct_segmentations")
    if collate_segs:
        os.makedirs(oct_segmentation_directory, exist_ok=True)

    # construct param dicts
    param_keys = ["save_individual_segmentations",
                "save_individual_images",
                "preprocess_bscans",
                "custom_maps",
                "analyse_all_maps",
                "analyse_choroid",
                'analyse_slo',
                "analyse_square_grid",
                "choroid_measure_type",
                "linescan_roi_distance"]
    param_dict = {key:args[key] for key in param_keys}

    # Interactive review files are built from the saved results of each file
    save_review = True
    preprocess_review = bool(args["preprocess_bscans"]) and analyse_choroid

    # Instantiate SLO binary/AVOD/Fovea segmentation model
    print(f"\nLoading SLO and OCT models.")
    slosegmenter = slo_inference.SLOSegmenter()
    avosegmenter = avo_inference.AVOSegmenter()
    fovsegmenter = fov_inference.FOVSegmenter()
    choroidalyzer = choroidalyzer_inference.Choroidalyzer()
    deepgpet = deepgpet_inference.DeepGPET()

    if analyse_choroid:
        print(f"\nRunning choroid and retinal analysis.")
    else:
        print(f"\nRunning OCTolyzer...")

    # Loop through .vol files, segment, measure and save out in analyse()
    st = time.time()
    oct_slo_result_dict = {}
    for path in tqdm(vol_paths, desc='Analysing...', leave=False):

        # Initialise results dictionary for .vol file and create paths to results
        fname_type = os.path.split(path)[-1]
        with issues.scope(fname_type, os.path.join(save_directory, fname_type.split(".")[0])) as scope:
            file_issues = _FileIssues(scope)
            oct_slo_result_dict[fname_type] = {}
            fname = fname_type.split(".")[0]
            fname_path = os.path.join(save_directory, fname)
            output_fname = os.path.join(fname_path, f"{fname}_output.xlsx")
            slo_manual_annotations = list((set(Path(fname_path).glob(f"{fname}*slo*.nii.gz"))).difference(set(Path(fname_path).glob(f"{fname}*slo*_used.nii.gz"))))
            oct_manual_annotations = list((set(Path(fname_path).glob(f"{fname}*oct*.nii.gz"))).difference(set(Path(fname_path).glob(f"{fname}*oct*_used.nii.gz"))))
            param_dict['manual_annotations'] = oct_manual_annotations + slo_manual_annotations
            has_pending = corrections.has_pending_corrections(fname_path, fname)
            if os.path.exists(output_fname) and not has_pending:
                print(file_issues.report("LOAD-I005"))
                file_issues.restore()
                ind_df, slo_dfs, oct_dfs, log = collate_data.load_files(fname_path, logging_list=[], analyse_square=param_dict['analyse_square_grid'])
                oct_slo_result_dict[fname_type]['metadata'] = ind_df
                if analyse_slo_flag:
                    oct_slo_result_dict[fname_type]['slo'] = slo_dfs
                else:
                    oct_slo_result_dict[fname_type]['slo'] = [pd.DataFrame()]
                oct_slo_result_dict[fname_type]['oct'] = oct_dfs
                oct_slo_result_dict[fname_type]['log'] = log + file_issues.restored_lines

            # Skip if .vol file is an OCT-A scan
            elif "_ANGIO" in fname:
                print(file_issues.report("LOAD-I004"))
                del oct_slo_result_dict[fname_type]
                continue

            # If unprocessed and valid, apply pipeline
            else:

                # For batch processing
                if robust_run:

                    # Catch any exceptions 
                    try:

                        # Analyse file
                        output = analyse.analyse(path, 
                                        save_directory, 
                                        choroidalyzer, 
                                        slosegmenter, 
                                        avosegmenter,
                                        fovsegmenter,
                                        deepgpet,
                                        param_dict)
                        slo_analysis_output, oct_analysis_output = output

                        # Store results for collating
                        oct_slo_result_dict[fname_type]['metadata'] = oct_analysis_output[0]
                        if slo_analysis_output is not None and analyse_slo_flag:
                            oct_slo_result_dict[fname_type]['slo'] = slo_analysis_output[1]
                        else:
                            oct_slo_result_dict[fname_type]['slo'] = [pd.DataFrame()]
                        oct_slo_result_dict[fname_type]['oct'] = oct_analysis_output[3]
                        oct_slo_result_dict[fname_type]['log'] = oct_analysis_output[-1]

                    # Unexpected error
                    except Exception as e:

                        # Try at least save out metadata from loading volfile for failed
                        # file - making sure to mark in FAILED column. If even loading
                        # fails, the file itself is the problem.
                        try:
                            _, metadata, _, _, _ = utils.load_volfile(path, logging=[], verbose=False)
                            metadata['FAILED'] = True
                            if metadata["bscan_type"] == 'Peripapillary':
                                del metadata['stxy_coord']
                            user_fail = file_issues.report_exception("OCT-E300", e)
                        except Exception as load_error:
                            metadata = {'Filename':os.path.split(path)[1], 'FAILED': True}
                            user_fail = file_issues.report_exception("LOAD-E003", load_error)
                        print(user_fail)
                        logging_list = [user_fail]

                        # Store results for collating
                        oct_slo_result_dict[fname_type]['metadata'] = metadata
                        oct_slo_result_dict[fname_type]['oct'] = logging_list[0]
                        oct_slo_result_dict[fname_type]['log'] = logging_list
                    
                else:
                
                    # Analyse file
                    output = analyse.analyse(path, 
                                    save_directory, 
                                    choroidalyzer, 
                                    slosegmenter, 
                                    avosegmenter,
                                    fovsegmenter,
                                    deepgpet,
                                    param_dict)
                    slo_analysis_output, oct_analysis_output = output

                    # Store results for collating
                    oct_slo_result_dict[fname_type]['metadata'] = oct_analysis_output[0]
                    if slo_analysis_output is not None and analyse_slo_flag:
                        oct_slo_result_dict[fname_type]['slo'] = slo_analysis_output[1]
                    else:
                        oct_slo_result_dict[fname_type]['slo'] = [pd.DataFrame()]
                    oct_slo_result_dict[fname_type]['oct'] = oct_analysis_output[3]
                    oct_slo_result_dict[fname_type]['log'] = oct_analysis_output[-1]

            # Save this file's coded issues (read by the review file), then build
            # (or refresh) the interactive review file for this scan
            file_issues.save()
            if save_review:
                _save_review_file(path, save_directory, oct_slo_result_dict[fname_type], preprocess_review)
                file_issues.save()
            oct_slo_result_dict[fname_type]['issues'] = issues.to_records(scope.issues)

    # Copy the review hub next to the collated results
    if save_review:
        try:
            review.write_hub(save_directory)
            print(f"Review segmentations by opening {os.path.join(save_directory, review.HUB_FILENAME)} in a web browser.")
        except Exception as e:
            print(issues.report_exception("OUT-E502", e))

    # Collect all measurements together
    collate_data.collate_results(oct_slo_result_dict, save_directory, param_dict['analyse_choroid'], param_dict['analyse_slo'])

    # Run summary: one line per warning/error, plus a machine-readable copy for the GUI
    run_issues = issues.end_run()
    issues.write_json(os.path.join(save_directory, ISSUES_FILENAME), run_issues.issues, run_issues.files)
    for line in issues.summary_lines(run_issues.files, run_issues.issues):
        print(line)

    # Complete !
    elapsed = time.time() - st
    print(f"Completed analysis in {elapsed:.03f} seconds.")


ISSUES_FILENAME = "issues.json"


class _FileIssues:
    """Issue helpers bound to the scope of one analysed file."""

    def __init__(self, scope):
        self.scope = scope
        self.restored_lines = []

    def report(self, code, **kwargs):
        return issues.report(code, **kwargs)

    def report_exception(self, code, exc, **kwargs):
        return issues.report_exception(code, exc, **kwargs)

    @property
    def path(self):
        stem = os.path.splitext(self.scope.file)[0]
        return os.path.join(self.scope.save_path, f"{stem}_issues.json")

    def save(self):
        """Write this file's issues next to its results, if its folder exists."""
        if self.scope.save_path and os.path.isdir(self.scope.save_path):
            try:
                issues.write_json(self.path, self.scope.issues, [self.scope.file])
            except OSError:
                pass

    def restore(self):
        """Re-record issues from a previous run of a file that is not re-analysed."""
        previous = issues.read_json(self.path).get("issues", [])
        for record in previous:
            if record.get("code") == "LOAD-I005":
                continue
            issue = issues.Issue(**{k: v for k, v in record.items() if k in issues.Issue.__dataclass_fields__})
            issues.record(issue)
            self.restored_lines.append(issue.line())




def recompute_scan(vol_path, save_directory, *, config_path=None, collate=True, verbose=True):
    """Recompute measurements for one already-analysed scan using saved corrections.

    Skips loading PyTorch segmentation models (unless a full fresh analysis is needed),
    updates ``<scan>_output.xlsx``, rebuilds the interactive review HTML, and
    re-collates ``analysis_output.xlsx`` across the output folder.
    """
    vol_path = Path(vol_path).expanduser().resolve()
    save_directory = Path(save_directory).expanduser().resolve()
    if config_path is None:
        candidate_cfg = save_directory / "configuration_used.txt"
        config_path = candidate_cfg if candidate_cfg.is_file() else Path(MODULE_PATH) / "config.txt"

    cfg = config_loader.load_config(config_path)
    args = cfg.to_args()
    param_keys = [
        "save_individual_segmentations",
        "save_individual_images",
        "preprocess_bscans",
        "custom_maps",
        "analyse_all_maps",
        "analyse_choroid",
        "analyse_slo",
        "analyse_square_grid",
        "choroid_measure_type",
        "linescan_roi_distance",
    ]
    param_dict = {key: args[key] for key in param_keys}
    fname_type = vol_path.name
    fname = vol_path.stem
    fname_path = save_directory / fname
    param_dict["manual_annotations"] = corrections.legacy_nifti_annotations(fname_path, fname)

    analyse_slo_flag = bool(args["analyse_slo"])
    analyse_choroid = bool(args["analyse_choroid"])
    save_review = True
    preprocess_review = bool(args["preprocess_bscans"]) and analyse_choroid

    if analyse_slo_flag:
        (save_directory / "slo_segmentations").mkdir(parents=True, exist_ok=True)
    (save_directory / "oct_segmentations").mkdir(parents=True, exist_ok=True)

    with issues.scope(fname_type, str(fname_path)) as scope:
        file_issues = _FileIssues(scope)
        slo_output, oct_output = analyse.analyse(
            str(vol_path),
            str(save_directory),
            choroidalyzer=None,
            slo_model=None,
            avo_model=None,
            fov_model=None,
            deepgpet=None,
            param_dict=param_dict,
            verbose=verbose,
        )
        file_issues.save()
        if save_review:
            review.build_review(str(vol_path), str(save_directory), preprocess=preprocess_review)
            file_issues.save()

    if collate:
        _recollate_output_directory(save_directory, args)

    return {
        "filename": fname,
        "review_path": str(review.review_path(save_directory, fname)),
        "output_workbook": str(fname_path / f"{fname}_output.xlsx"),
    }


def _recollate_output_directory(save_directory: Path, args: dict) -> None:
    """Rebuild collated analysis_output.xlsx from all per-scan result folders."""
    analyse_slo_flag = bool(args.get("analyse_slo", 1))
    analyse_choroid = bool(args.get("analyse_choroid", 1))
    analyse_square = bool(args.get("analyse_square_grid", 0))
    analysis_dir = Path(str(args.get("analysis_directory", ""))).expanduser()
    vol_paths = sorted(analysis_dir.glob("*.vol")) if analysis_dir.is_dir() else []

    result_dict = {}
    for vol_path in vol_paths:
        fname = vol_path.stem
        fname_path = save_directory / fname
        if not (fname_path / f"{fname}_output.xlsx").is_file():
            continue
        ind_df, slo_dfs, oct_dfs, log = collate_data.load_files(
            str(fname_path), logging_list=[], analyse_square=analyse_square, verbose=0
        )
        issue_records = issues.read_json(fname_path / f"{fname}_issues.json").get("issues", [])
        result_dict[vol_path.name] = {
            "metadata": ind_df,
            "slo": slo_dfs if analyse_slo_flag else [pd.DataFrame()],
            "oct": oct_dfs,
            "log": log,
            "issues": issue_records,
        }
    if result_dict:
        collate_data.collate_results(result_dict, str(save_directory), analyse_choroid, analyse_slo_flag)


def _save_review_file(path, save_directory, result, preprocess):
    """
    Write the interactive review file for one .vol file. Failures here are reported
    but never interrupt the analysis.
    """
    fname = os.path.splitext(os.path.split(path)[1])[0]
    review_file = review.review_path(save_directory, fname)
    results_file = os.path.join(save_directory, fname, f"{fname}_output.xlsx")
    try:
        # Analysis failed: leave a placeholder so the scan still appears during review
        if not os.path.exists(results_file):
            review.build_failed_stub(path, save_directory, result.get('log', []))
        # Rebuild when missing, or when the results are newer (e.g. after manual annotations)
        elif not review_file.exists() or os.path.getmtime(results_file) > review_file.stat().st_mtime:
            review.build_review(path, save_directory, preprocess=preprocess)
    except Exception as e:
        print(issues.report_exception("OUT-E501", e))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyse Heidelberg .vol files with OCTolyzer.")
    parser.add_argument(
        "-c",
        "--config",
        default=os.path.join(MODULE_PATH, "config.txt"),
        help="Path to the OCTolyzer configuration file.",
    )
    parsed_args = parser.parse_args(argv)
    config_path = Path(parsed_args.config).expanduser()

    print("Checking configuration file for valid inputs...")
    try:
        config = config_loader.load_config(config_path)
    except config_loader.ConfigError as error:
        print(issues.report("CFG-E001", reason=str(error)))
        return 2

    for warning in config.warnings:
        print(issues.report("CFG-W002", reason=str(warning)))

    run(config.to_args(), config_path=config_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
