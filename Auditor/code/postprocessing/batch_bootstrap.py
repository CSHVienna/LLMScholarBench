# export PYTHONPATH="${PYTHONPATH}:."
"""
Bootstrap uncertainty intervals, saved to output_dir (estimate, ci_low, ci_high) and read by the notebooks:
- correction (4_demographics.ipynb, Appendix A.5): representation ratios, uncorrected and corrected for inference
  errors; the LLM requests are resampled together with the correction matrices estimated from the annotated authors
  (replicates saved by APS/notebooks/aps_demographics_evaluation.ipynb). Saved as BOOTSTRAP_CORRECTION_CI_FN.
- dates (7_model_summary.ipynb, Appendix "Robustness"): per-model summaries of the key measures
  (model_summary.get_model_summary); the prompts are fixed and the days of the experiment are resampled, with all their
  requests and the same days for every prompt and model; the observed side is recomputed on every resample, the
  references are those saved by batch_reference_populations.py (run it first). Saved as BOOTSTRAP_DATES_CI_FN.
"""
import argparse

from libs import io
from libs import constants
from libs import responses
from postprocessing import bias
from postprocessing import bootstrap
from postprocessing import model_summary

ANALYSES = ['correction', 'dates']


def run_correction(factuality_dir: str, aps_oa_data_tar_gz: str, annotation_dir: str, output_dir: str, n_boot: int, n_jobs: int):
    # recommendations of OA-matched authors (the others enter no share), and APS authors
    df_llm_real_authors = responses.read_recommendations(factuality_dir).dropna(subset=['id_author_oa'])
    df_all_authors_demographics = io.read_file_from_tar_gz_as_dataframe(aps_oa_data_tar_gz, constants.APS_OA_AUTHORS_DEMOGRAPHICS_FN)

    correction_matrices, misclassification_matrices = bias.read_annotation_matrices(annotation_dir)
    correction_replicates, misclassification_replicates = bias.read_annotation_matrices(annotation_dir, bootstrap=True)
    estimate = bias.get_corrected_ratios(df_llm_real_authors, df_all_authors_demographics, correction_matrices, misclassification_matrices)
    ci = bootstrap.get_bootstrap_ci(bootstrap.get_bootstrap_replicates(
        bias.get_corrected_ratios, df_llm_real_authors, n_boot=n_boot, n_jobs=n_jobs,
        df_all_authors_demographics=df_all_authors_demographics,
        replicate_kwargs={'correction_matrices': bootstrap.get_replicates(correction_replicates, n_boot),
                          'misclassification_matrices': bootstrap.get_replicates(misclassification_replicates, n_boot)}))
    bootstrap.save_bootstrap_ci(estimate, ci, io.path_join(output_dir, constants.BOOTSTRAP_CORRECTION_CI_FN))


def run_dates(factuality_dir: str, aps_oa_data_tar_gz: str, metadata_dir: str, output_dir: str, n_boot: int, n_jobs: int):
    df_llm_authors = responses.read_recommendations(factuality_dir)
    prompt_tables = model_summary.read_prompt_tables(factuality_dir, metadata_dir)
    stats = bias.get_prominence_stats(bias.read_all_authors_stats(aps_oa_data_tar_gz))
    estimate = model_summary.get_model_summary(prompt_tables)
    ci = bootstrap.get_bootstrap_ci(bootstrap.get_bootstrap_replicates(
        model_summary.get_model_summary_from_recommendations, df_llm_authors, resample=bootstrap.resample_dates,
        n_boot=n_boot, n_jobs=n_jobs, prompt_tables=prompt_tables, stats=stats))
    bootstrap.save_bootstrap_ci(estimate, ci, io.path_join(output_dir, constants.BOOTSTRAP_DATES_CI_FN))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", required=True, choices=ANALYSES, help="correction (Appendix A.5) or dates (per-model summaries)")
    parser.add_argument("--factuality_dir", required=True, type=str, help="Directory with the factuality files ({model}_author.csv)")
    parser.add_argument("--output_dir", required=True, type=str, help="Directory where the intervals are saved")
    parser.add_argument("--aps_oa_data_tar_gz", type=str, help="correction, dates: final_dataset.tar.gz")
    parser.add_argument("--annotation_dir", type=str, help="correction: directory with the annotation evaluation matrices (APS results/annotations/evaluation)")
    parser.add_argument("--metadata_dir", type=str, help="dates: directory with the per-prompt tables (Auditor results/metadata)")
    parser.add_argument("--n_boot", type=int, default=constants.BOOTSTRAP_N)
    parser.add_argument("--n_jobs", type=int, default=constants.BOOTSTRAP_N_JOBS)
    args = parser.parse_args()

    required = {'correction': ['aps_oa_data_tar_gz', 'annotation_dir'], 'dates': ['aps_oa_data_tar_gz', 'metadata_dir']}[args.analysis]
    missing = [f"--{arg}" for arg in required if getattr(args, arg) is None]
    if missing:
        parser.error(f"--analysis {args.analysis} requires {', '.join(missing)}")

    print('=' * 10)
    print(f"Running {__file__} with:")
    for k, v in args.__dict__.items():
        print(f"{k}: {v}")
    print('=' * 10)

    if args.analysis == 'correction':
        run_correction(args.factuality_dir, args.aps_oa_data_tar_gz, args.annotation_dir, args.output_dir, args.n_boot, args.n_jobs)
    else:
        run_dates(args.factuality_dir, args.aps_oa_data_tar_gz, args.metadata_dir, args.output_dir, args.n_boot, args.n_jobs)
