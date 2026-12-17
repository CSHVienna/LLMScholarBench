# export PYTHONPATH="${PYTHONPATH}:."
"""
Bootstrap uncertainty intervals of the representation ratios, uncorrected and corrected for inference errors (Appendix
A.5), read by 4_demographics.ipynb: the LLM requests are resampled together with the correction matrices estimated from
the annotated authors (replicates saved by APS/notebooks/aps_demographics_evaluation.ipynb). Saved to output_dir as
BOOTSTRAP_CORRECTION_CI_FN (estimate, ci_low, ci_high).
"""
import argparse

from libs import io
from libs import constants
from postprocessing import bias
from postprocessing import bootstrap


def run(factuality_dir: str, aps_oa_data_tar_gz: str, annotation_dir: str, output_dir: str, n_boot: int, n_jobs: int):
    # recommendations of OA-matched authors (the others enter no share), and APS authors
    df_llm_real_authors = io.pd.concat([io.read_csv(io.path_join(factuality_dir, f"{model}_author.csv"), index_col=0)
                                        for model in constants.LLMS], ignore_index=True).dropna(subset=['id_author_oa'])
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--factuality_dir", required=True, type=str, help="Directory with the {model}_author.csv factuality files")
    parser.add_argument("--aps_oa_data_tar_gz", required=True, type=str, help="final_dataset.tar.gz")
    parser.add_argument("--annotation_dir", required=True, type=str, help="Directory with the annotation evaluation matrices (APS results/annotations/evaluation)")
    parser.add_argument("--output_dir", required=True, type=str, help="Directory where the intervals are saved")
    parser.add_argument("--n_boot", type=int, default=constants.BOOTSTRAP_N)
    parser.add_argument("--n_jobs", type=int, default=constants.BOOTSTRAP_N_JOBS)
    args = parser.parse_args()

    print('=' * 10)
    print(f"Running {__file__} with:")
    for k, v in args.__dict__.items():
        print(f"{k}: {v}")
    print('=' * 10)

    run(args.factuality_dir, args.aps_oa_data_tar_gz, args.annotation_dir, args.output_dir, args.n_boot, args.n_jobs)
