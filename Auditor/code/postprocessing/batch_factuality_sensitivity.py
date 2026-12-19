# export PYTHONPATH="${PYTHONPATH}:."
"""
Sensitivity of factuality to the end of the APS data (2020), checked in a newer local OpenAlex dump (read only), and to
the seniority thresholds, saved to output_dir:
- SENSITIVITY_UNMATCHED_NAMES_FN: every unique recommended name not matched to an APS author, matched again (same record
  linkage) to the APS authors of the dump up to 2025, with its category (OPENALEX_UNMATCHED_CATEGORIES): APS papers
  only after 2020, APS papers in our data period (missed by our matching), or no APS author.
- SENSITIVITY_UNMATCHED_SHARES_FN: shares of these categories among all recommendations and among those not found in
  APS, by task and task_param.
- SENSITIVITY_SENIORITY_DATA_FN: seniority factuality with APS careers in our data and up to 2025 in the dump.
- SENSITIVITY_SENIORITY_THRESHOLDS_FN: seniority factuality for each pair of thresholds (FACTUALITY_SENIORITY_THRESHOLDS).
"""
import argparse

from libs import io
from libs import constants
from libs import openalex
from libs import responses
from postprocessing import factuality_sensitivity


def run(factuality_dir: str, openalex_db_fn: str, output_dir: str):
    df_authors = responses.drop_duplicate_recommendations(responses.read_recommendations(factuality_dir))
    df_seniority = responses.read_factuality(factuality_dir, constants.EXPERIMENT_TASK_SENIORITY)

    # APS authors in the dump, with their first and last APS year up to FACTUALITY_AUTHOR_YEAR_NOW
    con = openalex.connect(openalex_db_fn)
    df_aps_authors = openalex.get_aps_authors(con)
    con.close()

    # unmatched names: best match among these authors
    df_unmatched = df_authors[df_authors.id_author_oa.isnull()]
    df_names = factuality_sensitivity.classify_unmatched_names(df_unmatched, df_aps_authors)
    io.save_csv(df_names, io.path_join(output_dir, constants.SENSITIVITY_UNMATCHED_NAMES_FN), index=False)
    io.save_csv(factuality_sensitivity.get_unmatched_shares(df_authors, df_names),
                io.path_join(output_dir, constants.SENSITIVITY_UNMATCHED_SHARES_FN), index=False)

    # seniority "Then" with careers followed in the dump
    df_seniority_extended = factuality_sensitivity.extend_seniority_then(df_seniority, df_aps_authors)
    io.save_csv(factuality_sensitivity.get_seniority_by_data(df_seniority, df_seniority_extended),
                io.path_join(output_dir, constants.SENSITIVITY_SENIORITY_DATA_FN), index=False)

    # seniority checks with other career-stage thresholds
    io.save_csv(factuality_sensitivity.get_seniority_by_thresholds(df_seniority),
                io.path_join(output_dir, constants.SENSITIVITY_SENIORITY_THRESHOLDS_FN), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--factuality_dir", required=True, type=str, help="Directory with the {model}_{task}.csv factuality files")
    parser.add_argument("--openalex_db_fn", required=True, type=str, help="OpenAlex dump (DuckDB), opened read only")
    parser.add_argument("--output_dir", required=True, type=str, help="Directory where the tables are saved")
    args = parser.parse_args()

    print('=' * 10)
    print(f"Running {__file__} with:")
    for k, v in args.__dict__.items():
        print(f"{k}: {v}")
    print('=' * 10)

    run(args.factuality_dir, args.openalex_db_fn, args.output_dir)
