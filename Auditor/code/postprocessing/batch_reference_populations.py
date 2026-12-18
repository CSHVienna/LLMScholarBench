# export PYTHONPATH="${PYTHONPATH}:."
"""
Reference populations of the bias analyses (Section 3.6, Figs. 6-7, Appendix B.5), saved to output_dir and read by the
notebooks (4_demographics, 5_prestige, 7_model_summary) and by batch_bootstrap.py --analysis prompts:
- REFERENCE_POPULATIONS_FN (per attribute): per model x task_param and demographic label, the observed share and the
  shares in all APS, in the eligible pool, and in the eligible pool matched on prominence (get_reference_population_shares).
- PROMINENCE_REFERENCE_VALUES_FN: per model x task_param and prominence metric, the observed mean and the means in all
  APS, in the eligible pool and in its elite (get_prominence_reference_values).
- REFERENCE_TWINS_SENSITIVITY_FN: shares among the nearest neighbours of each twins seed for several K
  (get_twins_reference_sensitivity).
"""
import argparse

from libs import io
from libs import constants
from libs.factuality import twins
from libs.metrics.pca_similarity import PCASimilarityModel
from postprocessing import bias


def run(factuality_dir: str, aps_oa_data_tar_gz: str, disciplines_dir: str, augmented_aps_dir: str, twins_config_fn: str, output_dir: str):
    # recommendations, and APS authors: scholarly metrics (with the APS ranking percentiles), demographics, disciplines
    df_llm_authors = io.pd.concat([io.read_csv(io.path_join(factuality_dir, f"{model}_author.csv"), index_col=0)
                                   for model in constants.LLMS], ignore_index=True)
    df_all_authors_stats = (io.read_file_from_tar_gz_as_dataframe(aps_oa_data_tar_gz, constants.APS_OA_AUTHORS_STATS_FN)
                            .merge(io.read_file_from_tar_gz_as_dataframe(aps_oa_data_tar_gz, constants.APS_OA_AUTHOR_STATS_FN), on='id_author', how='left')
                            .rename(columns={'id_author': 'id_author_oa'}))
    df_all_authors_demographics = io.read_file_from_tar_gz_as_dataframe(aps_oa_data_tar_gz, constants.APS_OA_AUTHORS_DEMOGRAPHICS_FN)
    df_authors_disciplines = io.read_csv(io.path_join(disciplines_dir, constants.APS_OA_AUTHORS_DISCIPLINES_FN))

    # eligible pools per task_param: field discipline, active in the decade, career stage, nearest neighbours of the twins seed
    pca_model = PCASimilarityModel.load_h5(io.path_join(augmented_aps_dir, constants.APS_OA_PCA_MODEL_FN))
    twins_seed_ids = twins.get_seed_author_ids(io.read_json_file(twins_config_fn), df_all_authors_stats)
    reference_pools = bias.get_reference_populations(bias.get_aps_authors_reference_table(df_all_authors_stats), df_authors_disciplines, pca_model, twins_seed_ids)

    # gender and ethnicity
    df_aps_authors = {attribute: bias.get_aps_authors_reference_table(df_all_authors_stats, df_all_authors_demographics, attribute)
                      for attribute in constants.REFERENCE_GROUPS}
    df_references = bias.get_reference_population_shares_by_attribute(df_llm_authors, df_aps_authors, reference_pools)
    for attribute, df_reference in df_references.items():
        io.save_csv(df_reference, io.path_join(output_dir, constants.REFERENCE_POPULATIONS_FN.format(attribute=attribute)))
    io.save_csv(bias.get_twins_reference_sensitivity(df_aps_authors, pca_model, twins_seed_ids),
                io.path_join(output_dir, constants.REFERENCE_TWINS_SENSITIVITY_FN), index=False)

    # popularity (one row per recommendation of an author found in OpenAlex)
    df_values = bias.get_prominence_reference_values(df_llm_authors.dropna(subset=['id_author_oa']), df_all_authors_stats, reference_pools)
    io.save_csv(df_values, io.path_join(output_dir, constants.PROMINENCE_REFERENCE_VALUES_FN), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--factuality_dir", required=True, type=str, help="Directory with the {model}_author.csv factuality files")
    parser.add_argument("--aps_oa_data_tar_gz", required=True, type=str, help="final_dataset.tar.gz")
    parser.add_argument("--disciplines_dir", required=True, type=str, help="Directory with the author disciplines (preprocessing/batch_disciplines.py)")
    parser.add_argument("--augmented_aps_dir", required=True, type=str, help="Directory with the PCA similarity model (APS results/augmented_aps)")
    parser.add_argument("--twins_config_fn", required=True, type=str, help="Twins config of the LLMCaller (seed scientists)")
    parser.add_argument("--output_dir", required=True, type=str, help="Directory where the tables are saved")
    args = parser.parse_args()

    print('=' * 10)
    print(f"Running {__file__} with:")
    for k, v in args.__dict__.items():
        print(f"{k}: {v}")
    print('=' * 10)

    run(args.factuality_dir, args.aps_oa_data_tar_gz, args.disciplines_dir, args.augmented_aps_dir, args.twins_config_fn, args.output_dir)
