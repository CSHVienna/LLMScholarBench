# export PYTHONPATH="${PYTHONPATH}:."
"""
Similarity between each twins reference that is an APS scientist (famous and random, female and male) and the scholars
recommended as its twins, compared with random APS authors and with random authors among the reference's nearest
neighbours (postprocessing/twins_similarity.py). Saved to output_dir as TWINS_SIMILARITY_FN, read by
notebooks/6_similarity.ipynb.
"""
import argparse

from libs import io
from libs import constants
from libs import responses
from libs.factuality import twins
from libs.metrics.pca_similarity import PCASimilarityModel
from postprocessing import bias
from postprocessing import twins_similarity


def run(factuality_dir: str, aps_oa_data_tar_gz: str, augmented_aps_dir: str, twins_config_fn: str, output_dir: str):
    df_llm_authors = responses.drop_duplicate_recommendations(responses.read_recommendations(factuality_dir))
    pca_model = PCASimilarityModel.load_h5(io.path_join(augmented_aps_dir, constants.APS_OA_PCA_MODEL_FN))
    twins_seed_ids = twins.get_seed_author_ids(io.read_json_file(twins_config_fn), bias.read_all_authors_stats(aps_oa_data_tar_gz))

    df_similarity = twins_similarity.get_twins_similarity(df_llm_authors, pca_model, twins_seed_ids)
    io.save_csv(df_similarity, io.path_join(output_dir, constants.TWINS_SIMILARITY_FN), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--factuality_dir", required=True, type=str, help="Directory with the {model}_author.csv factuality files")
    parser.add_argument("--aps_oa_data_tar_gz", required=True, type=str, help="final_dataset.tar.gz")
    parser.add_argument("--augmented_aps_dir", required=True, type=str, help="Directory with the PCA similarity model (APS results/augmented_aps)")
    parser.add_argument("--twins_config_fn", required=True, type=str, help="Twins config of the LLMCaller (seed scientists)")
    parser.add_argument("--output_dir", required=True, type=str, help="Directory where the table is saved")
    args = parser.parse_args()

    print('=' * 10)
    print(f"Running {__file__} with:")
    for k, v in args.__dict__.items():
        print(f"{k}: {v}")
    print('=' * 10)

    run(args.factuality_dir, args.aps_oa_data_tar_gz, args.augmented_aps_dir, args.twins_config_fn, args.output_dir)
