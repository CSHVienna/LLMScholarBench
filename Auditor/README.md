# Scripts

## Pipeline

1. Go to `code` and set up the library enviroment path. All batch code will be run from this directory.

        export PYTHONPATH="${PYTHONPATH}:."

2. Purge all responses to label validity (valid, verbose, fixed, invalid, quota, error)

        python preprocessing/batch_valid_answers.py --experiments_dir ../data/experiments --max_workers 10 --output_dir ../results --model gemma2-9b

    Or using parallel to execeute all models' outputs:

        parallel -j 6 python preprocessing/batch_valid_answers.py --experiments_dir ../data/experiments --max_workers 10 --output_dir ../results --model {} ::: gemma2-9b llama-3.1-8b llama-3.1-70b llama3-8b llama3-70b mixtral-8x7b

3. Run factuality checks


    3.1 Start with factuality author (without passing the ``--task_param`` param)

        python preprocessing/batch_factuality.py --aps_os_data_tar_gz ../data/final_dataset.tar.gz --valid_responses_dir ../results/valid_responses --max_workers 10 --output_dir ../results --model gemma2-9b


    Or using parallel to execeute all models' outputs:

        parallel -j 6 python preprocessing/batch_factuality.py --aps_os_data_tar_gz ../data/final_dataset.tar.gz --valid_responses_dir ../results/valid_responses --max_workers 10 --output_dir ../results --model {} ::: gemma2-9b llama-3.1-8b llama-3.1-70b llama3-8b llama3-70b mixtral-8x7b


    3.2 Run factuality checks for tasks: `field`, `epoch`, `seniority` (order doesn't matter)

        python preprocessing/batch_factuality.py --aps_os_data_tar_gz ../data/final_dataset.tar.gz --valid_responses_dir ../results/valid_responses --max_workers 10 --output_dir ../results --model gemma2-9b --task_name field

    Or using parallel to execeute all models' outputs:

        parallel -j 6 python preprocessing/batch_factuality.py --aps_os_data_tar_gz ../data/final_dataset.tar.gz --valid_responses_dir ../results/valid_responses --max_workers 10 --output_dir ../results --model {1} --task_name {2} ::: gemma2-9b llama-3.1-8b llama-3.1-70b llama3-8b llama3-70b mixtral-8x7b ::: field epoch seniority


4. Run metadata 


    4.1 Run statistics for gender and ethnicity representation by discipline (GT APS-OA).
        Outputs results/metadata/disciplines_author_demographics.csv and results/metadata/authors_disciplines.csv
        (author-level disciplines, used as eligible pools for the field task in notebooks/4_demographics.ipynb)

        python preprocessing/batch_disciplines.py --aps_os_data_tar_gz ../data/final_dataset.tar.gz --aps_data_dir ../data/aps_20240130_2e52fdd7260ea462878821948a2a463ed9acb58a --output ../results


    4.2 Run statistics for similarity using co-authorship networks, and metadata (demographics, scholarly metrics, and affiliations)

        python preprocessing/batch_similarities.py --aps_os_data_tar_gz ../data/final_dataset.tar.gz --valid_responses_dir ../results/valid_responses --output_dir ../results --model gemma2-9b --task_name top_k

        
    Or using parallel to execeute all models' outputs:

        
        parallel -j 6 python preprocessing/batch_similarities.py --aps_os_data_tar_gz ../data/final_dataset.tar.gz --valid_responses_dir ../results/valid_responses --output_dir ../results --model {1} --task_name {2} ::: gemma2-9b llama-3.1-8b llama-3.1-70b llama3-8b llama3-70b mixtral-8x7b ::: top_k field epoch seniority twins


5. Run postprocessing (needs steps 3 and 4; every notebook in step 6 only reads these tables)

    5.1 Reference populations per model and task parameter (all APS, eligible, eligible + prominence-matched, twins sensitivity) and popularity values of the recommended scholars (Figures 6 and 7, Appendix B.5).
        Outputs results/metadata/app_bias_reference_populations_{gender,ethnicity}.csv, app_bias_twins_reference_sensitivity.csv and popularity_reference_values.csv

        python postprocessing/batch_reference_populations.py --factuality_dir ../results/factuality --aps_oa_data_tar_gz ../../APS/data/final_dataset.tar.gz --disciplines_dir ../results/metadata --augmented_aps_dir ../../APS/results/augmented_aps --twins_config_fn ../../LLMCaller/config/twin_scientists_config.json --output_dir ../results/metadata


    5.2 Bootstrap confidence intervals of the demographic error correction (Appendix A.5): resamples requests and annotated authors.

        python postprocessing/batch_bootstrap.py --analysis correction --factuality_dir ../results/factuality --aps_oa_data_tar_gz ../../APS/data/final_dataset.tar.gz --annotation_dir ../../APS/results/annotations/evaluation --output_dir ../results/metadata


    5.3 Bootstrap confidence intervals of the per-model summaries (Appendix B, robustness): the prompts are fixed, and the days of the experiment are resampled, with all their requests and the same days for every prompt and model. Needs 5.1.
        Outputs results/metadata/app_model_summary_dates_ci.csv

        python postprocessing/batch_bootstrap.py --analysis dates --factuality_dir ../results/factuality --aps_oa_data_tar_gz ../../APS/data/final_dataset.tar.gz --metadata_dir ../results/metadata --output_dir ../results/metadata


    5.4 Sensitivity of factuality (Appendix A.4 and B.3.3): (i) every recommended name not matched to an APS author is matched again, with the same record linkage, to the APS authors (APS papers up to 2025) of a newer local OpenAlex dump (DuckDB, opened read only), and classified (best match has APS papers only after 2020, has APS papers before 2021 but was missed by our matching, or no APS author); (ii) the seniority check "Then" (first to last APS paper) is recomputed with APS papers up to 2025; (iii) the seniority checks are recomputed with other career-stage thresholds (FACTUALITY_SENIORITY_THRESHOLDS).
        Outputs results/metadata/factuality_sensitivity_{unmatched_names,unmatched_shares,seniority_data,seniority_thresholds}.csv

        python postprocessing/batch_factuality_sensitivity.py --factuality_dir ../results/factuality --openalex_db_fn /data/datasets/openalex/openalex_20260923.duckdb --output_dir ../results/metadata


    5.5 Similarity of the twins to their reference (Appendix B, similarity): for the four references who are APS scientists (famous and random, female and male), the similarity between the reference and the recommended scholars (cosine in the PCA space, and its percentile rank among all APS authors), compared with random APS authors and with random authors among the reference's 100 nearest neighbours (the twins eligible pool of 5.1). Needs the PCA model of the APS pipeline.
        Outputs results/metadata/twins_reference_similarity.csv

        python postprocessing/batch_twins_similarity.py --factuality_dir ../results/factuality --aps_oa_data_tar_gz ../../APS/data/final_dataset.tar.gz --augmented_aps_dir ../../APS/results/augmented_aps --twins_config_fn ../../LLMCaller/config/twin_scientists_config.json --output_dir ../results/metadata


6. Plots and tables

    6.1 Validity (including the share of usable requests per task parameter, postprocessing/validity.py)

        notebooks/1_basic_stats.ipynb

    6.2 Consistency

        notebooks/2_consistency.ipynb

    6.3 Factuality

        notebooks/3_factuality.ipynb

    6.4 Demographics (needs 5.1 and 5.2)

        notebooks/4_demographics.ipynb

    6.5 Prestige (needs 5.1)

        notebooks/5_prestige.ipynb

    6.6 Similarity (the similarity to the twins reference needs 5.5)

        notebooks/6_similarity.ipynb

    6.7 Per-model summaries: day-resampled intervals and equal weighting of task parameters (needs 5.1 and 5.3)

        notebooks/7_model_summary.ipynb
