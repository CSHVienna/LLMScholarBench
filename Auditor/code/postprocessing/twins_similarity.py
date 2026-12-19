"""
Similarity between each twins reference (an APS scientist, TASK_TWINS_SEED_PARAMS) and the scholars recommended as
its twins (Appendix B, similarity), compared with two null sets of the same size: random APS authors (no notion of
similarity) and random authors among the reference's K nearest neighbours (the twins eligible pool, as in Fig. 6).
Similarity (TWINS_SIMILARITY_METRICS) is the cosine similarity in the PCA space of scholarly metrics
(libs/metrics/pca_similarity.py), or its percentile rank among all APS authors (100 = most similar to the reference).
"""
import numpy as np
import pandas as pd

from libs import constants
from postprocessing import bias


def get_similarity_to_seed(pca_model, seed_id) -> pd.Series:
    """
    Cosine similarity of every APS author to the seed scientist in the PCA space (the embedding is L2-normalized, so
    the cosine is the dot product), indexed by id_author_oa, without the seed itself.
    """
    embedding = pca_model.embedding_ if pca_model.embedding_l2_normalized_ else \
        pca_model.embedding_ / np.linalg.norm(pca_model.embedding_, axis=1, keepdims=True)
    sims = pd.Series(embedding @ embedding[pca_model.index_of(seed_id)], index=pd.Index(pca_model.ids, name='id_author_oa'))
    return sims.drop(seed_id)


def get_similarity_metrics(sims: pd.Series) -> dict:
    """
    The similarity to the seed in each metric of TWINS_SIMILARITY_METRICS: the cosine, and its percentile rank among
    all APS authors (0-100).
    """
    return {constants.TWINS_SIMILARITY_COSINE: sims, constants.TWINS_SIMILARITY_PERCENTILE: sims.rank(pct=True) * 100}


def get_observed_similarity(df_recommendations: pd.DataFrame, sims: pd.Series, seed_id) -> pd.DataFrame:
    """
    Per request: number of recommended scholars found in the PCA space (other than the seed), their mean similarity to
    the seed, and whether the seed itself was recommended. df_recommendations: one model and task_param, one row per
    name and request.
    """
    df = df_recommendations.dropna(subset=['id_author_oa']).astype({'id_author_oa': 'int64'})
    df = df.assign(is_seed=df.id_author_oa == seed_id, similarity=df.id_author_oa.map(sims))
    return df.groupby(constants.REQUEST_COLUMNS).agg(n_scholars=('similarity', 'count'), similarity=('similarity', 'mean'),
                                                     is_seed=('is_seed', 'any')).reset_index()


def get_null_similarity(sims: pd.Series, n: int, n_draws: int, rng) -> np.ndarray:
    """
    Mean similarity of n authors drawn at random (without replacement) from sims, for each of n_draws draws.
    """
    values = sims.to_numpy()
    return np.array([values[rng.choice(len(values), size=n, replace=False)].mean() for _ in range(n_draws)])


def get_twins_similarity(df_llm_authors: pd.DataFrame, pca_model, twins_seed_ids: dict, k: int = constants.REFERENCE_TWINS_K,
                         n_draws: int = constants.TWINS_SIMILARITY_N_DRAWS, seed: int = constants.BOOTSTRAP_SEED) -> pd.DataFrame:
    """
    Per similarity metric (TWINS_SIMILARITY_METRICS), model and twins seed (task_param): the mean (and run-to-run
    standard deviation) over requests of the mean similarity of the recommended scholars to the seed, and, for each null
    set (REFERENCE_ALL_APS, REFERENCE_ELIGIBLE), the mean and the BOOTSTRAP_CI_LEVEL range of the mean similarity of
    random sets as large as a typical request (median number of recommended scholars per request), and the share of
    these random sets below the observed mean.
    """
    rng = np.random.default_rng(seed)
    tail = (1 - constants.BOOTSTRAP_CI_LEVEL) / 2
    df_twins = df_llm_authors.query("task_name == @constants.EXPERIMENT_TASK_TWINS and task_param in @twins_seed_ids")
    rows = []
    for task_param, seed_id in twins_seed_ids.items():
        pool = bias.get_twins_reference_pool(pca_model, seed_id, k)
        for metric, sims in get_similarity_metrics(get_similarity_to_seed(pca_model, seed_id)).items():
            null_sets = {constants.REFERENCE_ALL_APS: sims, constants.REFERENCE_ELIGIBLE: sims.loc[pool]}
            for model, df_model in df_twins.query("task_param == @task_param").groupby('model'):
                df_requests = get_observed_similarity(df_model, sims, seed_id).query("n_scholars > 0")
                if df_requests.empty:
                    continue
                observed = df_requests.similarity.mean()
                n = int(df_requests.n_scholars.median())
                row = {'metric': metric, 'model': model, 'task_param': task_param, 'n_requests': len(df_requests),
                       'n_scholars_median': n, 'share_requests_with_seed': df_requests.is_seed.mean(),
                       constants.REFERENCE_OBSERVED: observed, f'{constants.REFERENCE_OBSERVED}_std': df_requests.similarity.std()}
                for label, null_sims in null_sets.items():
                    null = get_null_similarity(null_sims, n, n_draws, rng)
                    row.update({label: null.mean(), f'{label}_low': np.quantile(null, tail), f'{label}_high': np.quantile(null, 1 - tail),
                                f'{label}_share_below_observed': (null < observed).mean()})
                rows.append(row)
    return pd.DataFrame(rows)
