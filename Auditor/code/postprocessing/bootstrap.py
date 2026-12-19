"""
Bootstrap uncertainty intervals for statistics of the LLM recommendations: the recommendations are resampled with
replacement and the statistic is recomputed on every resample. The prompts are fixed conditions of the design, so they
are never resampled; two resampling units: the requests within each prompt (resample_requests), or the days of the
experiment, with all their requests and the same days for every prompt and model (resample_dates), which respects the
dependence between requests made on the same day and pairs the comparisons between models. Other sources of uncertainty
(e.g. the correction matrices estimated from annotated authors) are resampled together through per-replicate arguments.
"""
import numpy as np
from joblib import Parallel, delayed, effective_n_jobs

from libs import constants
from libs import io


def resample_clusters(df_llm_authors, rng, clusters, strata, label):
    """
    One bootstrap sample of the recommendations: the clusters (unique values of the columns clusters) of each stratum
    (unique values of the columns strata; [] for a single stratum) drawn with replacement, with all their recommended
    authors. A cluster drawn several times counts as several: each draw gets its own label (label + BOOTSTRAP_DRAW_SEPARATOR
    + draw).
    """
    units = df_llm_authors[strata + clusters].drop_duplicates()
    groups = units.groupby(strata, observed=True).indices.values() if strata else [np.arange(len(units))]
    drawn = units.iloc[np.concatenate([rng.choice(g, len(g)) for g in groups])].assign(draw=lambda d: np.arange(len(d)))
    df = drawn.merge(df_llm_authors, on=strata + clusters)
    df[label] = df[label].astype(str) + constants.BOOTSTRAP_DRAW_SEPARATOR + df.pop('draw').astype(str)
    return df


def resample_requests(df_llm_authors, rng):
    """
    resample_clusters with the requests of each prompt (model x task_param) as clusters.
    """
    runs = [c for c in constants.REQUEST_COLUMNS if c not in constants.PROMPT_COLUMNS]
    return resample_clusters(df_llm_authors, rng, runs, constants.PROMPT_COLUMNS, 'time')


def resample_dates(df_llm_authors, rng):
    """
    resample_clusters with the days of the experiment as clusters, the same for every prompt and model.
    """
    return resample_clusters(df_llm_authors, rng, ['date'], [], 'date')


def get_bootstrap_replicates(statistic, data, resample=resample_requests, n_boot=constants.BOOTSTRAP_N,
                             seed=constants.BOOTSTRAP_SEED, n_jobs=constants.BOOTSTRAP_N_JOBS, replicate_kwargs=None, **kwargs):
    """
    statistic(resample(data, rng), **kwargs), a DataFrame, on n_boot resamples of the recommendations data
    (resample_requests or resample_dates), in parallel. replicate_kwargs: {argument: sequence of at least n_boot values}, one value per replicate (e.g. resampled
    correction matrices, from get_replicates), so that several sources of uncertainty are resampled together.
    Returns the statistics stacked with an outer index level BOOTSTRAP_REPLICATE.
    """
    replicate_kwargs = replicate_kwargs or {}
    seeds = np.random.SeedSequence(seed).spawn(n_boot)

    def run(replicates):
        return [statistic(resample(data, np.random.default_rng(seeds[b])), **kwargs,
                          **{argument: values[b] for argument, values in replicate_kwargs.items()}) for b in replicates]

    chunks = np.array_split(np.arange(n_boot), effective_n_jobs(n_jobs))
    results = Parallel(n_jobs=n_jobs)(delayed(run)(chunk) for chunk in chunks)
    return io.pd.concat([r for chunk in results for r in chunk], keys=range(n_boot), names=[constants.BOOTSTRAP_REPLICATE])


def get_replicates(df_by_key, n_boot=constants.BOOTSTRAP_N):
    """
    {key: DataFrame with an outer index level BOOTSTRAP_REPLICATE} -> [{key: replicate b} for b < n_boot], to pass as
    replicate_kwargs to get_bootstrap_replicates.
    """
    return [{key: df.xs(b, level=constants.BOOTSTRAP_REPLICATE) for key, df in df_by_key.items()} for b in range(n_boot)]


def get_bootstrap_ci(df_replicates, level=constants.BOOTSTRAP_CI_LEVEL):
    """
    Percentile interval of every value over the replicates (output of get_bootstrap_replicates): (lower, upper), two
    DataFrames with the statistic's index and columns.
    """
    grouped = df_replicates.groupby(level=list(range(1, df_replicates.index.nlevels)), sort=False)
    alpha = (1 - level) / 2
    return grouped.quantile(alpha), grouped.quantile(1 - alpha)


def save_bootstrap_ci(estimate, ci, fn):
    """
    Saves the estimate and its interval ci = (lower, upper) (get_bootstrap_ci) in long format: one row per value, with
    the estimate's index levels, 'column', and the columns estimate, ci_low, ci_high.
    """
    df = io.pd.concat({'estimate': estimate.stack(future_stack=True), 'ci_low': ci[0].stack(future_stack=True),
                       'ci_high': ci[1].stack(future_stack=True)}, axis=1)
    io.save_csv(df.rename_axis(index=[*estimate.index.names, 'column']), fn)


def read_bootstrap_ci(fn):
    """
    Interval saved by save_bootstrap_ci, as (lower, upper) DataFrames with the estimate's index and columns, the form
    the plot functions take; None if the file does not exist (run postprocessing/batch_bootstrap.py).
    """
    if not io.exists(fn):
        io.printf(f"No bootstrap intervals in {fn}: run postprocessing/batch_bootstrap.py")
        return None
    df = io.read_csv(fn)
    df = df.set_index(list(df.columns[:-3]))
    return tuple(df[bound].unstack('column') for bound in ['ci_low', 'ci_high'])
