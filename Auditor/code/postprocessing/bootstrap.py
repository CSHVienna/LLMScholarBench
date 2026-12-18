"""
Bootstrap uncertainty intervals for statistics of the LLM recommendations: the data are resampled with replacement and
the statistic is recomputed on every resample. Two resampling units: the requests within each model x task_param
(resample_requests), or the prompts (task_params) within each task (resample_prompts), the unit for per-model
summaries, since repeated requests of the same prompt are not independent. Other sources of uncertainty (e.g. the
correction matrices estimated from annotated authors) are resampled together through per-replicate arguments.
"""
import numpy as np
from joblib import Parallel, delayed, effective_n_jobs

from libs import constants
from libs import io


def resample_requests(df_llm_authors, rng):
    """
    One bootstrap sample of the recommendations: the requests (REQUEST_COLUMNS) of each model x task_param drawn with
    replacement, with all their recommended authors. A request drawn several times counts as several requests: each draw
    gets its own time (time + BOOTSTRAP_DRAW_SEPARATOR + draw).
    """
    requests = df_llm_authors[constants.REQUEST_COLUMNS].drop_duplicates()
    groups = requests.groupby(['model', 'task_name', 'task_param'], observed=True).indices.values()
    drawn = requests.iloc[np.concatenate([rng.choice(g, len(g)) for g in groups])].assign(draw=lambda d: np.arange(len(d)))
    df = drawn.merge(df_llm_authors, on=constants.REQUEST_COLUMNS)
    df['time'] = df['time'].astype(str) + constants.BOOTSTRAP_DRAW_SEPARATOR + df.pop('draw').astype(str)
    return df


def resample_prompts(prompt_tables, rng):
    """
    One bootstrap sample of the prompts: the task_params of each task drawn with replacement, the same draw for every
    model and every table, so that contrasts between models are paired. prompt_tables: {key: DataFrame with one row per
    model x task_param (x label), with task_name and task_param as columns or index levels}. A prompt drawn several times
    counts as several prompts: each draw gets its own task_param (task_param + BOOTSTRAP_DRAW_SEPARATOR + draw).
    """
    def flat(df):
        return df.reset_index() if any(name is not None for name in df.index.names) else df

    prompts = io.pd.concat([flat(df)[['task_name', 'task_param']] for df in prompt_tables.values()]).drop_duplicates()
    groups = prompts.groupby('task_name', observed=True).indices.values()
    drawn = prompts.iloc[np.concatenate([rng.choice(g, len(g)) for g in groups])].assign(draw=lambda d: np.arange(len(d)))

    def resample(df):
        index = [name for name in df.index.names if name is not None]
        df = drawn.merge(flat(df), on=['task_name', 'task_param'])
        df['task_param'] = df['task_param'].astype(str) + constants.BOOTSTRAP_DRAW_SEPARATOR + df.pop('draw').astype(str)
        return df.set_index(index) if index else df

    return {key: resample(df) for key, df in prompt_tables.items()}


def get_bootstrap_replicates(statistic, data, resample=resample_requests, n_boot=constants.BOOTSTRAP_N,
                             seed=constants.BOOTSTRAP_SEED, n_jobs=constants.BOOTSTRAP_N_JOBS, replicate_kwargs=None, **kwargs):
    """
    statistic(resample(data, rng), **kwargs), a DataFrame, on n_boot resamples (resample_requests: data are the
    recommendations; resample_prompts: data are per-prompt tables), in parallel. replicate_kwargs: {argument: sequence of at least n_boot values}, one value per replicate (e.g. resampled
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
