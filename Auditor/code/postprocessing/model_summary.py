"""
Per-model summaries of the key measures (author factuality, representation ratios, popularity differences), computed
from per-prompt tables (one row per model x task_param), for the weighting check (task_params weighted by their valid
requests, as in Figs. 6-7, or equally) and the day-resampled intervals (bootstrap.resample_dates) of postprocessing/
batch_bootstrap.py --analysis dates.
"""
from libs import constants
from libs import io
from libs import responses
from postprocessing import bias
from postprocessing import factuality


def read_prompt_tables(factuality_dir, metadata_dir):
    """
    Per-prompt tables of the summarized measures: {PROMPT_TABLE_FACTUALITY: author factuality, attribute: shares of
    get_reference_population_shares, PROMPT_TABLE_PROMINENCE: values of get_prominence_reference_values}; the last two
    saved in metadata_dir by postprocessing/batch_reference_populations.py.
    """
    return {constants.PROMPT_TABLE_FACTUALITY: factuality.get_author_factuality_by_prompt(responses.read_recommendations(factuality_dir)),
            **bias.read_reference_population_shares(metadata_dir),
            constants.PROMPT_TABLE_PROMINENCE: bias.read_prominence_reference_values(metadata_dir)}


def get_prompt_tables(df_authors, prompt_tables, stats):
    """
    The per-prompt tables of read_prompt_tables with the observed side recomputed from the recommendations df_authors
    (e.g. a bootstrap resample): author factuality, observed shares and their number of requests
    (bias.get_observed_shares), observed prominence and its number of recommendations (bias.get_observed_prominence, with
    stats from bias.get_prominence_stats). The references, which do not depend on the recommendations shown in the SI
    summaries (all APS, eligible, eligible elite), are kept from prompt_tables; prompts without recommendations are dropped.
    """
    keys = constants.PROMPT_COLUMNS
    tables = {constants.PROMPT_TABLE_FACTUALITY: factuality.get_author_factuality_by_prompt(df_authors)}
    for attribute in constants.REFERENCE_GROUPS:
        reference = prompt_tables[attribute]
        observed = bias.get_observed_shares(df_authors, attribute).reset_index().astype({c: str for c in keys + [attribute]})
        tables[attribute] = (reference.drop(columns=[constants.REFERENCE_OBSERVED, constants.REFERENCE_N_REQUESTS])
                             .join(observed.set_index(reference.index.names), how='inner')[reference.columns])
    reference = prompt_tables[constants.PROMPT_TABLE_PROMINENCE]
    observed_columns = [constants.REFERENCE_OBSERVED, 'n_recommendations']
    observed = bias.get_observed_prominence(df_authors, stats).astype({c: str for c in keys})
    tables[constants.PROMPT_TABLE_PROMINENCE] = (reference.drop(columns=observed_columns)
                                                 .merge(observed, on=['prominence'] + keys)[reference.columns])
    return tables


def get_model_summary(prompt_tables, equal_weight=False):
    """
    Per model, and mean over models (REFERENCE_MEAN_LABEL): author factuality (mean over the model's requests), the
    representation ratios of each demographic group (bias.get_reference_ratio_summary) and the popularity differences of
    each prominence metric (bias.get_prominence_difference_summary). Task_params are weighted by their number of valid
    requests (recommendations, for popularity), as in Figs. 5-7, or equally (equal_weight).
    Returns rows (measure, group, reference) and one column per model and the mean.
    """
    mean = constants.REFERENCE_MEAN_LABEL
    names = ['measure', 'group', 'reference']

    weight = None if equal_weight else constants.REFERENCE_N_REQUESTS
    df_fact = prompt_tables[constants.PROMPT_TABLE_FACTUALITY]
    fact = df_fact.groupby('model').apply(lambda d: bias.get_weighted_mean(d, [constants.SUMMARY_FACTUALITY], weight))[constants.SUMMARY_FACTUALITY]
    fact[mean] = fact.mean()
    fact = fact.to_frame().T.set_axis(io.pd.MultiIndex.from_tuples([(constants.SUMMARY_FACTUALITY, constants.SUMMARY_NO_LEVEL, constants.SUMMARY_NO_LEVEL)], names=names))

    ratios = bias.get_reference_ratio_summary({attribute: prompt_tables[attribute] for attribute in constants.REFERENCE_GROUPS},
                                              by='model', equal_weight=equal_weight)
    ratios = ratios.rename_axis(columns='reference').stack(future_stack=True).unstack('model').rename_axis(index=names)

    differences = bias.get_prominence_difference_summary(prompt_tables[constants.PROMPT_TABLE_PROMINENCE], by='model', equal_weight=equal_weight)
    differences = (differences.rename_axis(columns='reference').stack(future_stack=True).unstack('model')
                   .assign(measure=constants.SUMMARY_POPULARITY).set_index('measure', append=True)
                   .reorder_levels(['measure', 'prominence', 'reference']).rename_axis(index=names))

    df = io.pd.concat([fact, ratios, differences])
    return df.reindex(columns=[m for m in constants.LLMS + [mean] if m in df.columns])


def get_model_summary_from_recommendations(df_authors, prompt_tables, stats):
    """
    get_model_summary of the per-prompt tables recomputed from the recommendations df_authors (get_prompt_tables): the
    statistic of the day-resampled bootstrap.
    """
    return get_model_summary(get_prompt_tables(df_authors, prompt_tables, stats))


def get_weighting_check(prompt_tables):
    """
    get_model_summary with task_params weighted by their valid requests (WEIGHTING_REQUESTS, as in the figures) and
    equally (WEIGHTING_EQUAL), stacked under an outer index level 'weighting'.
    """
    return io.pd.concat({constants.WEIGHTING_REQUESTS: get_model_summary(prompt_tables),
                         constants.WEIGHTING_EQUAL: get_model_summary(prompt_tables, equal_weight=True)}, names=['weighting'])


def get_si_table(df, rows=constants.SUMMARY_SI_ROWS):
    """
    The key measures (rows: {(measure, group, reference): (column group, column)}) of a summary (get_model_summary, or
    one weighting of get_weighting_check), as one row per model (and the mean over
    models, where given) and one column per measure.
    """
    table = df.loc[list(rows)].dropna(axis=1, how='all').T
    return table.set_axis(io.pd.MultiIndex.from_tuples(list(rows.values())), axis=1)


def format_values(df, rows=constants.SUMMARY_SI_ROWS):
    """
    Values of get_si_table as text, with the decimals of each measure (SUMMARY_SI_DECIMALS, default 2).
    """
    decimals = [constants.SUMMARY_SI_DECIMALS.get(measure, 2) for measure, _, _ in rows]
    return io.pd.DataFrame({column: df[column].map(lambda v: f"{round(v, d) + 0:.{d}f}")
                            for column, d in zip(df.columns, decimals)}, index=df.index)


def format_with_ci(estimate, ci, rows=constants.SUMMARY_SI_ROWS):
    """
    'estimate [lower, upper]' for every value of get_si_table, with ci = (lower, upper) as get_si_table of each bound;
    SUMMARY_NO_LEVEL where the estimate is missing.
    """
    value, lower, upper = (format_values(df.reindex_like(estimate), rows) for df in [estimate, *ci])
    return (value + ' [' + lower + ', ' + upper + ']').where(estimate.notna(), constants.SUMMARY_NO_LEVEL)


def get_largest_ci_deviation(estimate, ci):
    """
    Per column of get_si_table (estimate, and ci = (lower, upper) in the same form): the largest distance between an
    estimate and the bounds of its interval, over models and the mean.
    """
    lower, upper = (df.reindex_like(estimate) for df in ci)
    return io.pd.concat([estimate - lower, upper - estimate]).max()


def format_weighting_check(df_weighting, rows=constants.SUMMARY_SI_ROWS):
    """
    'requests / equal' for every value of get_si_table of the two weightings of get_weighting_check.
    """
    by_requests, equal = (get_si_table(df_weighting.xs(w, level='weighting'), rows) for w in [constants.WEIGHTING_REQUESTS, constants.WEIGHTING_EQUAL])
    return (format_values(by_requests, rows) + ' / ' + format_values(equal, rows)).where(by_requests.notna(), constants.SUMMARY_NO_LEVEL)


def to_latex(table):
    """
    A formatted SI table as a LaTeX tabular: models as the paper macros (LLMS_LATEX), grouped column headers, intervals in
    a smaller font, and the mean over models (if any) below a rule.
    """
    table = table.rename(index=constants.LLMS_LATEX).rename_axis(index=None)
    table = table.map(lambda text: text.replace(' [', ' {\\scriptsize [').replace(']', ']}'))
    latex = table.to_latex(escape=False, column_format='l' + 'c' * table.shape[1], multicolumn=True, multicolumn_format='c')
    mean = constants.LLMS_LATEX[constants.REFERENCE_MEAN_LABEL]
    return latex.replace(f"\n{mean} &", f"\n\\midrule\n{mean} &")   # the mean over models below a rule
