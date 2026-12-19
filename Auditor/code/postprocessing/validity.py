"""
Validity per model and task parameter (Appendix B.1): the share of requests with at least one usable attempt (a valid or
verbose JSON list of names; valid_attempt in the summaries of preprocessing/batch_valid_answers.py). Per task, these
counts are the usable requests of Table B.1.
"""
import pandas as pd

from libs import constants
from libs import helpers


def get_usable_share_by_prompt(df_summary: pd.DataFrame) -> pd.DataFrame:
    """
    Per model and task_param: number of requests sent and share of them with a usable attempt. df_summary: all
    attempts of all requests (results/summaries/experiments_{model}.csv).
    """
    df_requests = df_summary.groupby(constants.REQUEST_COLUMNS).valid_attempt.any().reset_index()
    return df_requests.groupby(constants.PROMPT_COLUMNS).valid_attempt.agg(n_requests='size', share_usable='mean').reset_index()


def get_validity_table(df_usable: pd.DataFrame) -> pd.DataFrame:
    """
    The usable shares (get_usable_share_by_prompt) as an SI table like the other per-parameter tables: one row per
    task parameter (EXPERIMENT_TASK_PARAMS_ORDER_EXPANDED), one column per model (LLMS), with row and column means.
    """
    df = df_usable.assign(value=df_usable.share_usable.map('{:.2f}'.format))
    table = df.pivot(index=['task_name', 'task_param'], columns='model', values='value').reindex(columns=constants.LLMS)
    order = {param: i for i, param in enumerate(constants.EXPERIMENT_TASK_PARAMS_ORDER_EXPANDED)}
    table = table.reset_index().sort_values('task_param', key=lambda s: s.map(order)).fillna('-').reset_index(drop=True)
    return helpers.add_mean_values_rows_columns_of_pivot(table)
