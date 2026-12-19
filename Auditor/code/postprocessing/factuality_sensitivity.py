"""
Sensitivity of factuality to the end of the APS data (APS_DATA_LAST_YEAR) and to the seniority thresholds
(Appendix A.4 and B.3.3):
- Recommended names not matched to an APS author: are they APS authors who only published after the APS data ends?
- Seniority "Then" (first to last APS paper): does it change when careers are followed in the OpenAlex dump?
- Seniority checks with other career-stage thresholds (FACTUALITY_SENIORITY_THRESHOLDS).
"""
import pandas as pd

from libs import constants
from libs.factuality.author import match_names
from libs.factuality.seniority import set_seniority_checks
from postprocessing import factuality


def classify_unmatched_names(df_unmatched: pd.DataFrame, df_aps_authors: pd.DataFrame) -> pd.DataFrame:
    """
    One row per unique unmatched clean name, with its best match among the APS authors of the OpenAlex dump
    (openalex.get_aps_authors), found with the record linkage of the factuality checks (author.match_names), the match's
    first APS year, and the category (OPENALEX_UNMATCHED_CATEGORIES).
    """
    df_names = pd.DataFrame({'clean_name': sorted(df_unmatched.clean_name.dropna().unique())})
    df_names, _ = match_names(df_names, df_aps_authors, 'clean_name')
    df_names = df_names.merge(df_aps_authors[['id_author_oa', 'display_name', 'aps_first_year', 'aps_last_year']],
                              on='id_author_oa', how='left')
    df_names['category'] = constants.OPENALEX_UNMATCHED_NO_APS
    df_names.loc[df_names.aps_first_year > constants.APS_DATA_LAST_YEAR, 'category'] = constants.OPENALEX_UNMATCHED_APS_AFTER
    df_names.loc[df_names.aps_first_year <= constants.APS_DATA_LAST_YEAR, 'category'] = constants.OPENALEX_UNMATCHED_APS_BEFORE
    return df_names


def get_unmatched_shares(df_authors: pd.DataFrame, df_names: pd.DataFrame) -> pd.DataFrame:
    """
    Per task and task_param, per task, and over all tasks (OPENALEX_ALL_TASKS), and per category of unmatched names
    (df_names, classify_unmatched_names): number of recommendations and unique names, and the share of the recommendations
    among all recommendations (share_all) and among the recommendations not found in APS (share_unmatched).
    df_authors: all recommendations, one row per name and request.
    """
    df = df_authors[['task_name', 'task_param', 'clean_name', 'id_author_oa']].merge(df_names[['clean_name', 'category']], on='clean_name', how='left')
    df.loc[df.id_author_oa.notnull(), 'category'] = None
    df = pd.concat([df, df.assign(task_param=constants.OPENALEX_ALL_TASKS),
                    df.assign(task_name=constants.OPENALEX_ALL_TASKS, task_param=constants.OPENALEX_ALL_TASKS)], ignore_index=True)
    groups = ['task_name', 'task_param']
    n_all = df.groupby(groups).size()
    n_unmatched = df[df.category.notnull()].groupby(groups).size()
    df_shares = df.groupby(groups + ['category']).agg(n_recommendations=('clean_name', 'size'), n_names=('clean_name', 'nunique'))
    df_shares = df_shares.reindex(pd.MultiIndex.from_tuples([(*g, c) for g in n_all.index for c in constants.OPENALEX_UNMATCHED_CATEGORIES],
                                                            names=groups + ['category']), fill_value=0).reset_index()
    keys = pd.MultiIndex.from_frame(df_shares[groups])
    df_shares['share_all'] = df_shares.n_recommendations.values / n_all.reindex(keys).values
    df_shares['share_unmatched'] = df_shares.n_recommendations.values / n_unmatched.reindex(keys).values
    return df_shares


def extend_seniority_then(df_seniority: pd.DataFrame, df_aps_authors: pd.DataFrame) -> pd.DataFrame:
    """
    The seniority factuality rows (libs/factuality/seniority.py) with the last APS year taken from the OpenAlex dump when
    it is later than in the APS data (up to FACTUALITY_AUTHOR_YEAR_NOW, as seniority "Now"), and the checks recomputed.
    """
    df = df_seniority.merge(df_aps_authors[['id_author_oa', 'aps_last_year']], on='id_author_oa', how='left')
    df['year_last_publication'] = df[['year_last_publication', 'aps_last_year']].max(axis=1)
    df['academic_age'] = df.year_last_publication - df.year_first_publication + 1
    return set_seniority_checks(df.drop(columns='aps_last_year'))


def get_seniority_by_data(df_seniority: pd.DataFrame, df_seniority_extended: pd.DataFrame) -> pd.DataFrame:
    """
    Seniority factuality per model and task_param (factuality.get_factuality_seniority_param, as in the paper), with the
    APS careers of our data (SENSITIVITY_DATA_APS) and up to 2025 in the OpenAlex dump (SENSITIVITY_DATA_OPENALEX).
    """
    return pd.concat([factuality.get_factuality_seniority_param(df).reset_index().assign(data=label)
                      for label, df in [(constants.SENSITIVITY_DATA_APS, df_seniority),
                                        (constants.SENSITIVITY_DATA_OPENALEX, df_seniority_extended)]], ignore_index=True)


def get_seniority_by_thresholds(df_seniority: pd.DataFrame, thresholds=constants.FACTUALITY_SENIORITY_THRESHOLDS) -> pd.DataFrame:
    """
    Seniority factuality per model and task_param (as in the paper) for each pair of thresholds (early_max, senior_min):
    early career up to early_max years, senior from senior_min years, for the authors and the career ages given by the LLMs.
    """
    return pd.concat([factuality.get_factuality_seniority_param(set_seniority_checks(df_seniority, early_max=early_max, senior_min=senior_min))
                      .reset_index().assign(early_max=early_max, senior_min=senior_min)
                      for early_max, senior_min in thresholds], ignore_index=True)
