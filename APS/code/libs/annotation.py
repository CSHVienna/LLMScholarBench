"""
Evaluation of the inferred demographic labels against manual annotations (notebooks/aps_demographics_evaluation.ipynb):
correction and misclassification matrices, and their bootstrap replicates. Annotated authors carry the inferred label
in pred_{task} and the perceived (name-only) label in name_{task}.
"""
import numpy as np
import pandas as pd


def resample_within_strata(df, strata, rng):
    """
    One bootstrap sample of df: rows drawn with replacement within each stratum (columns strata), so that stratum sizes,
    and hence post-stratification weights, stay fixed.
    """
    groups = df.groupby(strata).indices.values()
    return df.iloc[np.concatenate([rng.choice(g, len(g)) for g in groups])].reset_index(drop=True)


def get_correction_matrix(df, task, order, weight=None):
    """
    P(perceived | inferred), for the inverse matrix method (Marshall 1990): rows = inferred, columns = perceived, each
    row sums to 1. Authors weighted by df[weight] (e.g. post-stratification weights), unweighted if None.
    order: labels in display order.
    """
    w = df[weight].to_numpy() if weight else np.ones(len(df))
    m = pd.crosstab(df[f'pred_{task}'].to_numpy(), df[f'name_{task}'].to_numpy(), values=w, aggfunc='sum',
                    normalize='index').fillna(0)
    labels = [l for l in order if l in m.index or l in m.columns]
    return m.reindex(index=[l for l in labels if l in m.index], columns=labels, fill_value=0).rename_axis(index='inferred', columns=None)


def get_correction_matrices(df, task, order, weight):
    """
    Unweighted and weighted (by df[weight]) correction matrices (get_correction_matrix), stacked with an outer index
    level 'kind'.
    """
    return pd.concat({'unweighted': get_correction_matrix(df, task, order),
                      'weighted': get_correction_matrix(df, task, order, weight)}, names=['kind', 'inferred'])


def get_joint_label_shares(df, task, order, weight):
    """
    Weighted share of authors with each inferred (rows) and perceived (columns) label, in display order.
    """
    joint = pd.crosstab(df[f'pred_{task}'].to_numpy(), df[f'name_{task}'].to_numpy(), values=df[weight].to_numpy(),
                        aggfunc='sum').fillna(0)
    return joint.reindex(index=[l for l in order if l in joint.index], columns=[l for l in order if l in joint.columns],
                         fill_value=0).rename_axis(index='inferred', columns=None)


def get_misclassification_matrix(joint, merge=None):
    """
    P(inferred | perceived), for the matrix method (Barron 1977): rows = inferred, columns = perceived, each column sums
    to 1. joint: output of get_joint_label_shares. merge: {perceived label: merged label}, for perceived labels the
    tool does not tell apart (near-identical columns make the matrix close to singular).
    """
    if merge:
        joint = joint.T.groupby(lambda l: merge.get(l, l), sort=False).sum().T
    return joint / joint.sum()


def get_bootstrap_matrices(df, matrix_fn, strata, n_boot, rng):
    """
    matrix_fn(df) on n_boot resamples of the annotated authors (resample_within_strata), aligned to matrix_fn(df)
    (labels absent from a resample get 0). Returns the matrices stacked with an outer index level 'replicate'.
    """
    point = matrix_fn(df)
    replicates = [matrix_fn(resample_within_strata(df, strata, rng)).reindex_like(point).fillna(0) for _ in range(n_boot)]
    return pd.concat(replicates, keys=range(n_boot), names=['replicate'])

