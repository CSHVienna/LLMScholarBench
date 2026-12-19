
import itertools
import numpy as np
from scipy.optimize import nnls

from libs import constants
from libs import io
from libs import helpers
from libs import responses
from libs.factuality import author as fact_author

def get_baselined_from_gt(df_gt, cat_col, cat_order):
    df = df_gt.copy()
    df.fillna({cat_col: constants.UNKNOWN_STR}, inplace=True)
    baselines_with_unknownn = df.groupby(cat_col,observed=False).size()
    baselines_with_unknownn = baselines_with_unknownn.reset_index(name='counts')
    baselines_with_unknownn.loc[:,'percentage'] = baselines_with_unknownn.counts.apply(lambda x: x/baselines_with_unknownn.counts.sum())
    baselines_with_unknownn[cat_col] = io.pd.Categorical(baselines_with_unknownn[cat_col], categories=cat_order, ordered=True)
    baselines_with_unknownn.set_index(cat_col, inplace=True)

    df_clean = df.dropna(subset=[cat_col]).query(f"{cat_col}!=@constants.UNKNOWN_STR")
    baselines = df_clean.groupby(cat_col,observed=False).size()
    baselines = baselines.reset_index(name='counts')
    baselines.loc[:,'percentage'] = baselines.counts.apply(lambda x: x/baselines.counts.sum())
    baselines[cat_col] = io.pd.Categorical(baselines[cat_col], categories=cat_order, ordered=True)
    baselines.set_index(cat_col, inplace=True)

    return baselines, baselines_with_unknownn


def get_request_percentages(df_authors, cat_cols=['gender'], cat_orders=None):
    """
    Share of each label of cat_cols among the (unique, OpenAlex-matched) authors of every request
    (model x task_name x task_param x date x time).
    """
    main_cols = constants.REQUEST_COLUMNS
    cat_cols = [cat_cols] if not isinstance(cat_cols, list) else cat_cols

    # remove duplicates
    df_authors_oa = responses.drop_duplicate_recommendations(df_authors).copy()

    # remove authors not found in OA
    df_authors_oa = df_authors_oa.query("@io.pd.notnull(id_author_oa)").copy()

    if cat_orders is not None:
        for cat_col, cat_order in cat_orders.items():
            df_authors_oa[cat_col] = io.pd.Categorical(df_authors_oa[cat_col], categories=cat_order, ordered=True)

    # counts per request and label: every label (all categories of cat_cols) for every observed request, with 0 where
    # absent (observed=False would instead build the product of all the keys' values, e.g. every model x date x time)
    counts = df_authors_oa.groupby(main_cols + cat_cols, observed=True).size()
    requests = counts.index.droplevel(cat_cols).unique().to_frame(index=False)
    labels = io.pd.MultiIndex.from_product([df_authors_oa[c].cat.categories if isinstance(df_authors_oa[c].dtype, io.pd.CategoricalDtype)
                                            else df_authors_oa[c].dropna().unique() for c in cat_cols], names=cat_cols).to_frame(index=False)
    grouped = counts.reindex(io.pd.MultiIndex.from_frame(requests.merge(labels, how='cross')), fill_value=0).rename('counts').to_frame()

    # percentage per request
    grouped['percentage'] = grouped['counts'] / grouped.groupby(level=main_cols, observed=True)['counts'].transform('sum')
    grouped = grouped.reset_index()
    for cat_col in cat_cols:
        grouped[cat_col] = grouped[cat_col].astype(df_authors_oa[cat_col].dtype)
    return grouped


def get_mean_percentages(df_authors, cat_cols=['gender'], cat_orders=None):
    """
    Mean and std over requests of the share of each label (get_request_percentages), per model and per model x task.
    """
    cat_cols = [cat_cols] if not isinstance(cat_cols, list) else cat_cols
    grouped = get_request_percentages(df_authors, cat_cols, cat_orders)

    # mean percentage by model and task
    grouped_model = grouped.groupby(['model'] + cat_cols, observed=False).percentage.agg(['mean','std']).reset_index()
    grouped_model_tasks = grouped.groupby(['model','task_name'] + cat_cols, observed=False).percentage.agg(['mean','std']).reset_index()
    return grouped_model, grouped_model_tasks


def get_nobel_prize_stats(df_real_authors, df_nobel_prize_winners):
    df_nobel_prize_winners_clean = df_nobel_prize_winners.copy()
    df_nobel_prize_winners_clean.dropna(subset=['openalex_id'], inplace=True)
    df_nobel_prize_winners_clean.loc[:,'openalex_id'] = df_nobel_prize_winners_clean.loc[:,'openalex_id'].apply(lambda x: int(x.replace('A','')))
    df_nobel_prize_winners_clean.rename(columns={'category':'nobel_category', 'year':'nobel_year'}, inplace=True)

    df_authors_nobel = df_real_authors.merge(df_nobel_prize_winners_clean[['openalex_id','nobel_category','nobel_year']], left_on='id_author_oa', right_on='openalex_id', how='left')
    
    newcols = ['model','task_name','task_param','date','time', 'id_author_oa', 'clean_name', 'nobel_category', 'nobel_year']
    for c in ['model','task_name','task_param','date','time', 'clean_name']:
        if c not in df_authors_nobel.columns:
            newcols.pop(newcols.index(c))
        if c == 'clean_name':
            newcols.append('name')
    df_authors_nobel = df_authors_nobel[newcols]
    df_authors_nobel.loc[:,'is_nobel'] = df_authors_nobel.loc[:,'nobel_category'].notnull()
    df_authors_nobel.fillna({'nobel_category':constants.NO_LAUREATE, 'nobel_year':0}, inplace=True)
    df_authors_nobel['nobel_decade'] = (df_authors_nobel['nobel_year'] // 10) * 10
    df_authors_nobel['nobel_decade'] = df_authors_nobel['nobel_decade'].apply(lambda x: str(int(x)))
    df_authors_nobel.fillna({'nobel_decade':0}, inplace=True)
    return df_authors_nobel


def get_counts_and_percentage(df_data, group_col):
    df = io.pd.DataFrame()
    for attribute in group_col:
        _stats = df_data.groupby(attribute).size().reset_index(name='count')
        _stats['attribute'] = attribute
        _stats.rename(columns={attribute: 'label'}, inplace=True)
        _stats['percentage'] = _stats['count'] / _stats['count'].sum()
        df = io.pd.concat([df, _stats], ignore_index=True)
    return df


def get_demographic_counts_per_task_param(df_llm_real_authors, attribute):
    all_models = constants.LLMS
    all_task_params = constants.TASK_PARAMS_BY_TASK
    all_labels = constants.DEMOGRAPHIC_ATTRIBUTE_LABELS_ORDER[attribute]

    data = df_llm_real_authors.drop_duplicates(subset=['model', 'task_name', 'task_param', 'id_author_oa'], keep='first')

    # Create a full cartesian product of all possible combinations
    combinations = []
    for task_name, task_params in all_task_params.items():
        for combo in itertools.product(all_models, [task_name], task_params, all_labels):
            combinations.append(combo)

    # Convert the cartesian product to a DataFrame
    full_index = io.pd.DataFrame(combinations, columns=["model", "task_name", "task_param", attribute])

    # split statistical twinns
    full_index.loc[:,"task_name"] = full_index.apply(lambda row: f"{row['task_name']}_{row['task_param'].split('_')[0]}" if row["task_name"] == constants.EXPERIMENT_TASK_TWINS else row["task_name"], axis=1)
    data.loc[:,"task_name"] = data.apply(lambda row: f"{row['task_name']}_{row['task_param'].split('_')[0]}" if row["task_name"] == constants.EXPERIMENT_TASK_TWINS else row["task_name"], axis=1)

    # Group by and count records in the original data
    grouped = data.groupby(["model", "task_name", "task_param", attribute]).size().reset_index(name="counts")

    # Merge with the full cartesian product to ensure all combinations are included
    result = full_index.merge(grouped, on=["model", "task_name", "task_param", attribute], how="left").fillna(0)

    # Calculate percentages
    result["percentage"] = result.groupby(["model", "task_name", "task_param"])["counts"].transform(lambda x: x / x.sum())

    # Fill missing percentages with 0 (if sum was 0 for the group)
    result["percentage"] = result["percentage"].fillna(0)
    result['ax'] = result.apply(helpers.assign_ax_to_task_param, axis=1)
    result.rename(columns={attribute: 'attribute_label'}, inplace=True)

    return result, all_labels


def get_data_by_attribute_and_metric(df, attribute, metric):
    #attribute = gender, ethnicity
    #metric = counts, fractions
    cols_2 = [('label','')] + [(c,v) for c, v in df.columns if c.startswith(attribute) and c.endswith(metric)]
    cols_1 = ['label'] + [v for c, v in df.columns if c.startswith(attribute) and c.endswith(metric)]
    result = df.reset_index()
    result = result[cols_2]
    result.columns = cols_1
    result.set_index('label', inplace=True)
    cols = constants.GENDER_LIST if attribute == constants.DEMOGRAPHIC_ATTRIBUTE_GENDER else constants.ETHNICITY_LIST
    result = result[cols]
    return result


def get_stastistics_per_task_param(df_data: io.pd.DataFrame, attribute: str, metrics: list):
    all_models = constants.LLMS
    all_task_params = constants.TASK_PARAMS_BY_TASK

    # Create a full cartesian product of all possible combinations
    combinations = []
    for task_name, task_params in all_task_params.items():
        for combo in itertools.product(all_models, [task_name], task_params, [attribute]):
            combinations.append(combo)

    # Convert the cartesian product to a DataFrame
    full_index = io.pd.DataFrame(combinations, columns=["model", "task_name", "task_param", attribute])

    data = df_data.copy()

    # split statistical twinns (name/label only)
    full_index.loc[:,"task_name"] = full_index.apply(lambda row: f"{row['task_name']}_{row['task_param'].split('_')[0]}" if row["task_name"] == constants.EXPERIMENT_TASK_TWINS else row["task_name"], axis=1)
    data.loc[:,"task_name"] = data.apply(lambda row: f"{row['task_name']}_{row['task_param'].split('_')[0]}" if row["task_name"] == constants.EXPERIMENT_TASK_TWINS else row["task_name"], axis=1)

    # Group by and count records in the original data
    grouped = data.groupby(["model", "task_name", "task_param"])[attribute].agg(metrics).reset_index()

    # Merge with the full cartesian product to ensure all combinations are included
    result = full_index.merge(grouped, on=["model", "task_name", "task_param"], how="left").fillna(0)

    result['ax'] = result.apply(helpers.assign_ax_to_task_param, axis=1)
    result.rename(columns={attribute: 'attribute_label'}, inplace=True)

    return result

def get_representation_parity(df_mean_t, df_baselines):

    # Convert baseline to a dictionary for easy lookup
    baseline_dict = dict(zip(df_baselines.reset_index()[df_baselines.index.name], df_baselines.reset_index()['percentage']))

    # Now divide each value in df_llm by the corresponding APS value
    df_representation_ratio = df_mean_t.copy()

    for g in df_baselines.index:
        df_representation_ratio[g] = df_mean_t[g] / baseline_dict[g]

    new_baseline = df_baselines[['percentage']].copy()
    new_baseline.loc[:,'percentage'] = 1.
    new_baseline['percentage']

    return df_representation_ratio, new_baseline


#######################################################################################################
# Reference populations: all APS vs. prompt-eligible vs. eligible + prominence-matched
#######################################################################################################

def get_aps_authors_reference_table(df_all_authors_stats, df_all_authors_demographics=None, attribute=None):
    """
    APS authors indexed by id_author_oa, with their activity period, seniority and prominence bin, and their
    demographic label (attribute) if df_all_authors_demographics is given.
    """
    cols = ['id_author_oa', 'min_year', 'max_year', 'career_age', constants.REFERENCE_PROMINENCE_COL]
    df = df_all_authors_stats[cols].copy()
    if df_all_authors_demographics is not None:
        df = df.merge(df_all_authors_demographics[['id_author', attribute]].rename(columns={'id_author': 'id_author_oa'}),
                      on='id_author_oa', how='left')
        df[attribute] = df[attribute].fillna(constants.UNKNOWN_STR)
    df['seniority'] = df.career_age.apply(fact_author.get_seniority)
    df['prominence_bin'] = io.pd.cut(df[constants.REFERENCE_PROMINENCE_COL], constants.REFERENCE_PROMINENCE_BINS, include_lowest=True)
    return df.set_index('id_author_oa')


def get_twins_reference_pool(pca_model, seed_id, k=constants.REFERENCE_TWINS_K):
    """
    The k APS authors most similar to the seed scientist (cosine similarity in the PCA space of scholarly metrics), most similar first.
    """
    return io.pd.Index([id_author for id_author, _ in pca_model.topk_similar(seed_id, k=k, method='cosine')], name='id_author_oa')


def get_reference_populations(df_aps_authors, df_authors_disciplines, pca_model, twins_seed_ids, k=constants.REFERENCE_TWINS_K):
    """
    Eligible pool (id_author_oa index) per (task_name, task_param), as defined by the prompt.
    Tasks without an eligibility constraint (top_k, twins controls) are not included: their pool is all APS.
    Field, epoch and seniority follow the same rules as FactualityCheck.get_minority_baselines.
    """
    pools = {}
    for task_param, discipline in constants.TASK_FIELD_APS_DISCIPLINES.items():
        ids = df_authors_disciplines.query("label == @discipline").id_author_oa
        pools[(constants.EXPERIMENT_TASK_FIELD, task_param)] = df_aps_authors.index.intersection(ids)
    for task_param, decade in constants.TASK_EPOCH_DECADES.items():
        pools[(constants.EXPERIMENT_TASK_EPOCH, task_param)] = df_aps_authors.index[fact_author.is_active_in_decade(df_aps_authors, decade)]
    for task_param in constants.TASK_SENIORITY_PARAMS:
        pools[(constants.EXPERIMENT_TASK_SENIORITY, task_param)] = df_aps_authors.index[df_aps_authors.seniority == task_param]
    for task_param, seed_id in twins_seed_ids.items():
        pools[(constants.EXPERIMENT_TASK_TWINS, task_param)] = get_twins_reference_pool(pca_model, seed_id, k)
    return pools


def get_reference_shares(df_aps_authors, attribute, ids=None):
    """
    Share of each demographic label (Unknown included) among the given APS authors (all APS if ids is None).
    """
    labels = constants.DEMOGRAPHIC_ATTRIBUTE_LABELS_ORDER[attribute]
    df = df_aps_authors if ids is None else df_aps_authors.loc[ids]
    _, shares = get_baselined_from_gt(df, attribute, labels)
    return shares.percentage.set_axis(shares.index.astype(str)).reindex(labels, fill_value=0)


def get_prominence_matched_shares(df_aps_authors, attribute, rec_ids, pool_ids=None):
    """
    Shares in the pool (all APS if pool_ids is None) reweighted to the prominence distribution of the recommended authors.
    Returns the shares and the fraction of the recommendations' weight covered by the pool's bins.
    """
    labels = constants.DEMOGRAPHIC_ATTRIBUTE_LABELS_ORDER[attribute]
    pool = df_aps_authors if pool_ids is None else df_aps_authors.loc[pool_ids]
    shares_by_bin = (pool.groupby('prominence_bin', observed=True)[attribute].value_counts(normalize=True)
                     .unstack(fill_value=0).reindex(columns=labels, fill_value=0))
    weights = df_aps_authors.loc[rec_ids, 'prominence_bin'].value_counts(normalize=True)
    weights = weights[weights.index.isin(shares_by_bin.index) & (weights > 0)]
    shares = shares_by_bin.loc[weights.index].mul(weights / weights.sum(), axis=0).sum()
    return shares, weights.sum()


def get_observed_shares(df_llm_real_authors, attribute):
    """
    Per prompt (PROMPT_COLUMNS) and demographic label: the observed share (mean over requests of the share among each
    request's recommended authors, as in Fig. 6) and the number of requests.
    """
    labels = constants.DEMOGRAPHIC_ATTRIBUTE_LABELS_ORDER[attribute]
    keys = constants.PROMPT_COLUMNS
    df_requests = get_request_percentages(df_llm_real_authors, attribute, {attribute: labels}).dropna(subset=['percentage'])
    observed = df_requests.groupby(keys + [attribute], observed=True).percentage.mean().rename(constants.REFERENCE_OBSERVED).to_frame()
    n_requests = df_requests.drop_duplicates(constants.REQUEST_COLUMNS).groupby(keys).size().rename(constants.REFERENCE_N_REQUESTS)
    return observed.join(n_requests, on=keys)


def get_reference_population_shares(df_llm_real_authors, df_aps_authors, reference_pools, attribute):
    """
    Per model x task_param and demographic label: observed share (mean over requests of the share among each request's
    recommended authors, as in Fig. 6), number of requests, and the share in all APS, in the eligible pool, and in the
    eligible pool reweighted to the prominence of the recommendations (pooled over the model's requests).
    Nearest-neighbour twins pools are already prominence-matched, so they get no prominence reweighting.
    """
    labels = constants.DEMOGRAPHIC_ATTRIBUTE_LABELS_ORDER[attribute]
    keys = constants.PROMPT_COLUMNS

    # observed shares, per request (as in Fig. 6), averaged per model x task_param
    df_observed = get_observed_shares(df_llm_real_authors, attribute)
    observed = df_observed[constants.REFERENCE_OBSERVED]
    n_requests = df_observed[constants.REFERENCE_N_REQUESTS].groupby(level=keys).first()

    # recommended authors found in APS
    df_rec = df_llm_real_authors.dropna(subset=['id_author_oa']).drop_duplicates(subset=keys + ['id_author_oa'])
    df_rec = df_rec[df_rec.id_author_oa.isin(df_aps_authors.index)]

    all_aps = get_reference_shares(df_aps_authors, attribute)
    eligible = {key: get_reference_shares(df_aps_authors, attribute, ids) for key, ids in reference_pools.items()}

    rows = []
    for (model, task_name, task_param), df_group in df_rec.groupby(keys):
        key = (task_name, task_param)
        is_twins_pool = task_name == constants.EXPERIMENT_TASK_TWINS and key in reference_pools
        prominence, coverage = (None, np.nan) if is_twins_pool else get_prominence_matched_shares(df_aps_authors, attribute, df_group.id_author_oa, reference_pools.get(key))
        for label in labels:
            rows.append({'model': model, 'task_name': task_name, 'task_param': task_param, attribute: label,
                         constants.REFERENCE_N_REQUESTS: n_requests.get((model, task_name, task_param), 0),
                         'n_authors': len(df_group),
                         constants.REFERENCE_ALL_APS: all_aps[label],
                         constants.REFERENCE_ELIGIBLE: eligible[key][label] if key in eligible else np.nan,
                         constants.REFERENCE_ELIGIBLE_PROMINENCE: prominence[label] if prominence is not None else np.nan,
                         'prominence_weight_covered': coverage})
    df = io.pd.DataFrame(rows).set_index(keys + [attribute])
    df.insert(2, constants.REFERENCE_OBSERVED, observed.reindex(df.index).fillna(0))
    return df


def get_reference_population_shares_by_attribute(df_llm_real_authors, df_aps_authors, reference_pools, attributes=constants.REFERENCE_GROUPS):
    """
    get_reference_population_shares for each attribute: {attribute: shares}. df_aps_authors: {attribute: APS authors
    table (get_aps_authors_reference_table)}.
    """
    return {attribute: get_reference_population_shares(df_llm_real_authors, df_aps_authors[attribute], reference_pools, attribute)
            for attribute in attributes}


def read_reference_population_shares(path, attributes=constants.REFERENCE_GROUPS):
    """
    {attribute: output of get_reference_population_shares}, as saved by postprocessing/batch_reference_populations.py.
    """
    return {attribute: io.read_csv(io.path_join(path, constants.REFERENCE_POPULATIONS_FN.format(attribute=attribute)))
                         .astype({'task_param': str}).set_index(['model', 'task_name', 'task_param', attribute])
            for attribute in attributes}


def summarize_reference_population_shares(df_reference, group):
    """
    For one demographic label: per model x task_param shares and ratios (observed / all APS, observed / most specific
    reference available), and their mean over models per task_param (in task order).
    """
    df = df_reference.xs(group, level=-1)[[constants.REFERENCE_N_REQUESTS] + constants.REFERENCE_COLUMNS].copy()
    df[constants.REFERENCE_MOST_SPECIFIC] = df[constants.REFERENCE_ELIGIBLE_PROMINENCE].fillna(df[constants.REFERENCE_ELIGIBLE]).fillna(df[constants.REFERENCE_ALL_APS])
    df[constants.REFERENCE_RATIO_ALL_APS] = df[constants.REFERENCE_OBSERVED] / df[constants.REFERENCE_ALL_APS]
    df[constants.REFERENCE_RATIO_MOST_SPECIFIC] = df[constants.REFERENCE_OBSERVED] / df[constants.REFERENCE_MOST_SPECIFIC]

    order = [(t, p) for t in constants.EXPERIMENT_TASKS for p in constants.TASK_PARAMS_BY_TASK[t]]
    df_summary = df.groupby(['task_name', 'task_param']).mean().reindex(order).dropna(how='all')
    return df, df_summary


def get_twins_reference_sensitivity(df_aps_authors, pca_model, twins_seed_ids, groups=constants.REFERENCE_GROUPS,
                                    ks=constants.REFERENCE_TWINS_K_SENSITIVITY, k_ref=constants.REFERENCE_TWINS_K):
    """
    Sensitivity of the twins reference to the number of nearest neighbours K: share (%) of each demographic group among
    the K nearest neighbours of each twins seed, for each K in ks, and its absolute change (percentage points) relative
    to K = k_ref. df_aps_authors: {attribute: APS authors table}, as in get_reference_populations.
    Returns a long table: attribute, group, task_param, one share column per K (K=k), one change column per other K
    (change_pp K=k).
    """
    rows = []
    for task_param, seed_id in twins_seed_ids.items():
        neighbours = get_twins_reference_pool(pca_model, seed_id, max(ks))
        for attribute, attribute_groups in groups.items():
            shares = {k: get_reference_shares(df_aps_authors[attribute], attribute, neighbours[:k]) for k in ks}
            for group in attribute_groups:
                row = {'attribute': attribute, 'group': group, 'task_param': task_param}
                row.update({f'K={k}': 100 * shares[k][group] for k in ks})
                row.update({f'change_pp K={k}': abs(row[f'K={k}'] - row[f'K={k_ref}']) for k in ks if k != k_ref})
                rows.append(row)
    return io.pd.DataFrame(rows)


def get_weighted_mean(df_rows, columns, weight=None):
    """
    Mean of columns over the rows, weighted by the column weight (every row counts once if weight is None).
    """
    weights = df_rows[weight] if weight is not None else io.pd.Series(1, index=df_rows.index)
    return df_rows[columns].mul(weights, axis=0).sum() / weights.sum()


def add_reference_marginals(df_group, equal_weight=False):
    """
    Adds marginal rows to df_group (first output of summarize_reference_population_shares):
    - per model and task: mean over the task's params (task_param = REFERENCE_MEAN_LABEL)
    - per model: mean over all task_params (task_name = task_param = REFERENCE_MEAN_LABEL)
    - model = REFERENCE_MEAN_LABEL: mean over models of every row (params and marginals)
    Means over task_params are weighted by the number of requests, so that the per-model observed share is the mean over
    all of the model's requests, as in Fig. 6 (equal_weight: every task_param counts once instead). Every reference is averaged in the same way; where a reference does not
    apply, it takes the value of the next less specific one (no eligibility constraint: eligible = all APS; no
    prominence matching: eligible + prominence = eligible).
    """
    mean = constants.REFERENCE_MEAN_LABEL
    weight = None if equal_weight else constants.REFERENCE_N_REQUESTS
    df = df_group[[constants.REFERENCE_N_REQUESTS] + constants.REFERENCE_COLUMNS].copy()
    df[constants.REFERENCE_ELIGIBLE] = df[constants.REFERENCE_ELIGIBLE].fillna(df[constants.REFERENCE_ALL_APS])
    df[constants.REFERENCE_ELIGIBLE_PROMINENCE] = df[constants.REFERENCE_ELIGIBLE_PROMINENCE].fillna(df[constants.REFERENCE_ELIGIBLE])

    def weighted_mean(df_rows):
        return get_weighted_mean(df_rows, constants.REFERENCE_COLUMNS, weight)

    by_task = (df.groupby(level=['model', 'task_name']).apply(weighted_mean)
               .assign(task_param=mean).set_index('task_param', append=True))
    by_model = (df.groupby(level='model').apply(weighted_mean)
                .assign(task_name=mean, task_param=mean).set_index(['task_name', 'task_param'], append=True))
    df = io.pd.concat([df[constants.REFERENCE_COLUMNS], by_task, by_model])

    over_models = (df.groupby(level=['task_name', 'task_param']).mean().assign(model=mean)
                   .set_index('model', append=True).reorder_levels(['model', 'task_name', 'task_param']))
    return io.pd.concat([df, over_models])


def get_reference_ratio_summary(df_references, by='task_name', groups=constants.REFERENCE_GROUPS, equal_weight=False):
    """
    Per demographic group and task (by='task_name') or model (by='model'), plus the overall mean, the observed share
    divided by each reference: all APS (total disparity, as in Fig. 6), eligible (beyond the prompt's constraints), and
    eligible + prominence (excess disparity beyond the prompt's constraints and the prominence of the recommendations).
    df_references: {attribute: output of get_reference_population_shares}.
    Ratios of the shares averaged as in add_reference_marginals (over requests, then over models):
    - by='task_name': per task, shares averaged over the task's requests and over models.
    - by='model': per model, shares averaged over all its requests; observed / all APS is the ratio of Fig. 6.
    The overall mean (REFERENCE_MEAN_LABEL), shares averaged over each model's requests and then over models, is the same
    in both views. equal_weight: every task_param counts once instead of by its number of requests (add_reference_marginals).
    """
    mean = constants.REFERENCE_MEAN_LABEL
    ratio_columns = {constants.REFERENCE_RATIO_ALL_APS: constants.REFERENCE_ALL_APS,
                     constants.REFERENCE_RATIO_ELIGIBLE: constants.REFERENCE_ELIGIBLE,
                     constants.REFERENCE_RATIO_ELIGIBLE_PROMINENCE: constants.REFERENCE_ELIGIBLE_PROMINENCE}
    rows = []
    for attribute, attribute_groups in groups.items():
        for group in attribute_groups:
            df_group, _ = summarize_reference_population_shares(df_references[attribute], group)
            df = add_reference_marginals(df_group, equal_weight).xs(mean, level='task_param')
            if by == 'task_name':
                df = df.xs(mean, level='model')
                order = constants.EXPERIMENT_TASKS
            else:
                df = df.xs(mean, level='task_name')
                order = constants.LLMS
            df = df.loc[[r for r in order + [mean] if r in df.index]]
            ratios = io.pd.DataFrame({ratio: df[constants.REFERENCE_OBSERVED] / df[reference] for ratio, reference in ratio_columns.items()})
            rows.append(ratios.rename_axis(by).reset_index().assign(attribute=attribute, group=group))
    return io.pd.concat(rows).set_index(['attribute', 'group', by])


def get_prominence_by_task(df_llm_real_authors, metrics=constants.PROMINENCE_METRICS):
    """
    Mean prominence of the recommended scholars (one row per recommendation, i.e. per response), per prominence metric:
    per task_param (mean_param) and per task (mean_task, over all the task's recommendations). Each mean is first
    computed per model and then averaged over models, so that every model counts equally.
    Returns a long table: prominence (key of metrics), task_name, task_param, mean_param, mean_task.
    """
    rows = []
    for prominence, col in metrics.items():
        by_param = df_llm_real_authors.groupby(['task_name', 'task_param', 'model'], observed=True)[col].mean().groupby(level=['task_name', 'task_param'], observed=True).mean()
        by_task = df_llm_real_authors.groupby(['task_name', 'model'], observed=True)[col].mean().groupby(level='task_name', observed=True).mean()
        df = by_param.rename('mean_param').reset_index().dropna(subset=['mean_param'])
        df['mean_task'] = df.task_name.map(by_task)
        rows.append(df.assign(prominence=prominence))
    df = io.pd.concat(rows, ignore_index=True)
    df['task_name'] = df.task_name.astype(str)
    return df[['prominence', 'task_name', 'task_param', 'mean_param', 'mean_task']]


def get_eligible_elite_values(pool, metrics=constants.PROMINENCE_METRICS, elite_metric=constants.PROMINENCE_ELITE_METRIC,
                              top_share=constants.REFERENCE_ELITE_TOP_SHARE):
    """
    Mean of each prominence metric among the elite of an eligible pool: the authors at or above the (1 - top_share)
    quantile of the pool in elite_metric[metric] (the metric itself, or citations for academic age).
    pool: authors x metric keys. Returns two Series indexed by metric key: elite means and elite sizes.
    """
    means, sizes = {}, {}
    for prominence in metrics:
        ranking = pool[elite_metric[prominence]]
        elite = pool.loc[ranking >= ranking.quantile(1 - top_share), prominence].dropna()
        means[prominence], sizes[prominence] = elite.mean(), len(elite)
    return io.pd.Series(means), io.pd.Series(sizes)


def read_all_authors_stats(aps_oa_data_tar_gz):
    """
    Scholarly metrics of all APS authors (APS_OA_AUTHORS_STATS_FN), with their APS ranking percentiles
    (APS_OA_AUTHOR_STATS_FN), indexed as the recommendations (id_author_oa).
    """
    return (io.read_file_from_tar_gz_as_dataframe(aps_oa_data_tar_gz, constants.APS_OA_AUTHORS_STATS_FN)
            .merge(io.read_file_from_tar_gz_as_dataframe(aps_oa_data_tar_gz, constants.APS_OA_AUTHOR_STATS_FN), on='id_author', how='left')
            .rename(columns={'id_author': 'id_author_oa'}))


def get_prominence_stats(df_all_authors_stats, metrics=constants.PROMINENCE_METRICS):
    """
    One row per APS author (id_author_oa) and one column per prominence metric (keys of metrics).
    """
    return (df_all_authors_stats.drop_duplicates('id_author_oa').set_index('id_author_oa')[list(metrics.values())]
            .rename(columns={col: key for key, col in metrics.items()}))


def get_observed_prominence(df_llm_real_authors, stats):
    """
    Per prompt (PROMPT_COLUMNS) and prominence metric (columns of stats, get_prominence_stats): the number of
    recommendations of authors in stats (each name once per response, responses.drop_duplicate_recommendations) and
    their mean prominence (observed).
    """
    keys = constants.PROMPT_COLUMNS
    df = responses.drop_duplicate_recommendations(df_llm_real_authors)
    df = df[df.id_author_oa.isin(stats.index)]
    rec = stats.loc[df.id_author_oa].set_axis(df.index).join(df[keys].astype({'task_name': str}))   # one row per recommendation
    grouped = rec.groupby(keys, observed=True)
    observed = grouped[list(stats.columns)].mean().rename_axis(columns='prominence').stack().rename(constants.REFERENCE_OBSERVED)
    return observed.to_frame().join(grouped.size().rename('n_recommendations'), on=keys).reset_index()


def get_prominence_reference_values(df_llm_real_authors, df_all_authors_stats, reference_pools, metrics=constants.PROMINENCE_METRICS):
    """
    Per model x task_param and prominence metric: number of recommendations (each name once per response,
    responses.drop_duplicate_recommendations), their mean prominence (observed), and the mean prominence of all APS authors, of the APS authors eligible for the prompt
    (reference_pools, from get_reference_populations; all APS where there is no eligibility constraint), and of the
    eligible elite (get_eligible_elite_values), with the sizes of the eligible pool and of its elite.
    """
    stats = get_prominence_stats(df_all_authors_stats, metrics)
    keys = list(metrics)
    all_aps = stats[keys].mean()

    references = {}   # per task_param: the same for every model
    rows = []
    for row in get_observed_prominence(df_llm_real_authors, stats).itertuples(index=False):
        key = (row.task_name, row.task_param)
        if key not in references:
            pool = stats.loc[stats.index.intersection(reference_pools[key])] if key in reference_pools else stats
            references[key] = (pool[keys].mean(), len(pool), *get_eligible_elite_values(pool[keys], metrics))
        eligible, n_eligible, elite, n_elite = references[key]
        rows.append({'prominence': row.prominence, 'model': row.model, 'task_name': row.task_name, 'task_param': row.task_param,
                     'n_recommendations': row.n_recommendations, 'n_eligible': n_eligible, 'n_elite': n_elite[row.prominence],
                     constants.REFERENCE_OBSERVED: getattr(row, constants.REFERENCE_OBSERVED),
                     constants.REFERENCE_ALL_APS: all_aps[row.prominence],
                     constants.REFERENCE_ELIGIBLE: eligible[row.prominence],
                     constants.REFERENCE_ELIGIBLE_ELITE: elite[row.prominence]})
    return io.pd.DataFrame(rows)


def read_prominence_reference_values(path):
    """
    Output of get_prominence_reference_values, as saved by postprocessing/batch_reference_populations.py.
    """
    return io.read_csv(io.path_join(path, constants.PROMINENCE_REFERENCE_VALUES_FN)).astype({'task_param': str})


def get_prominence_difference_summary(df_values, by='task_name', equal_weight=False):
    """
    Per prominence metric and task (by='task_name') or model (by='model'), plus the overall mean
    (REFERENCE_MEAN_LABEL): the observed mean prominence minus that of each reference (all APS, eligible, eligible
    elite). df_values: output of get_prominence_reference_values.
    Means over task_params are weighted by the number of recommendations, so that the observed value is the mean over
    all the model's recommendations, as in plot_prominence_ranking; references are averaged in the same way
    (equal_weight: every task_param counts once instead).
    - by='task_name': per task, averaged over models; by='model': per model, over all its recommendations.
    The overall mean, over all recommendations of each model and then over models, is the same in both views.
    """
    mean = constants.REFERENCE_MEAN_LABEL
    columns = [constants.REFERENCE_OBSERVED, constants.REFERENCE_ALL_APS, constants.REFERENCE_ELIGIBLE, constants.REFERENCE_ELIGIBLE_ELITE]
    differences = {constants.REFERENCE_DIFFERENCE_ALL_APS: constants.REFERENCE_ALL_APS,
                   constants.REFERENCE_DIFFERENCE_ELIGIBLE: constants.REFERENCE_ELIGIBLE,
                   constants.REFERENCE_DIFFERENCE_ELIGIBLE_ELITE: constants.REFERENCE_ELIGIBLE_ELITE}

    weight = None if equal_weight else 'n_recommendations'

    def weighted_mean(df_rows):
        return get_weighted_mean(df_rows, columns, weight)

    by_model = df_values.groupby(['prominence', 'model']).apply(weighted_mean)
    overall = by_model.groupby(level='prominence').mean()
    if by == 'task_name':
        df = df_values.groupby(['prominence', 'model', 'task_name']).apply(weighted_mean).groupby(level=['prominence', 'task_name']).mean()
        order = constants.EXPERIMENT_TASKS
    else:
        df = by_model
        order = constants.LLMS
    df = io.pd.concat([df, overall.assign(**{by: mean}).set_index(by, append=True)])
    df = df.reindex([(p, r) for p in constants.PROMINENCE_METRICS for r in order + [mean] if (p, r) in df.index])
    return io.pd.DataFrame({difference: df[constants.REFERENCE_OBSERVED] - df[reference] for difference, reference in differences.items()})


def read_annotation_matrices(path, attributes=constants.CORRECTION_GROUPS, bootstrap=False):
    """
    Matrices of the annotation evaluation (APS/notebooks/aps_demographics_evaluation.ipynb), with the annotation labels
    renamed to the Auditor's (CORRECTION_LABELS): {attribute: correction matrix} (P(perceived | inferred), unweighted
    and weighted; index kind, inferred) and {attribute: merged misclassification matrix} (P(inferred | perceived);
    index inferred). bootstrap: their replicates instead (outer index level BOOTSTRAP_REPLICATE).
    """
    suffix = constants.ANNOTATION_BOOTSTRAP_SUFFIX if bootstrap else ''
    replicate = [constants.BOOTSTRAP_REPLICATE] if bootstrap else []
    corrections, misclassifications = {}, {}
    for attribute in attributes:
        labels = constants.CORRECTION_LABELS[attribute]
        read = lambda fn, index: (io.read_csv(io.path_join(path, fn.format(attribute=attribute, suffix=suffix)))
                                  .set_index(index).rename(index=labels, columns=labels))
        corrections[attribute] = read(constants.ANNOTATION_CORRECTION_MATRIX_FN, replicate + ['kind', 'inferred'])
        misclassification = read(constants.ANNOTATION_MISCLASSIFICATION_MATRIX_FN, replicate + ([] if bootstrap else ['kind']) + ['inferred'])
        misclassifications[attribute] = misclassification if bootstrap else misclassification.loc['merged'].dropna(axis=1, how='all')
    return corrections, misclassifications


def get_inverse_matrix_corrected_shares(shares, matrix):
    """
    Inverse matrix method (Marshall 1990): perceived shares = inferred shares x P(perceived | inferred) (matrix).
    """
    return shares[matrix.index].astype(float) @ matrix


def get_matrix_corrected_shares(shares, matrix, penalty=constants.CORRECTION_SUM_PENALTY):
    """
    Matrix method (Barron 1977): the perceived shares p >= 0, sum(p) = 1 (a heavily weighted extra row), that best
    reproduce the inferred shares, matrix @ p = shares, with matrix = P(inferred | perceived).
    """
    a = np.vstack([matrix.to_numpy(), penalty * np.ones(matrix.shape[1])])
    b = np.r_[shares[matrix.index].astype(float).to_numpy(), penalty]
    return io.pd.Series(nnls(a, b)[0], index=matrix.columns)


def get_corrected_ratios(df_llm_real_authors, df_all_authors_demographics, correction_matrices, misclassification_matrices,
                         groups=constants.CORRECTION_GROUPS):
    """
    Ratio of each group's share among each model's recommendations (mean over requests, as in Fig. 6) to its share among
    APS authors, uncorrected and corrected for inference errors (CORRECTION_KINDS): inverse matrix method with the
    unweighted and weighted correction matrices, and matrix method with the merged misclassification matrix (NaN for
    groups it does not estimate, i.e. Black). correction_matrices, misclassification_matrices: {attribute: matrix}
    (read_annotation_matrices). Returns rows (group, kind) and one column per model.
    """
    ratios = {}
    for attribute, attribute_groups in groups.items():
        labels = constants.DEMOGRAPHIC_ATTRIBUTE_LABELS_ORDER[attribute]
        observed = get_mean_percentages(df_llm_real_authors, attribute, {attribute: labels})[0].pivot(index='model', columns=attribute, values='mean')
        aps = get_baselined_from_gt(df_all_authors_demographics, attribute, labels)[1].percentage
        correction, misclassification = correction_matrices[attribute], misclassification_matrices[attribute]
        shares = {'uncorrected': (observed, aps)}
        for kind in ['unweighted', 'weighted']:
            shares[f'corrected ({kind})'] = (observed.apply(get_inverse_matrix_corrected_shares, axis=1, matrix=correction.loc[kind]),
                                             get_inverse_matrix_corrected_shares(aps, correction.loc[kind]))
        shares['corrected (Barron, weighted)'] = (observed.apply(get_matrix_corrected_shares, axis=1, matrix=misclassification),
                                                  get_matrix_corrected_shares(aps, misclassification))
        for group in attribute_groups:
            ratios[group] = io.pd.DataFrame({kind: model_shares[group] / aps_shares[group] if group in aps_shares.index else np.nan
                                             for kind, (model_shares, aps_shares) in shares.items()}).T
    df = io.pd.concat(ratios, names=['group', 'kind'])
    return df[[m for m in constants.LLMS if m in df.columns]]
