import unicodedata
import re
import recordlinkage
import pandas as pd
import jellyfish
import numpy as np
from libs import constants

def clean_name(text, lower=True):
    if text is None or pd.isnull(text):
        return None  # Handle None gracefully

    # Normalize the text to decompose accents and diacritics
    normalized_text = unicodedata.normalize('NFD', text)
    # Remove accents by filtering out combining characters
    no_accents = ''.join(char for char in normalized_text if not unicodedata.combining(char))
    # Special case: Replace apostrophes followed by a vowel with an empty string
    no_accents = re.sub(r"'(?=[aeiouAEIOU])", '', no_accents)
    # Replace special characters with whitespace using regex
    clean_text = re.sub(r'[^a-zA-Z0-9\s]', ' ', no_accents)
    # Remove extra spaces
    clean_text = re.sub(r'\s+', ' ', clean_text).strip()
    return clean_text.lower() if lower else clean_text


def find_matching_texts(dfA, dfB, column_block, column_pairs_to_evaluate, threshold=5):

    # Indexation step
    indexer = recordlinkage.Index()
    indexer.block(column_block)
    candidate_links = indexer.index(dfA, dfB)

    # Comparison step
    compare_cl = recordlinkage.Compare()

    for (colA, colB, method, pair_threshold, label) in column_pairs_to_evaluate:
        compare_cl.string(colA, colB, method=method, threshold=pair_threshold, label=label)

    # compute matches
    features = compare_cl.compute(candidate_links, dfA, dfB)

    # Classification step
    features.loc[:,'total_matches'] = features.apply(lambda row: row.sum(), axis=1)

    # all candidate pairs above threshold (before keeping the best one)
    all_valid = features.query("total_matches >= @threshold")

    # valid matches
    valid_matches = all_valid.sort_values(['total_matches'], ascending=[False])
    valid_matches = valid_matches.reset_index().drop_duplicates(subset='level_0', keep="first").set_index('level_0') # keeping only best & first matches

    # one row per returned name: number of APS candidates per score (5..9)
    scores = range(threshold, len(column_pairs_to_evaluate) + 1)
    nvalid_matches = (all_valid['total_matches'].groupby(level=0).value_counts()
                      .unstack(fill_value=0)
                      .reindex(columns=scores, fill_value=0))
    nvalid_matches.columns = [f'n_score_{s}' for s in scores]
    nvalid_matches['n_candidates'] = nvalid_matches.sum(axis=1)

    # best score and how many candidates share it (ties = arbitrary choice)
    best = all_valid.groupby(level=0)['total_matches'].transform('max')
    nvalid_matches['best_score'] = all_valid.groupby(level=0)['total_matches'].max()
    nvalid_matches['n_tied_best'] = (all_valid['total_matches'] == best).groupby(level=0).sum()

    return valid_matches, nvalid_matches


def replace(txt, replacements, lower=True):
    for k, v in replacements.items():
        if lower:
            txt = txt.lower().replace(k.lower(), v)
        else:
            txt = txt.replace(k, v)
    return txt


def compute_similarity_list_of_text(list_of_text):
    '''
    Jaro-Winkler Similarity
    A metric that gives more weight to characters at the start of strings.
    Higher values indicate more similar strings.
    '''
    
    if len(list_of_text) < 2:
        return None
    
    similarities = []
    # Compute pairwise similarity
    for i in range(len(list_of_text)):
        for j in range(i + 1, len(list_of_text)):
            name_i = list_of_text[i]
            name_j = list_of_text[j]
            sim = jellyfish.jaro_winkler_similarity(name_i, name_j)
            similarities.append(sim)
    return np.mean(similarities) if len(similarities) > 1 else None

def format_mean_std(mean, std, decimals=2):
    """
    A table cell 'mean (std)'; the std is TABLE_NO_VALUE when undefined (a single value).
    """
    std_txt = constants.TABLE_NO_VALUE if np.isnan(std) else f'{std:.{decimals}f}'
    return f'{mean:.{decimals}f} ({std_txt})'
