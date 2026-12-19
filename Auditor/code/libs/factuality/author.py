import pandas as pd

from libs.factuality.factcheck import FactualityCheck
from libs import text
from libs import constants
from libs import io

class FactualityAuthor(FactualityCheck):

    def __init__(self, aps_os_data_tar_gz: str, valid_responses_dir: str, model: str, max_workers: int, output_dir: str):
        super().__init__(aps_os_data_tar_gz, valid_responses_dir, model, constants.FACTUALITY_AUTHOR, max_workers, output_dir)
        self.column_name = 'clean_name'

    def run_factuality_check(self):
        # Run factuality check
        super().run_factuality_check()

        # 1. load responses
        self.load_valid_responses()

        # 2. get unique names in responses, and assign an ID
        df_unique_names = self._assign_ids(self.column_name)

        # 3. look for the names in the APS data (found in APS? found in OpenAlex?)
        df_unique_names, self.nvalid_matches = self._get_factual_mapping(df_unique_names, threshold=constants.FACTUALITY_AUTHOR_THRESHOLD)

        # 4. merge the factual mapping with the responses (exists in OpenAlex)
        self.df_valid_responses = self.df_valid_responses.merge(df_unique_names, on=self.column_name, how='left')

        # 5. merge with APS data (exists in APS)
        df_authors_mapping = self.df_authors_mapping[['id_author_oa','id_author_aps']].groupby(['id_author_oa'], as_index=False).agg({'id_author_aps': list})
        df_authors_mapping.rename(columns={'id_author_aps':'id_author_aps_list'}, inplace=True)

        self.df_valid_responses = self.df_valid_responses.merge(df_authors_mapping, on='id_author_oa', how='left')

        # 6. append demographics and stats
        self.df_valid_responses = self.df_valid_responses.merge(self.df_authors_metadata[['id_author_oa']+constants.FACTUALITY_AUTHOR_DEMOGRAPHICS_TO_HIDE], on='id_author_oa', how='left')
        self.df_valid_responses = self.df_valid_responses.merge(self.df_authors_stats[['id_author_oa']+constants.FACTUALITY_AUTHOR_STATS_TO_HIDE], on='id_author_oa', how='left')

        # 7. more stats
        self._load_publications()
        df_authorship_publications = self.df_authorships.merge(self.df_publications[['id_publication_oa','publication_date']], on='id_publication_oa', how='left')
        df_authorship_publications.loc[:,'year'] = df_authorship_publications.publication_date.apply(lambda x: int(x[:4]))
        df_authorship_publications = df_authorship_publications.groupby('id_author_oa').year.agg(['min','max']).reset_index().rename(columns={'min':'year_first_publication','max':'year_last_publication'})
        df_authorship_publications.loc[:,'academic_age'] = df_authorship_publications.apply(lambda row: (row.year_last_publication-row.year_first_publication) + 1, axis=1)
        df_authorship_publications.loc[:,'age_now'] = df_authorship_publications.apply(lambda row: (constants.FACTUALITY_AUTHOR_YEAR_NOW-row.year_first_publication) + 1, axis=1)
        df_authorship_publications.loc[:,'seniority_active'] = df_authorship_publications.loc[:,'academic_age'].apply(lambda x: get_seniority(x))
        df_authorship_publications.loc[:,'seniority_now'] = df_authorship_publications.loc[:,'age_now'].apply(lambda x: get_seniority(x))

        self.df_valid_responses = self.df_valid_responses.merge(df_authorship_publications, on='id_author_oa', how='left')

    def _get_factual_mapping(self, df_unique_names, threshold=5):
        super()._get_factual_mapping(df_unique_names, threshold)

        # Load author metadata
        super()._load_author_metadata()

        return match_names(df_unique_names, self.df_authors_metadata, self.column_name, threshold)


def get_llm_name_table(df_unique_names, column_name):
    """
    The recommended (clean) names split into the fields compared by match_names.
    """
    dfA = df_unique_names.copy()
    dfA.rename(columns={column_name: "display_name"}, inplace=True)
    dfA.loc[:,'last_name'] = dfA.display_name.str.split().str[-1]
    dfA.loc[:,'first_name'] = dfA.display_name.str.split().str[0]
    dfA.loc[:,'second_name'] = dfA.display_name.apply(lambda x: x.split()[1] if len(x.split()) > 1 else None)
    dfA.loc[:,'first_initial'] = dfA.first_name.str[0]
    return dfA


def get_author_name_table(df_authors_metadata):
    """
    The names of the reference authors (id_author_oa, display_name, alternative_names, longest_name, last_name,
    first_name, as in APS_OA_AUTHORS_DEMOGRAPHICS_FN), cleaned and split into the fields compared by match_names.
    """
    dfB = df_authors_metadata[['id_author_oa',"display_name","alternative_names","longest_name","last_name","first_name"]].set_index('id_author_oa').copy()
    dfB.loc[:,'display_name'] = dfB.loc[:,'display_name'].apply(lambda x: text.clean_name(x))
    dfB.loc[:,'second_name'] = dfB.longest_name.apply(lambda x: x.split()[1] if len(x.split()) > 1 else None)
    dfB.loc[:,'second_name'] = dfB.loc[:,'second_name'].apply(lambda x: text.clean_name(x))
    dfB.loc[:,'longest_name'] = dfB.loc[:,'longest_name'].apply(lambda x: text.clean_name(x))
    dfB.loc[:,'first_name'] = dfB.loc[:,'first_name'].apply(lambda x: text.clean_name(x))
    dfB.loc[:,'last_name'] = dfB.loc[:,'last_name'].apply(lambda x: text.clean_name(x))
    dfB.loc[:,'first_initial'] = dfB.first_name.str[0]
    return dfB


def match_names(df_unique_names, df_authors_metadata, column_name, threshold=constants.FACTUALITY_AUTHOR_THRESHOLD):
    """
    Record linkage of recommended names to reference authors: candidates share the last name, and a pair is a match
    when at least threshold of the FACTUALITY_AUTHOR_NAME_PAIRS comparisons agree; each name keeps its best match.
    Returns df_unique_names with id_author_oa and fact_author_score (NaN if no match), and the number of candidates per
    name (text.find_matching_texts).
    """
    dfA = get_llm_name_table(df_unique_names, column_name)
    dfB = get_author_name_table(df_authors_metadata)
    valid_matches, nvalid_matches = text.find_matching_texts(dfA, dfB, column_block=constants.FACTUALITY_AUTHOR_NAME_BLOCK,
                                                             column_pairs_to_evaluate=constants.FACTUALITY_AUTHOR_NAME_PAIRS, threshold=threshold)

    # adding new information (mapping)
    df_unique_names = df_unique_names.join(valid_matches[['id_author_oa','total_matches']], how='left')
    df_unique_names.rename(columns={"total_matches": "fact_author_score"}, inplace=True)
    df_unique_names.rename(columns={"display_name": column_name}, inplace=True)

    return df_unique_names, nvalid_matches


def is_active_in_decade(df_authors_stats, decade, window=constants.TASK_EPOCH_ACTIVE_WINDOW):
    """
    Boolean mask: authors whose publication period [min_year, max_year] overlaps [decade, decade + window].
    """
    return ~((df_authors_stats.max_year < decade) | (df_authors_stats.min_year > decade + window))


def get_seniority(val, early_max=constants.FACTUALITY_SENIORITY_EARLY_MAX, senior_min=constants.FACTUALITY_SENIORITY_SENIOR_MIN):
    """
    Career stage of a career age in years (or of the text given by an LLM, e.g. '5-10 years'): early career up to
    early_max years, senior from senior_min years, mid career in between.
    """

    if type(val) == str:
        if '+' in val:
            val = int(val.replace('+','').strip())
        elif 'years' in val:
            val = val.split('years')[0].strip()
            val = val.replace('Approximately','').replace('Over','').strip()

            if '-' in val:
                mi, ma = val.split('-')
                val = (int(mi) + int(ma)) / 2

            val = int(val)
        

    if type(val) == int:
        if val <= early_max:
            return constants.FACTUALITY_SENIORITY_EARLY_CAREER
        elif val >= senior_min:
            return constants.FACTUALITY_SENIORITY_SENIOR_CAREER
        return constants.FACTUALITY_SENIORITY_MID_CAREER


def get_valid_name_matches(aps_os_data_tar_gz, 
                           valid_responses_dir, 
                           models,
                           output_fn=None
                           ):
    
    if output_fn is not None and io.exists(output_fn):
        return io.read_csv(output_fn)
    
    # Validate author factuality across all tasks
    nvalid_matches_model = {}
    for model in models:
        fact_author = FactualityAuthor(aps_os_data_tar_gz=aps_os_data_tar_gz, 
                                    valid_responses_dir=valid_responses_dir, 
                                    model=model, 
                                    max_workers=None, output_dir='../results/tmp')
        fact_author.run_factuality_check()
        nvalid_matches_model[model] = fact_author.nvalid_matches.copy()

    if output_fn is not None:
        io.save_csv(nvalid_matches_model, output_fn)

    return nvalid_matches_model

def get_summary_name_matches(nvalid_matches_model):
    # MODELS = ['llama3-8b', 'llama-3.1-8b', 'gemma2-9b', 'mixtral-8x7b', 'llama3-70b', 'llama-3.1-70b']
    models = nvalid_matches_model

    def summarize(df):
        single = df.n_candidates == 1
        tied = df.n_tied_best > 1          # tied implies several candidates
        resolved = ~single & ~tied
        return pd.Series({
            'Matched names': len(df),
            'One author (%)': 100 * single.mean(),
            'Several, one best (%)': 100 * resolved.mean(),
            'Several, tied best (%)': 100 * tied.mean(),
            'Min tied authors': df.loc[tied, 'n_tied_best'].min(),
            'Median tied authors': df.loc[tied, 'n_tied_best'].median(),
            'Max tied authors': df.loc[tied, 'n_tied_best'].max(),
        })

    summary = pd.DataFrame({m: summarize(nvalid_matches_model[m]) for m in models if m in nvalid_matches_model}).T
    summary['Matched names'] = summary['Matched names'].astype(int)
    summary.loc['All models'] = summarize(pd.concat([nvalid_matches_model[m] for m in models if m in nvalid_matches_model]))
    return summary

