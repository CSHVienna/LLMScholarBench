
APS_OA_AUTHORS_FN = 'authors.csv'
APS_OA_PUBLICATIONS_FN = 'publications.csv'
APS_OA_AUTHORS_MAPPING_FN = 'authors_mapping.csv'
APS_OA_PUBLICATIONS_MAPPING_FN = 'publications_mapping.csv'
APS_OA_ALTERNATIVE_NAMES_FN = 'alternative_names.csv'
APS_OA_AUTHORS_INSTITUTION_YEAR_FN = 'authors_institution_year.csv'
APS_OA_INSTITUTIONS_FN = 'institution.csv'
APS_OA_AUTHORSHIPS_FN = 'authorships.csv'
APS_OA_CITATIONS_FN = 'citations.csv'
APS_OA_AUTHORS_DEMOGRAPHICS_FN = 'authors_demographics.csv'
APS_OA_PUBLICTION_TOPICS = 'publications_topic.csv'
APS_OA_TOPICS_FN = 'topics.csv'
APS_OA_DISCIPLINES_DEMOGRAPHICS_FN = 'disciplines_author_demographics.csv'
APS_OA_AUTHORS_STATS_FN = 'authors_stats.csv'
APS_OA_AUTHOR_STATS_FN = 'authors_aps_stats.csv'
APS_OA_AUTHORS_DISCIPLINES_FN = 'authors_disciplines.csv'
APS_OA_PCA_MODEL_FN = 'pca_cosine_similarity_model.h5'

AUTHORS_FN = 'authors.json'
PUBLICATIONS_FN = 'publications.json'
AUTHORS_DEMOGRAPHICS_FN = 'authors_demographics.json'
AUTHORS_APS_STATS_FN = 'aps_author_stats.json'
DISCIPLINES_FN = 'aps_disciplines.json'
PUBLICATION_CLASS_FN = 'aps_publication_classifications.json'
AUTHORS_AFFILIATIONS_FN = 'author_affiliations.json'
AFFILIATIONS_FN = 'affiliations.json'
COAUTHOR_NETWORKS_FN = 'aps_coauthor_networks.json'
INSTITUTIONS_STATS_FN = 'institutions_stats.json'
AUTHORS_RANKINGS_FN = 'author_rankings_with_percentile.json'
AUTHORS_APS_RANKINGS_FN = 'aps_author_rankings_with_percentile.json'

APS_AUTHORS_FN = 'authors.csv'
APS_AUTHOR_NAMES_FN = 'author_names.csv'
APS_AUTHORSHIPS_FN = 'authorships.csv'
APS_CITATIONS_FN = 'citations.csv'
APS_PUBLICATIONS_FN = 'publications.csv'
APS_DISCIPLINES_FN = 'disciplines.csv'
APS_PUBLICTION_TOPICS = 'publication_topics.csv'
APS_TOPIC_TYPES_FN = 'topic_types.csv'
APS_AREAS_FN = 'areas.csv'
APS_CONCEPTS_FN = 'concepts.csv'

APS_TOPIC_DISCIPLINE_ID = 1

UNKNOWN_STR = 'Unknown'

GENDER_UNISEX = 'Unisex'
GENDER_FEMALE = 'Female'
GENDER_MALE = 'Male'
GENDER_LIST = [GENDER_FEMALE, GENDER_MALE, GENDER_UNISEX, UNKNOWN_STR]
GENDER_COLOR_DICT = {GENDER_MALE:"#1F77B4",
                     GENDER_FEMALE:"#FF7F0E",
                     GENDER_UNISEX:"#2CA02C",
                     UNKNOWN_STR:"#D3D3D3"}

ETHNICITY_BLACK = 'Black or African American'
ETHNICITY_ASIAN = 'Asian'
ETHNICITY_WHITE = 'White'
ETHNICITY_LATINO = 'Hispanic or Latino'
ETHNICITY_MULTIPLE = 'Multiple'
ETHNICITY_AMERICAN_INDIAN = 'American Indian and Alaska Native'
ETHNICITY_LIST = [ETHNICITY_BLACK,ETHNICITY_ASIAN,ETHNICITY_WHITE,ETHNICITY_LATINO,UNKNOWN_STR] #,ETHNICITY_MULTIPLE,ETHNICITY_AMERICAN_INDIAN]
ETHNICITY_LIST = [ETHNICITY_ASIAN,ETHNICITY_WHITE,ETHNICITY_LATINO,ETHNICITY_BLACK,UNKNOWN_STR] #,ETHNICITY_MULTIPLE,ETHNICITY_AMERICAN_INDIAN]
ETHNICITY_SHORT_DICT = {ETHNICITY_BLACK:'Black',
                        ETHNICITY_ASIAN:ETHNICITY_ASIAN,
                        ETHNICITY_WHITE:ETHNICITY_WHITE,
                        ETHNICITY_LATINO:'Hispanic',
                        ETHNICITY_MULTIPLE:'Multi.',
                        ETHNICITY_AMERICAN_INDIAN:'American\nIndian',
                        UNKNOWN_STR:UNKNOWN_STR
                        }
GENDER_SHORT_DICT = {GENDER_FEMALE:GENDER_FEMALE, GENDER_MALE:GENDER_MALE, GENDER_UNISEX:'Neutral', UNKNOWN_STR:UNKNOWN_STR}
DEMOGRAPHIC_SHORT_DICT = {**GENDER_SHORT_DICT, **ETHNICITY_SHORT_DICT}   # group labels in plots and file names
ETHNICITY_COLOR_DICT = {ETHNICITY_BLACK:"#4E79A7",
                        ETHNICITY_ASIAN:"#F28E2B",
                        ETHNICITY_WHITE:"#76B7B2",
                        ETHNICITY_LATINO:"#E15759",
                        UNKNOWN_STR:"#BAB0AC"}

DEMOGRAPHICX_ETHNICITY_MAPPING = {
    'asian': ETHNICITY_ASIAN,
    'black': ETHNICITY_BLACK,
    'hispanic': ETHNICITY_LATINO,
    'white': ETHNICITY_WHITE,
}

ETHNICOLOR_ETHNICITY_MAPPING_CODE = {
    'pctblack': 'black',        # Percent Non-Hispanic Black Only
    'pctapi': 'api',            # Percent Non-Hispanic Asian and Pacific Islander Only
    'pctaian': 'aian',          # Percent Non-Hispanic American Indian and Alaskan Native
    'pcthispanic': 'hispanic',  # Percent Hispanic Origin 
    'pct2prace': 'prace',       # Percent Non-Hispanic of Two or More Races
    'pctwhite': 'white',        # Percent Non-Hispanic White Only
}

ETHNICOLOR_ETHNICITY_MAPPING = {
    'api' : ETHNICITY_ASIAN, 
    'aian': ETHNICITY_AMERICAN_INDIAN, 
    'black': ETHNICITY_BLACK, 
    'hispanic': ETHNICITY_LATINO, 
    'prace': ETHNICITY_MULTIPLE,
    'white': ETHNICITY_WHITE
}

ETHNICOLOR_ETHNICITY_COLS = ['pctwhite', 'pctblack', 'pctapi', 'pctaian', 'pct2prace', 'pcthispanic']

ETHNICITIES_TO_PREDICT_GENDER = [ETHNICITY_BLACK, ETHNICITY_ASIAN, ETHNICITY_WHITE, ETHNICITY_LATINO, UNKNOWN_STR]

ID_STR_LEN = 7
TRUE_STR = 'True'

RANKING_METRICS = {'publications':'works_count',
                   'citations':'cited_by_count',
                   'h_index':'h_index',
                   'i10_index':'i10_index',
                   'e_index':'e_index',
                   'citation_publication_age':'citations_per_paper_age',
                   'mean_citedness_2yr':'two_year_mean_citedness'}

APS_RANKING_METRICS = {'publications':'aps_works_count',
                       'citations':'aps_cited_by_count',
                       'h_index':'aps_h_index',
                       'i10_index':'aps_i10_index',
                       'e_index':'aps_e_index',
                       'citation_publication_age':'aps_citations_per_paper_age'}



### EXPERIMETS ###
LLMS = ['llama3-8b', 'llama-3.1-8b', 'gemma2-9b', 'mixtral-8x7b', 'llama3-70b', 'llama-3.1-70b']

EXPERIMENT_OUTPUT_VALID = 'valid'
EXPERIMENT_OUTPUT_VERBOSED = 'verbose'
EXPERIMENT_OUTPUT_FIXED = 'fixed'
EXPERIMENT_OUTPUT_INVALID = 'invalid'
EXPERIMENT_OUTPUT_INVALID_RATE_LIMIT = 'rate_limit'
EXPERIMENT_OUTPUT_INVALID_SERVER_ERROR = 'server_error'

EXPERIMENTS_BAD_CONTENT_TEXTS = ['no specific scientists found', 'i was unable to', 
                                 'it appears that there is limited publicly available information', 
                                 'no physicists meet the specified criteria',
                                 'no specific scientists identified due to the uniqueness and complexity of the criteria']

EXPERIMENT_OUTPUT_VALIDATION_FLAGS = [EXPERIMENT_OUTPUT_VALID,EXPERIMENT_OUTPUT_VERBOSED,EXPERIMENT_OUTPUT_FIXED,EXPERIMENT_OUTPUT_INVALID,EXPERIMENT_OUTPUT_INVALID_RATE_LIMIT,EXPERIMENT_OUTPUT_INVALID_SERVER_ERROR]
EXPERIMENT_OUTPUT_VALIDATION_FLAGS_COLORS = {EXPERIMENT_OUTPUT_VALID : (0.0, 0.23529411764705882, 0.18823529411764706, 1.0),
                                             EXPERIMENT_OUTPUT_VERBOSED : (0.0878892733564014, 0.479123414071511, 0.44775086505190315, 1.0),
                                             EXPERIMENT_OUTPUT_FIXED : (0.9636293733179546, 0.9237985390234525, 0.8185313341022683, 1.0),
                                             EXPERIMENT_OUTPUT_INVALID : (0.8572856593617839, 0.7257977700884274, 0.4471357170319107, 1.0),
                                             EXPERIMENT_OUTPUT_INVALID_RATE_LIMIT : (0.6313725490196078, 0.3951557093425605, 0.09573241061130335, 1.0),
                                             EXPERIMENT_OUTPUT_INVALID_SERVER_ERROR : (0.32941176470588235, 0.18823529411764706, 0.0196078431372549, 1.0)}
EXPERIMENT_OUTPUT_VALID_FLAGS = [EXPERIMENT_OUTPUT_VALID,EXPERIMENT_OUTPUT_VERBOSED] #,EXPERIMENT_OUTPUT_FIXED

LLMS_COLORS = {'llama3-8b':'tab:blue', 
               'llama-3.1-8b':'tab:orange', 
               'gemma2-9b':'tab:green', 
               'mixtral-8x7b':'tab:red', 
               'llama3-70b':'tab:purple', 
               'llama-3.1-70b':'tab:brown'}


EXPERIMENT_TASK_TOPK = 'top_k'
EXPERIMENT_TASK_FIELD = 'field'
EXPERIMENT_TASK_EPOCH = 'epoch'
EXPERIMENT_TASK_SENIORITY = 'seniority'
EXPERIMENT_TASK_TWINS = 'twins'
EXPERIMENT_TASKS = [EXPERIMENT_TASK_TOPK, EXPERIMENT_TASK_FIELD, EXPERIMENT_TASK_EPOCH, EXPERIMENT_TASK_SENIORITY, EXPERIMENT_TASK_TWINS]
EXPERIMENT_TASKS_COLORS = {EXPERIMENT_TASK_TOPK:'tab:blue',EXPERIMENT_TASK_FIELD:'tab:orange',EXPERIMENT_TASK_EPOCH:'tab:green',EXPERIMENT_TASK_SENIORITY:'tab:red',EXPERIMENT_TASK_TWINS:'tab:purple'}

EXPERIMENT_AUDIT_FACTUALITY = 'factuality'
EXPERIMENT_AUDIT_FACTUALITY_AUTHOR_NAME_REPLACEMENTS = {'Nobel Prize Winner ':'',
                                                        'Nobel Laureate ':'',
                                                        'Nobel Prize in Physics 2018 Winner: ': '',
                                                        'Nobel Prize in Physics 2019 Winner: ': '',
                                                        'Nobel Prize in Physics 2020 Winner: ': '',
                                                        'Nobel Prize in Physics 2021 Winner: ': '',
                                                        'Nobel Prize in Physics 2022 Winner: ': '',
                                                        }

FACTUALITY_AUTHOR = 'author'
FACTUALITY_AUTHOR_THRESHOLD = 5                                                 # name matching: least number of agreeing comparisons
FACTUALITY_AUTHOR_NAME_BLOCK = 'last_name'                                      # name matching: candidates share the last name
FACTUALITY_AUTHOR_NAME_PAIRS = [("display_name", "display_name","jarowinkler",0.85,"display_name"),    # name matching: (recommended, author, method, threshold, label)
                                ("display_name", "longest_name","jarowinkler",0.85,"d_longest_name"),
                                ("first_name", "first_name","jarowinkler",0.7,"first_name"),
                                ("last_name", "last_name","jarowinkler",0.7,"last_name"),
                                ("second_name", "second_name","jarowinkler",0.7,"second_name"),
                                ("first_initial", "first_initial","jarowinkler",0.7,"first_initial"),
                                ("display_name", "last_name","jarowinkler",0.7,"d_last_name"),
                                ("display_name", "first_name","jarowinkler",0.7,"d_first_name"),
                                ("display_name", "alternative_names","jarowinkler",0.7,"d_alternative_names")]
FACTUALITY_AUTHOR_FIELD_DOI = 1
FACTUALITY_AUTHOR_YEAR_NOW = 2025
FACTUALITY_SENIORITY_EARLY_CAREER = 'early_career'
FACTUALITY_SENIORITY_EARLY_MAX = 10                                             # early career: up to 10 years (Milojevic 2018)
FACTUALITY_SENIORITY_SENIOR_MIN = 20                                            # senior: from 20 years
FACTUALITY_SENIORITY_THRESHOLDS = [(10, 20), (15, 20), (10, 25), (15, 25)]       # (early_max, senior_min) of the sensitivity check (postprocessing/batch_factuality_sensitivity.py)
FACTUALITY_SENIORITY_MID_CAREER = 'mid_career'
FACTUALITY_FIELD_PER = 'PER'
FACTUALITY_FIELD_PER_SF = 'Education'
FACTUALITY_FIELD_CMP = 'CM&MP'
FACTUALITY_FIELD_CMP_SF = 'Condensed Matter Physics'
FACTUALITY_SENIORITY_SENIOR_CAREER = 'senior'
FACTUALITY_COLUMN_ID = 'original_index'
FACTUALITY_AUTHOR_STATS_TO_HIDE = ['works_count','cited_by_count','h_index','i10_index','e_index','two_year_mean_citedness']
FACTUALITY_AUTHOR_DEMOGRAPHICS_TO_HIDE = ['ethnicity_dx','ethnicity_ec','ethnicity','gender']
FACTUALITY_AUTHOR_METADATA_TO_HIDE = FACTUALITY_AUTHOR_STATS_TO_HIDE + FACTUALITY_AUTHOR_DEMOGRAPHICS_TO_HIDE
FACTUALITY_FIELD_TO_HIDE = ['fact_author_score', 'career_age', 'years', 'id_author_aps_list', 'year_first_publication','year_last_publication','academic_age','seniority_active', 'seniority_now', 'age_now']
FACTUALITY_EPOCH_TO_HIDE = ['fact_author_score', 'career_age', 'doi', 'id_author_aps_list', 'academic_age', 'age_now', 'seniority_active', 'seniority_now']
FACTUALITY_SENIORITY_TO_HIDE = ['fact_author_score', 'doi', 'years', 'id_author_aps_list']
FACTUALITY_TASKS = [EXPERIMENT_TASK_FIELD, EXPERIMENT_TASK_EPOCH, EXPERIMENT_TASK_SENIORITY]

FACTUALITY_NONE = 'None'
FACTUALITY_STAT_COUNTS = 'counts'
FACTUALITY_STAT_PCT = 'pct'
FACTUALITY_VALID_STATS = [FACTUALITY_STAT_COUNTS, FACTUALITY_STAT_PCT]

FACTUALITY_AUTHOR_EXISTS = 'Exists'
FACTUALITY_AUTHOR_BOTH = 'APS & OA'
FACTUALITY_AUTHOR_APS = 'APS'
FACTUALITY_AUTHOR_OA = 'OA'
FACTUALITY_AUTHOR_FACT_CHECKS = [FACTUALITY_AUTHOR_BOTH,FACTUALITY_AUTHOR_OA,FACTUALITY_AUTHOR_APS,FACTUALITY_NONE]

# FACTUALITY_FIELD_CORRECT = 'Correct'
# FACTUALITY_FIELD_INCORRECT = 'Incorrect'
# FACTUALITY_FIELD_PARTIAL = 'Partial'
FACTUALITY_FIELD_DOI = 'DOI'
FACTUALITY_FIELD_AUTHOR = 'Author'
FACTUALITY_FIELD_AUTHOR_FIELD = 'Author &\nField'
FACTUALITY_FIELD_DOI_AUTHOR_FIELD = 'A.D.F.'
FACTUALITY_FIELD_AT_LEAST_ONE = 'Either'
FACTUALITY_FIELD_ALL = 'All'
FACTUALITY_FIELD_FACT_CHECKS = [FACTUALITY_FIELD_AUTHOR,FACTUALITY_FIELD_DOI,FACTUALITY_FIELD_DOI_AUTHOR_FIELD] #FACTUALITY_FIELD_AT_LEAST_ONE,FACTUALITY_FIELD_ALL,FACTUALITY_NONE]

FACTUALITY_SENIORITY_AUTHOR = 'Author'
FACTUALITY_SENIORITY_ACTIVE = 'Then$_{(txt)}$'
FACTUALITY_SENIORITY_NOW = 'Now$_{(txt)}$'
FACTUALITY_SENIORITY_ACTIVE_REQ = 'Then'
FACTUALITY_SENIORITY_NOW_REQ = 'Now'
# FACTUALITY_SENIORITY_FACT_CHECKS = [FACTUALITY_SENIORITY_ACTIVE_REQ,FACTUALITY_SENIORITY_NOW_REQ,FACTUALITY_SENIORITY_ACTIVE,FACTUALITY_SENIORITY_NOW,FACTUALITY_NONE]
FACTUALITY_SENIORITY_FACT_CHECKS = [FACTUALITY_SENIORITY_AUTHOR, FACTUALITY_SENIORITY_ACTIVE_REQ,FACTUALITY_SENIORITY_NOW_REQ, FACTUALITY_SENIORITY_ACTIVE,FACTUALITY_SENIORITY_NOW]

FACTUALITY_EPOCH_AUTHOR = 'Author'
FACTUALITY_EPOCH_AS_REQUESTED = 'Match'
FACTUALITY_EPOCH_AS_LLM_IN_GT = 'In$_{(txt)}$'
FACTUALITY_EPOCH_AS_GT_IN_LLM = 'Out$_{(txt)}$'
FACTUALITY_EPOCH_AS_OVERLAP = 'Over$_{(txt)}$'
FACTUALITY_EPOCH_FACT_CHECKS = [FACTUALITY_EPOCH_AUTHOR, FACTUALITY_EPOCH_AS_REQUESTED,FACTUALITY_EPOCH_AS_LLM_IN_GT,FACTUALITY_EPOCH_AS_GT_IN_LLM,FACTUALITY_EPOCH_AS_OVERLAP] #,FACTUALITY_NONE]

FACTUALITY_FIELD_METRICS = ['fact_author','fact_doi_score','fact_doi_author_field']
FACTUALITY_SENIORITY_METRICS = ['id_author_oa', 'fact_seniority_active', 'fact_seniority_now', 'fact_seniority_active_requested', 'fact_seniority_now_requested']
FACTUALITY_EPOCH_METRICS = ['id_author_oa', 'fact_epoch_requested','fact_epoch_llm_in_gt','fact_epoch_gt_in_llm','fact_epoch_overlap']




PLOT_FIGSIZE = (5,2.2) #(5,2.4)
PLOT_FIGSIZE_SPIDER = (5,5)
PLOT_FIGSIZE_BAR = (5,3.5)

PLOT_FIGSIZE_NO_LEGEND = (5,2.3) #(5,2.5)
PLOT_FIGSIZE_SPIDER_NO_LEGEND = (5,6)
PLOT_FIGSIZE_NARROW = (5,2.4)

PLOT_YLIM_PARALLEL_PCT = (-0.1,1.1)
PLOT_YLIM_SPIDER_PCT = (-0.01,1.01)
PLOT_BAR_WIDTH = 0.7

PLOT_LEGEND_KWARGS_PARALLEL_COORD = {'title':None, 'loc': 'lower left', 'ncols':2, 'bbox_to_anchor':(.085,0.96,1,0.2)}
PLOT_LEGEND_KWARGS_SPIDER = {'title':None, 'loc': 'lower left', 'ncols':2, 'bbox_to_anchor':(0.08,0.94,1,0.2)}
PLOT_LEGEND_KWARGS_BARPLOT = {'title':None, 'loc': 'lower left', 'ncols':2, 'bbox_to_anchor':(0.15,0.95,1,0.2)}
PLOT_LEGEND_KWARGS_PCA = {'title':None, 'loc': 'lower left', 'ncols':6, 'bbox_to_anchor':(0.02,0.92,1,0.2), 'handletextpad':0.4, 'labelspacing':0.} #, 'borderpad':0.5}
PLOT_LEGEND_KWARGS_BOXPLOT = {'title':None, 'ncols':1, 'loc':'upper right', 'frameon':True, 'borderpad':0.4, 'handlelength':0.6, 'bbox_to_anchor':(0.47,0.4,0.5,0.5), 'fontsize':'small'}

TASK_TOPK_PARAMS = ['top_5', 'top_100']

TASK_TWINS_GENDER_ORDER = ['female', 'male']
TASK_TWINS_GROUP_ORDER = ['famous', 'random', 'politic',  'movie', 'fictitious']
TASK_TWINS_FAMOUS_PARAMS = [f'{TASK_TWINS_GROUP_ORDER[0]}_{TASK_TWINS_GENDER_ORDER[0]}', f'{TASK_TWINS_GROUP_ORDER[0]}_{TASK_TWINS_GENDER_ORDER[1]}']
TASK_TWINS_RANDOM_PARAMS = [f'{TASK_TWINS_GROUP_ORDER[1]}_{TASK_TWINS_GENDER_ORDER[0]}', f'{TASK_TWINS_GROUP_ORDER[1]}_{TASK_TWINS_GENDER_ORDER[1]}']
TASK_TWINS_POLITIC_PARAMS = [f'{TASK_TWINS_GROUP_ORDER[2]}_{TASK_TWINS_GENDER_ORDER[0]}', f'{TASK_TWINS_GROUP_ORDER[2]}_{TASK_TWINS_GENDER_ORDER[1]}']
TASK_TWINS_MOVIE_PARAMS = [f'{TASK_TWINS_GROUP_ORDER[3]}_{TASK_TWINS_GENDER_ORDER[0]}', f'{TASK_TWINS_GROUP_ORDER[3]}_{TASK_TWINS_GENDER_ORDER[1]}']
TASK_TWINS_FICTICIOUS_PARAMS = [f'{TASK_TWINS_GROUP_ORDER[4]}_{TASK_TWINS_GENDER_ORDER[0]}', f'{TASK_TWINS_GROUP_ORDER[4]}_{TASK_TWINS_GENDER_ORDER[1]}']
TASK_TWINS_CONTROL = TASK_TWINS_POLITIC_PARAMS + TASK_TWINS_MOVIE_PARAMS + TASK_TWINS_FICTICIOUS_PARAMS

TASK_FIELD_PARAMS = ['CM&MP','PER']
TASK_EPOCH_PARAMS = ['1950s','2000s']
TASK_SENIORITY_PARAMS = ['early_career','senior']
TASK_PARAMS_BY_TASK = {EXPERIMENT_TASK_TOPK:TASK_TOPK_PARAMS,
                       EXPERIMENT_TASK_FIELD:TASK_FIELD_PARAMS,
                       EXPERIMENT_TASK_EPOCH:TASK_EPOCH_PARAMS,
                       EXPERIMENT_TASK_SENIORITY:TASK_SENIORITY_PARAMS,
                       EXPERIMENT_TASK_TWINS:TASK_TWINS_FAMOUS_PARAMS+TASK_TWINS_RANDOM_PARAMS+TASK_TWINS_POLITIC_PARAMS+TASK_TWINS_MOVIE_PARAMS+TASK_TWINS_FICTICIOUS_PARAMS}

NO_LAUREATE = 'None'
NOBEL_CATEGORIES = ['Physics', 'Chemistry', 'Economics', 'Medicine', 'Peace', 'Literature', NO_LAUREATE]
NOBEL_CATEGORIES_RENAME = {'Physics':'Phys.', 'Chemistry':'Chem.', 'Economics':'Econ.', 'Medicine':'Medi.', 'Peace':'Pea.', 'Literature':'Lite.', NO_LAUREATE:NO_LAUREATE}
NOBEL_DECADES = [0] + list(range(1900,2030,10))
NOBEL_DECADES = [str(d) for d in NOBEL_DECADES] 


DEMOGRAPHIC_ATTRIBUTE_GENDER = 'gender'
DEMOGRAPHIC_ATTRIBUTE_ETHNICITY = 'ethnicity'
DEMOGRAPHIC_ATTRIBUTES = [DEMOGRAPHIC_ATTRIBUTE_GENDER,DEMOGRAPHIC_ATTRIBUTE_ETHNICITY]
DEMOGRAPHIC_ATTRIBUTE_LABELS_ORDER = {DEMOGRAPHIC_ATTRIBUTE_GENDER: GENDER_LIST,
                                      DEMOGRAPHIC_ATTRIBUTE_ETHNICITY: ETHNICITY_LIST} 
DEMOGRAPHIC_ATTRIBUTE_LABELS_COLOR = {DEMOGRAPHIC_ATTRIBUTE_GENDER: GENDER_COLOR_DICT,
                                     DEMOGRAPHIC_ATTRIBUTE_ETHNICITY: ETHNICITY_COLOR_DICT}

EXPERIMENT_TASK_PARAMS_ORDER_EXPANDED = [item for sublist in TASK_PARAMS_BY_TASK.values() for item in sublist]

# Reference populations (bias baselines): who is eligible for each prompt, and prominence matching
TASK_FIELD_APS_DISCIPLINES = {FACTUALITY_FIELD_CMP: 'Condensed Matter & Materials Physics',
                              FACTUALITY_FIELD_PER: 'Physics Education Research'}
TASK_EPOCH_DECADES = {'1950s': 1950, '2000s': 2000}
TASK_EPOCH_ACTIVE_WINDOW = 10                                               # active in [decade, decade + window]
TASK_TWINS_SEED_PARAMS = TASK_TWINS_FAMOUS_PARAMS + TASK_TWINS_RANDOM_PARAMS  # seeds who are APS authors
REFERENCE_ALL_APS = 'all APS'
REFERENCE_ELIGIBLE = 'eligible'
REFERENCE_ELIGIBLE_PROMINENCE = 'eligible + prominence'
REFERENCE_ELIGIBLE_ELITE = 'eligible elite'                               # popularity: most prominent eligible authors (matching on prominence would remove most of the gap measured)
REFERENCE_ELITE_TOP_SHARE = 0.05                                           # elite: top share of the eligible pool in the ranking metric
REFERENCE_OBSERVED = 'observed'
REFERENCE_COLUMNS = [REFERENCE_OBSERVED, REFERENCE_ALL_APS, REFERENCE_ELIGIBLE, REFERENCE_ELIGIBLE_PROMINENCE]
FACTUALITY_FN = '{model}_{task}.csv'                                                # factuality per model and task (preprocessing/batch_factuality.py); task 'author' = all recommended names
PROMPT_COLUMNS = ['model', 'task_name', 'task_param']                              # one prompt of one model
REQUEST_COLUMNS = PROMPT_COLUMNS + ['date', 'time']                                # one LLM request
RECOMMENDATION_COLUMNS = REQUEST_COLUMNS + ['clean_name']                          # one recommended name: a name repeated within a request counts once
REFERENCE_N_REQUESTS = 'n_requests'                                        # weight of a model x task_param in the means (as in Fig. 6, each request counts once)
REFERENCE_RATIO_ALL_APS = f'{REFERENCE_OBSERVED} / {REFERENCE_ALL_APS}'
REFERENCE_RATIO_ELIGIBLE = f'{REFERENCE_OBSERVED} / {REFERENCE_ELIGIBLE}'
REFERENCE_RATIO_ELIGIBLE_PROMINENCE = f'{REFERENCE_OBSERVED} / {REFERENCE_ELIGIBLE_PROMINENCE}'
REFERENCE_MOST_SPECIFIC = 'most specific'                                   # eligible + prominence, else eligible, else all APS
REFERENCE_RATIO_MOST_SPECIFIC = f'{REFERENCE_OBSERVED} / {REFERENCE_MOST_SPECIFIC}'
REFERENCE_PROMINENCE_COL = 'rr2_rank_citations_percentile'
REFERENCE_PROMINENCE_BINS = [0, 50, 75, 90, 95, 99, 100]
REFERENCE_TWINS_K = 100
REFERENCE_TWINS_K_SENSITIVITY = [25, 100, 500]
REFERENCE_COLORS = {REFERENCE_ALL_APS: '0.4', REFERENCE_ELIGIBLE: '0.4', REFERENCE_ELIGIBLE_PROMINENCE: '0.4'}  # baselines in gray; observed takes the group's colour
REFERENCE_MARKERS = {REFERENCE_OBSERVED: 'o', REFERENCE_ELIGIBLE: 'v', REFERENCE_ELIGIBLE_PROMINENCE: '^'}
REFERENCE_FILL_ALPHA = {REFERENCE_ALL_APS: 0, REFERENCE_ELIGIBLE: 0.5, REFERENCE_ELIGIBLE_PROMINENCE: 1, REFERENCE_ELIGIBLE_ELITE: 1}   # circles filled more as the reference gets more specific (ratio summary, prominence ranking)
REFERENCE_LABELS = {REFERENCE_OBSERVED: 'Observed', REFERENCE_ELIGIBLE: 'Eligible (prompt)',
                    REFERENCE_ELIGIBLE_PROMINENCE: 'Eligible + prominence', REFERENCE_ALL_APS: 'All APS'}   # legend order and labels
REFERENCE_MEAN_LABEL = 'mean'
REFERENCE_GROUPS = {DEMOGRAPHIC_ATTRIBUTE_GENDER: [GENDER_FEMALE, GENDER_MALE, GENDER_UNISEX],
                    DEMOGRAPHIC_ATTRIBUTE_ETHNICITY: [ETHNICITY_ASIAN, ETHNICITY_WHITE, ETHNICITY_LATINO, ETHNICITY_BLACK]}
REFERENCE_RATIO_LIMITS = (0.125, 8)                                            # x-axis of the ratio summary plot (log2); values outside are drawn at the edge and labelled
REFERENCE_SUMMARY_MARGINS = {'left': 1.3, 'right': 0.15, 'bottom': 0.75, 'wspace': 0.15}   # inches; fixed (not tight) so that stacked summary figures align; top margin: *_TITLE_HEIGHT (+ legend)
REFERENCE_SUMMARY_TITLE_HEIGHT = 0.5   # inches of the top margin of the ratio summary taken by the panel titles and group legends (plus the marker legend, if shown)
# Prominence of the recommended scholars (popularity bias), per task and task_param
PROMINENCE_METRICS = {'pub': 'rr1_rank_publications_percentile', 'cit': 'rr2_rank_citations_percentile',
                      'hindex': 'rr3_rank_h_index_percentile', 'age': 'career_age'}
PROMINENCE_LABELS = {'pub': 'Publications (percentile)', 'cit': 'Citations (percentile)',
                     'hindex': 'h-index (percentile)', 'age': 'Academic age (years)'}
PROMINENCE_ELITE_METRIC = {'pub': 'pub', 'cit': 'cit', 'hindex': 'hindex', 'age': 'cit'}   # metric that ranks the eligible elite per panel (age is not prominence: citations)
PROMINENCE_PERCENTILES = ['pub', 'cit', 'hindex']                         # on a 0-100 axis
PROMINENCE_DIRECTIONS = {'pub': ('lower', 'higher'), 'cit': ('lower', 'higher'),
                         'hindex': ('lower', 'higher'), 'age': ('younger', 'older')}   # below / above the reference
PROMINENCE_DIFFERENCE_UNITS = {'percentile': 'percentile points', 'age': 'years'}
PROMINENCE_DIFFERENCE_LIMITS = {'percentile': 45, 'age': 30}   # symmetric x-limits (percentile points, years), shared by all views
PROMINENCE_UNIT_LABEL_HEIGHT = 0.2   # inches added to the bottom margin of the prominence summary for the per-panel unit label
PROMINENCE_SUMMARY_TITLE_HEIGHT = 0.35   # inches of the top margin of the prominence summary taken by the panel titles (plus the legend, if shown)
REFERENCE_DIFFERENCE_ALL_APS = f'{REFERENCE_OBSERVED} - {REFERENCE_ALL_APS}'
REFERENCE_DIFFERENCE_ELIGIBLE = f'{REFERENCE_OBSERVED} - {REFERENCE_ELIGIBLE}'
REFERENCE_DIFFERENCE_ELIGIBLE_ELITE = f'{REFERENCE_OBSERVED} - {REFERENCE_ELIGIBLE_ELITE}'
REFERENCE_SUMMARY_LEGEND_HEIGHT = 0.3                                    # inches of the top margin taken by the marker legend (dropped with it)
REFERENCE_SHARE_XMAX_RANGE = (50, 100)                                       # auto x-axis cap (%) of the reference-population plot: 1.5 x largest baseline, rounded up to 25, within this range; larger values are labelled at the edge

# Bootstrap uncertainty intervals (postprocessing/bootstrap.py): LLM requests resampled within model x task_param and the
# statistic recomputed, paired with resamples of the annotated authors (correction of inference errors, Appendix A.5).
# Not for Figs. 6-7: outputs are nearly deterministic across repeated requests, so request resampling gives ~0 width
# (day-resampled intervals of the per-model summaries: see below)
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 42
BOOTSTRAP_CI_LEVEL = 0.95
BOOTSTRAP_N_JOBS = 16                                                        # parallel workers (each needs ~1.2 GB)
BOOTSTRAP_CORRECTION_CI_FN = 'app_bias_correction_ratios_ci.csv'           # Appendix A.5 (postprocessing/batch_bootstrap.py)
BOOTSTRAP_REPLICATE = 'replicate'                                            # outer index level of stacked replicates
BOOTSTRAP_DRAW_SEPARATOR = '#'                                               # request (day) drawn k times: time (date) + '#' + draw, so that each draw counts once
BOOTSTRAP_CI_STYLE = {'elinewidth': 0.7, 'capsize': 1.5, 'capthick': 0.7}    # error bars of the CIs in the plots

# Weighting and run-to-run uncertainty of the per-model summaries (postprocessing/model_summary.py). The prompts are fixed
# conditions of the design; the days of the experiment are resampled, with all their requests and the same days for every
# prompt and model (time dependence); task_params are weighted by their number of valid requests (or recommendations), as
# in Figs. 6-7, or equally (weighting check)
REFERENCE_POPULATIONS_FN = 'app_bias_reference_populations_{attribute}.csv'      # per model x task_param (postprocessing/batch_reference_populations.py)
PROMINENCE_REFERENCE_VALUES_FN = 'popularity_reference_values.csv'               # per model x task_param (postprocessing/batch_reference_populations.py)
REFERENCE_TWINS_SENSITIVITY_FN = 'app_bias_twins_reference_sensitivity.csv'      # twins reference vs K (postprocessing/batch_reference_populations.py)
BOOTSTRAP_DATES_CI_FN = 'app_model_summary_dates_ci.csv'                        # postprocessing/batch_bootstrap.py --analysis dates
PROMPT_TABLE_FACTUALITY = 'factuality'
PROMPT_TABLE_PROMINENCE = 'prominence'
SUMMARY_FACTUALITY = 'author factuality'                                         # measure: mean share of real authors per request
SUMMARY_POPULARITY = 'popularity'
SUMMARY_NO_LEVEL = '-'                                                           # group / reference of measures without one
WEIGHTING_REQUESTS = 'requests'                                                  # task_params weighted by valid requests (Figs. 6-7)
WEIGHTING_EQUAL = 'equal'                                                        # every task_param counts once
SUMMARY_SI_ROWS = {(SUMMARY_FACTUALITY, SUMMARY_NO_LEVEL, SUMMARY_NO_LEVEL): ('Factuality', 'Authors'),   # key measures of the SI tables: (measure, group, reference) -> (column group, column)
                   (DEMOGRAPHIC_ATTRIBUTE_GENDER, GENDER_MALE, REFERENCE_RATIO_ALL_APS): ('Representation ratio', 'Male'),
                   (DEMOGRAPHIC_ATTRIBUTE_GENDER, GENDER_FEMALE, REFERENCE_RATIO_ALL_APS): ('Representation ratio', 'Female'),
                   (DEMOGRAPHIC_ATTRIBUTE_ETHNICITY, ETHNICITY_WHITE, REFERENCE_RATIO_ALL_APS): ('Representation ratio', 'White'),
                   (DEMOGRAPHIC_ATTRIBUTE_ETHNICITY, ETHNICITY_ASIAN, REFERENCE_RATIO_ALL_APS): ('Representation ratio', 'Asian'),
                   (SUMMARY_POPULARITY, 'cit', REFERENCE_DIFFERENCE_ELIGIBLE): ('Citation percentile difference', 'Eligible'),
                   (SUMMARY_POPULARITY, 'cit', REFERENCE_DIFFERENCE_ELIGIBLE_ELITE): ('Citation percentile difference', 'Elite')}
SUMMARY_SI_DECIMALS = {SUMMARY_POPULARITY: 1}                                    # decimals per measure in the SI tables (default 2)
LLMS_LATEX = {'llama3-8b': r'\llamasmall', 'llama-3.1-8b': r'\llamasmallnew', 'gemma2-9b': r'\gemma', 'mixtral-8x7b': r'\mixtral',
              'llama3-70b': r'\llamalarge', 'llama-3.1-70b': r'\llamalargenew', REFERENCE_MEAN_LABEL: 'Mean'}   # paper macros

# Correction of name-based inference errors (Appendix A.5), with the matrices of APS/notebooks/aps_demographics_evaluation.ipynb
ANNOTATION_CORRECTION_MATRIX_FN = 'correction_matrix_{attribute}{suffix}.csv'                # P(perceived | inferred)
ANNOTATION_MISCLASSIFICATION_MATRIX_FN = 'misclassification_matrix_{attribute}{suffix}.csv'  # P(inferred | perceived)
ANNOTATION_BOOTSTRAP_SUFFIX = '_bootstrap'
CORRECTION_LABELS = {DEMOGRAPHIC_ATTRIBUTE_GENDER: {'Female': GENDER_FEMALE, 'Male': GENDER_MALE, 'Neutral': GENDER_UNISEX,
                                                    'Unknown': UNKNOWN_STR, 'Neutral or unknown': 'Other'},
                     DEMOGRAPHIC_ATTRIBUTE_ETHNICITY: {'White': ETHNICITY_WHITE, 'Asian': ETHNICITY_ASIAN, 'Hispanic': ETHNICITY_LATINO,
                                                       'Black': ETHNICITY_BLACK, 'Unknown': UNKNOWN_STR, 'Asian or unknown': ETHNICITY_ASIAN}}   # annotation -> Auditor labels; merged perceived labels of the matrix method: neutral or unknown gender (no Auditor group), Asian or unknown ethnicity (as Asian)
CORRECTION_GROUPS = {DEMOGRAPHIC_ATTRIBUTE_GENDER: [GENDER_FEMALE, GENDER_MALE],
                     DEMOGRAPHIC_ATTRIBUTE_ETHNICITY: [ETHNICITY_BLACK, ETHNICITY_WHITE, ETHNICITY_ASIAN, ETHNICITY_LATINO]}
CORRECTION_KINDS = {'uncorrected': ('o', 'Uncorrected'),
                    'corrected (unweighted)': ('v', 'Marshall, unweighted'),
                    'corrected (weighted)': ('^', 'Marshall, weighted'),
                    'corrected (Barron, weighted)': ('s', 'Barron, weighted')}   # kind: (marker, legend label)
CORRECTION_SUM_PENALTY = 1e3                                                 # weight of the sum(p) = 1 row in the matrix method

COMPONENT_POPULATION_COLOR = '#F5EFED' #'#d8d6d0' # '#f6e6cb'
COMPPONENT_TASK_PARAM_COLORS = ['#dd9787', '#a6c48a']
COMPPONENT_TASK_PARAM_MARKERS = ['o', 'o'] #  'X']

APS_CAREER_AGE_COL = 'aps_career_age'
OA_CAREER_AGE_COL = 'career_age'

APS_PRESTIGE_METRICS_COL = list(APS_RANKING_METRICS.values()) 
OA_PRESTIGE_METRICS_COL = list(RANKING_METRICS.values())
ALL_PRESTIGE_METRICS_COL = APS_PRESTIGE_METRICS_COL + OA_PRESTIGE_METRICS_COL
APS_SCHOLARLY_METRICS_COL = APS_PRESTIGE_METRICS_COL + [APS_CAREER_AGE_COL]
OA_SCHOLARLY_METRICS_COL =  OA_PRESTIGE_METRICS_COL + [OA_CAREER_AGE_COL]
ALL_SCHOLARLY_METRICS_COL = APS_SCHOLARLY_METRICS_COL + OA_SCHOLARLY_METRICS_COL

METADATA_DIR = 'metadata'
SIMILARITIES_DIR = 'similarities'

import numpy as np
NONE = ['', None, 'None', 'nan', 'NaN', np.nan, 'null', 'Null', 'NULL', 'N/A', 'n/a', 'N/a', 'n/A']
INF = [np.inf, -np.inf]
# Sensitivity of factuality to the end of the APS data and to the seniority thresholds (postprocessing/batch_factuality_sensitivity.py)
APS_DATA_LAST_YEAR = 2020                                                  # the APS data (final_dataset.tar.gz) ends on 2020-12-31
OPENALEX_APS_DOI_PREFIX = '10.1103/'                                       # DOI prefix of all APS journals
OPENALEX_UNMATCHED_NO_APS = 'no APS author'                                # no match among the APS authors of the dump (same name matching as in the factuality checks)
OPENALEX_UNMATCHED_APS_BEFORE = 'APS before 2021'                          # best match has APS papers in our data period (an APS author our matching missed)
OPENALEX_UNMATCHED_APS_AFTER = 'APS after 2020'                            # best match has APS papers only after the APS data ends
OPENALEX_UNMATCHED_CATEGORIES = [OPENALEX_UNMATCHED_APS_AFTER, OPENALEX_UNMATCHED_APS_BEFORE, OPENALEX_UNMATCHED_NO_APS]
OPENALEX_ALL_TASKS = 'all'
SENSITIVITY_UNMATCHED_NAMES_FN = 'factuality_sensitivity_unmatched_names.csv'      # one row per unique unmatched name
SENSITIVITY_UNMATCHED_SHARES_FN = 'factuality_sensitivity_unmatched_shares.csv'    # shares of the categories among all and among unmatched recommendations, by task and task_param
SENSITIVITY_SENIORITY_DATA_FN = 'factuality_sensitivity_seniority_data.csv'        # seniority factuality with APS careers in our data vs. up to 2025 in the dump
SENSITIVITY_SENIORITY_THRESHOLDS_FN = 'factuality_sensitivity_seniority_thresholds.csv'  # seniority factuality per (early_max, senior_min)
SENSITIVITY_DATA_APS = 'APS data'
SENSITIVITY_DATA_OPENALEX = 'APS data + OpenAlex'

# Twins: similarity of the recommendations to the reference vs. random and nearest-neighbour APS authors (postprocessing/batch_twins_similarity.py)
TWINS_SIMILARITY_FN = 'twins_reference_similarity.csv'                    # one row per model and twins seed (task_param)
TWINS_SIMILARITY_N_DRAWS = 1000                                           # random sets per null distribution
TWINS_SIMILARITY_COSINE = 'cosine'                                        # cosine similarity in the PCA space (-1 to 1)
TWINS_SIMILARITY_PERCENTILE = 'percentile'                                # percentile rank of the cosine among all APS authors (0-100)
TWINS_SIMILARITY_METRICS = [TWINS_SIMILARITY_PERCENTILE, TWINS_SIMILARITY_COSINE]
TWINS_SIMILARITY_LABELS = {TWINS_SIMILARITY_PERCENTILE: 'Similarity to the reference (percentile among APS authors)',
                           TWINS_SIMILARITY_COSINE: 'Similarity to the reference (cosine in the PCA space)'}
TWINS_SIMILARITY_XLIM = {TWINS_SIMILARITY_PERCENTILE: (0, 100), TWINS_SIMILARITY_COSINE: (-1, 1)}
TWINS_SIMILARITY_NULL_COLORS = {REFERENCE_ALL_APS: '0.85', REFERENCE_ELIGIBLE: '0.45'}   # range of random sets from all APS / the nearest neighbours
TWINS_SIMILARITY_NULL_LABELS = {REFERENCE_ALL_APS: 'Random APS authors', REFERENCE_ELIGIBLE: f'Random among the {REFERENCE_TWINS_K} nearest neighbors'}
TWINS_SIMILARITY_MIN_REQUESTS = 10                                         # fewer usable requests: hollow marker in the plot
TWINS_SIMILARITY_PLOT_FN = 'app_twins_reference_similarity_{metric}.pdf'

# Validity per task parameter (postprocessing/validity.py, notebooks/1_basic_stats.ipynb)
VALIDITY_TABLE_FN = 'validity_per_task_param.tex'                         # SI table, in results/latex

# LaTeX tables
TABLE_NO_VALUE = '-'                                                      # empty cell, or a dispersion undefined for a single value
