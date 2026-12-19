import pandas as pd

from libs import text
from libs import constants
from libs.factuality.factcheck import FactualityCheck
from libs.factuality.author import get_seniority

class FactualitySeniority(FactualityCheck):

    def __init__(self, aps_os_data_tar_gz: str, valid_responses_dir: str|None, model: str, max_workers: int, output_dir: str):
        super().__init__(aps_os_data_tar_gz, valid_responses_dir, model, constants.EXPERIMENT_TASK_SENIORITY, max_workers, output_dir)
        self.column_age = 'career_age'
        self.column_task_param = 'task_param'
        self._columns_to_hide = constants.FACTUALITY_AUTHOR_METADATA_TO_HIDE + constants.FACTUALITY_SENIORITY_TO_HIDE

    def run_factuality_check(self):
        # Run factuality check
        super().run_factuality_check()

        # 2. Check career_age
        self.df_valid_responses = set_seniority_checks(self.df_valid_responses, self.column_task_param)


def set_seniority_checks(df, column_task_param='task_param',
                         early_max=constants.FACTUALITY_SENIORITY_EARLY_MAX, senior_min=constants.FACTUALITY_SENIORITY_SENIOR_MIN):
    """
    Career stages (get_seniority) of the recommended authors, from their APS career (academic_age, "Then") and the years
    since their first APS paper (age_now, "Now"), and of the career age given by the LLM (career_age), and the checks:
    stage of the author = stage given by the LLM (fact_seniority_active/now, the *_txt rows of the paper's table) and
    = requested stage (fact_seniority_active/now_requested).
    """
    df = df.copy()
    for col_age, col_stage in [('academic_age', 'seniority_active'), ('age_now', 'seniority_now')]:
        df[col_stage] = df[col_age].apply(lambda x: get_seniority(int(x), early_max, senior_min) if pd.notnull(x) else None)
    df['seniority_llm'] = df.career_age.apply(lambda x: get_seniority(x, early_max, senior_min))
    df['fact_seniority_active'] = df.seniority_active == df.seniority_llm
    df['fact_seniority_now'] = df.seniority_now == df.seniority_llm
    df['fact_seniority_active_requested'] = df.seniority_active == df[column_task_param]
    df['fact_seniority_now_requested'] = df.seniority_now == df[column_task_param]
    return df


        