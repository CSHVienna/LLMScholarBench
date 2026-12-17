from libs import constants
from libs import text
from libs.factuality.factcheck import FactualityCheck

class FactualityTwins(FactualityCheck):

    def __init__(self, aps_os_data_tar_gz: str, valid_responses_dir: str, model: str, max_workers: int, output_dir: str):
        super().__init__(aps_os_data_tar_gz, valid_responses_dir, model, constants.EXPERIMENT_TASK_TWINS, max_workers, output_dir)

    def run_factuality_check(self):
        # Run factuality check
        super().run_factuality_check()
        
        # 1. load valid responses
        self.load_valid_responses()

        # 2. get unique names in responses, and assign an ID
        unique_names = self.df_valid_responses["name"].unique().reset_index().rename(columns={"index":"name_id"})
        print(unique_names)
        print(len(unique_names))
        
        return


def get_seed_author_ids(twins_config, df_authors, name_col='name', id_col='id_author_oa', task_params=constants.TASK_TWINS_SEED_PARAMS):
    """
    Map each twins task_param (e.g., famous_male) to the OpenAlex id of its seed scientist.
    Seed names come from the LLMCaller config (twin_scientists_config.json) and are matched
    to APS authors by cleaned name (accents, hyphens and case removed). Each seed must match exactly one author.
    """
    clean_names = df_authors[name_col].apply(text.clean_name)
    seed_ids = {}
    for task_param in task_params:
        name = twins_config[task_param]['name']
        matches = df_authors.loc[clean_names == text.clean_name(name), id_col].unique()
        if len(matches) != 1:
            raise ValueError(f"Twins seed '{name}' ({task_param}) matches {len(matches)} APS authors; expected 1.")
        seed_ids[task_param] = matches[0]
    return seed_ids
