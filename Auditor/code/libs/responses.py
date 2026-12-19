import pandas as pd

from libs import io
from libs import constants

def read_responses(valid_responses_dir: str, model: str, task: str) -> pd.DataFrame:
    """
    Read responses from valid_responses_dir and return a DataFrame
    """
    try:
        fn = io.get_files(io.path_join(valid_responses_dir), f"{model}.csv")[0]
        df = io.read_csv(fn, index_col=0)
        if task is not None and task != constants.FACTUALITY_AUTHOR:
            df = df.query("task_name == @task")
        
        io.printf(f"Data loaded from {fn}")
        io.printf(f"Data shape: {df.shape}")

    except Exception as e:
        io.printf(f"Error: {e}")
        df = None
    
    return df


def read_factuality(factuality_dir, task, models=constants.LLMS):
    """
    The factuality files of all models for one task, one row per name and request, as saved by
    preprocessing/batch_factuality.py ({model}_{task}.csv in factuality_dir).
    """
    return io.pd.concat([io.read_csv(io.path_join(factuality_dir, constants.FACTUALITY_FN.format(model=model, task=task)), index_col=0)
                         for model in models], ignore_index=True)


def read_recommendations(factuality_dir, models=constants.LLMS):
    """
    The recommended names of all models and tasks ({model}_author.csv in factuality_dir).
    """
    return read_factuality(factuality_dir, constants.FACTUALITY_AUTHOR, models)


def drop_duplicate_recommendations(df_authors):
    """
    The recommendations with every name counted once per request (RECOMMENDATION_COLUMNS): the factuality files
    (results/factuality) keep the names a model repeats within a response, but every measure counts each name once.
    """
    return df_authors.drop_duplicates(subset=constants.RECOMMENDATION_COLUMNS)
