"""
Read-only queries to a local OpenAlex dump (DuckDB). The dump is newer than the APS data (final_dataset.tar.gz ends in
2020), so it shows what the APS data cannot: APS papers from 2021 on, and the authors who wrote them.
"""
import duckdb
import pandas as pd

from libs import constants
from libs import helpers


def connect(openalex_db_fn: str) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(openalex_db_fn, read_only=True)
    con.execute("SET enable_progress_bar = false")
    return con


def get_aps_authors(con: duckdb.DuckDBPyConnection, last_year: int = constants.FACTUALITY_AUTHOR_YEAR_NOW) -> pd.DataFrame:
    """
    The OpenAlex authors with at least one APS paper (DOI prefix OPENALEX_APS_DOI_PREFIX) up to last_year: first and
    last APS year, and their names in the fields of the APS data (get_author_name_fields). Sorted by id, so that name
    matching breaks ties between equally good candidates the same way in every run.
    """
    df = con.sql(f"""
        WITH aps AS (
            SELECT w.publication_year AS year, unnest(w.authorships).author.id AS id_author_oa
            FROM works w
            WHERE w.doi LIKE '{constants.OPENALEX_APS_DOI_PREFIX}%' AND w.publication_year <= {last_year}),
        years AS (
            SELECT id_author_oa, min(year) AS aps_first_year, max(year) AS aps_last_year
            FROM aps GROUP BY id_author_oa)
        SELECT years.*, a.display_name, a.display_name_alternatives AS alternative_names
        FROM years JOIN authors a ON a.id = years.id_author_oa
        ORDER BY years.id_author_oa
    """).df()
    return get_author_name_fields(df)


def get_author_name_fields(df_authors: pd.DataFrame) -> pd.DataFrame:
    """
    The name fields of the APS data (APS_OA_AUTHORS_DEMOGRAPHICS_FN, built by APS/code/batch_authors_demographics.py):
    alternative_names as the text of a list, the longest alternative name, and its first and last words. The newer dump
    adds "Last, First" variants to most authors (rare in the APS data), so these are written "First Last" first;
    otherwise the longest name would often end with the first name, and matching blocks on the last name.
    """
    df = df_authors.copy()
    names = [list(dict.fromkeys(_last_first_to_first_last(n) for n in [*(alternatives if alternatives is not None else []), display_name]))
             for alternatives, display_name in zip(df.alternative_names, df.display_name)]
    df['longest_name'] = [helpers.get_longest_name(n) for n in names]
    df['alternative_names'] = [str(n) for n in names]
    df['first_name'] = df.longest_name.str.split().str[0]
    df['last_name'] = df.longest_name.str.split().str[-1]
    return df


def _last_first_to_first_last(name: str) -> str:
    """ 'Kountouris, George' -> 'George Kountouris'; names with no comma or several commas are kept. """
    parts = name.split(',')
    return f"{parts[1].strip()} {parts[0].strip()}" if len(parts) == 2 else name
