"""Adds ``doc_hit`` and ``all_pages_hit`` to runs made before ``answers.py`` wrote them.

Run once from the repo root:

    python -m agent_lg_pdf_search.eval.backfill_hits

The chunk ids in ``chunks`` are looked up in the index file that holds all of
them (``eval/index*.json``; every stage's index was kept). ``page_hit`` is
computed again and must equal the saved one, which proves the right index was
found; a run that fails the check, has no matching index or already has the
columns is left as it is. Only the two new columns are written; ``judge`` and
``correct`` are kept.
"""
import json

import pandas as pd

from agent_lg_pdf_search.eval import to_sqlite
from agent_lg_pdf_search.eval.answers import hits_of
from agent_lg_pdf_search.eval.evaluate import HERE, load_questions


def chunk_ids(text):
    return [part.strip() for part in str(text).split(",") if part.strip() and str(text) != "nan"]


def load_indexes():
    """Metadata of every chunk, per index file: ``{file name: {id: metadata}}``."""
    indexes = {}
    for path in sorted(HERE.glob("index*.json")):
        store = json.loads(path.read_text(encoding="utf-8"))
        indexes[path.name] = {key: value["metadata"] for key, value in store.items()}
    return indexes


def backfill(folder, indexes):
    """Add the columns to one run; returns a line describing what was done."""
    description = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    path = folder / "answers.xlsx"
    table = pd.read_excel(path)
    if "doc_hit" in table.columns:
        return "already has doc_hit"
    questions = load_questions(HERE.parents[1] / description["questions_file"])
    if len(questions) != len(table):
        return f"{len(table)} rows, {len(questions)} questions"
    ids = {key for text in table["chunks"].dropna() for key in chunk_ids(text)}
    names = [name for name, chunks in indexes.items() if ids <= chunks.keys()]
    if not names:
        return "no index holds its chunks"
    chunks = indexes[names[0]]
    rows = [hits_of([chunks[key] for key in chunk_ids(text)], item) for text, item in zip(table["chunks"], questions)]
    # Read back from Excel, True/False with empty cells comes as 1.0/0.0/NaN.
    saved = table["page_hit"].astype(float)
    computed = pd.Series([row["page_hit"] for row in rows], dtype=float)
    # A question that failed has no chunks and an empty page_hit; nothing to check there.
    failed = table["chunks"].isna() & saved.isna()
    differs = ~((saved == computed) | (saved.isna() & computed.isna()) | failed)
    if differs.any():
        return f"page_hit differs in {int(differs.sum())} rows with {names[0]}, nothing written"
    at = table.columns.get_loc("page_hit")
    table.insert(at, "doc_hit", [row["doc_hit"] for row in rows])
    table.insert(at + 2, "all_pages_hit", [row["all_pages_hit"] for row in rows])
    table.to_excel(path, index=False)
    return f"written with {names[0]}"


if __name__ == "__main__":
    indexes = load_indexes()
    for folder in to_sqlite.find_runs():
        print(folder.parent.name, folder.name, backfill(folder, indexes))
    to_sqlite.build()
    print("rebuilt", to_sqlite.DATABASE)
