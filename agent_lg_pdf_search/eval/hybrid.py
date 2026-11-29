"""Compare retrieval by embedding, by BM25 and by both (RRF) on the v3 questions.

Offline: reads a saved index, embeds only the questions (embedding server
on :8082), needs no chat server. Run from the repo root:

    python -m agent_lg_pdf_search.eval.hybrid --index agent_lg_pdf_search/eval/index_v5_chunks500.json
"""
import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from agent_lg_pdf_search import index
from agent_lg_pdf_search.eval.evaluate import HERE, RESULTS, check, load_questions

# A subfolder, because ``evaluate --compare`` reads every JSON directly in RESULTS.
OUT = RESULTS / "retrieval_offline"
CUTOFFS = [1, 3, 5, 10, 20, 50]
WORD = re.compile(r"\w+", re.UNICODE)


def words(text):
    """Lower-case words and numbers of a text; ``1,234`` stays one token as ``1234``."""
    return WORD.findall(re.sub(r"(?<=\d)[,.](?=\d)", "", text.lower()))


class BM25:
    """Okapi BM25 over a list of texts (k1=1.5, b=0.75, as in rank_bm25)."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [Counter(words(text)) for text in texts]
        self.lengths = np.array([sum(doc.values()) for doc in self.docs], dtype=float)
        self.mean_length = self.lengths.mean()
        frequency = Counter(word for doc in self.docs for word in doc)
        count = len(self.docs)
        self.idf = {word: math.log((count - n + 0.5) / (n + 0.5) + 1) for word, n in frequency.items()}
        self.k1, self.b = k1, b
        self.postings = {}
        for number, doc in enumerate(self.docs):
            for word, n in doc.items():
                self.postings.setdefault(word, []).append((number, n))

    def scores(self, query):
        """BM25 score of every text for ``query``."""
        result = np.zeros(len(self.docs))
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.mean_length)
        for word in set(words(query)):
            for number, n in self.postings.get(word, []):
                result[number] += self.idf[word] * n * (self.k1 + 1) / (n + norm[number])
        return result


def rrf(rankings, k=60):
    """Reciprocal rank fusion of several rankings (lists of positions, best first)."""
    fused = Counter()
    for ranking in rankings:
        for rank, position in enumerate(ranking):
            fused[position] += 1 / (k + rank + 1)
    return [position for position, score in fused.most_common()]


class Hit:
    """Stand-in for a LangChain Document, enough for ``evaluate.check``."""

    def __init__(self, metadata):
        self.metadata = metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, default=HERE / "index_v5_chunks500.json")
    parser.add_argument("--questions", type=Path, default=HERE / "questions_v3.json")
    parser.add_argument("--summaries", type=Path, default=None, help="summaries.json to add to the BM25 text")
    parser.add_argument("--label", default="hybrid_v3")
    args = parser.parse_args()

    entries = list(json.loads(args.index.read_text(encoding="utf-8")).values())
    summaries = json.loads(args.summaries.read_text(encoding="utf-8")) if args.summaries else {}
    vectors = np.array([entry["vector"] for entry in entries])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    metadata = [entry["metadata"] for entry in entries]

    def head(entry):
        source = entry["metadata"]["source"]
        return f"{Path(source).stem}\n{summaries.get(source, '')}\n"

    bm25_plain = BM25([entry["text"] for entry in entries])
    bm25_head = BM25([head(entry) + entry["text"] for entry in entries])

    questions = [item for item in load_questions(args.questions) if item["pages"]]
    # PrefixedEmbeddings.embed_documents adds PASSAGE_PREFIX; the parent sends the query prefix only.
    query_vectors = np.array(
        super(index.PrefixedEmbeddings, index.EMBEDDINGS).embed_documents([index.QUERY_PREFIX + item["question"] for item in questions])
    )[:, : vectors.shape[1]]
    query_vectors /= np.linalg.norm(query_vectors, axis=1, keepdims=True)

    depth = max(CUTOFFS)
    methods = ["embed", "bm25", "bm25_head", "rrf", "rrf_head"]
    totals = {method: Counter() for method in methods}
    rows = []
    for item, query in zip(questions, query_vectors):
        embed_rank = list(np.argsort(-(vectors @ query))[:200])
        plain_rank = list(np.argsort(-bm25_plain.scores(item["question"]))[:200])
        head_rank = list(np.argsort(-bm25_head.scores(item["question"]))[:200])
        rankings = {
            "embed": embed_rank,
            "bm25": plain_rank,
            "bm25_head": head_rank,
            "rrf": rrf([embed_rank, plain_rank]),
            "rrf_head": rrf([embed_rank, head_rank]),
        }
        row = {"question": item["question"], "source": item["source"], "pages": item["pages"]}
        for method, ranking in rankings.items():
            hits = [(Hit(metadata[position]), 0.0) for position in ranking[:depth]]
            result = check(hits, item["doc"], item["pages"], CUTOFFS)
            row[method] = result
            totals[method].update({key: value for key, value in result.items() if not key.startswith("recall")})
        rows.append(row)

    count = len(questions)
    print(f"{count} questions, {len(entries)} chunks, index {args.index.name}, summaries {bool(summaries)}")
    print(f"{'method':10} " + " ".join(f"{kind}@{n:<3}" for kind in ("file", "page", "all") for n in (5, 10, 20)))
    summary = {}
    for method in methods:
        summary[method] = {key: round(value / count, 3) for key, value in sorted(totals[method].items())}
        print(f"{method:10} " + " ".join(f"{totals[method][f'{kind}@{n}'] / count:7.0%}" for kind in ("file", "page", "all") for n in (5, 10, 20)))

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{args.label}.json"
    out.write_text(json.dumps({"summary": summary, "index": args.index.name, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
