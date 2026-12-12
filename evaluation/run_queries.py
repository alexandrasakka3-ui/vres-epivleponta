from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = ROOT / "evaluation"
sys.path.insert(0, str(ROOT))

from data.search import recommend_supervisors, search


def text_value(value: object, limit: int | None = None) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return text if limit is None else text[:limit]


def main() -> None:
    queries = [
        line.strip()
        for line in (EVALUATION_DIR / "queries.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    if len(queries) != 20:
        raise ValueError(f"Expected 20 queries, found {len(queries)}.")

    rows: list[dict[str, object]] = []
    for query_id, query in enumerate(queries, start=1):
        works = search(query, institutions=None, top_k=10)
        for rank, work in enumerate(works.itertuples(index=False), start=1):
            rows.append(
                {
                    "query_id": query_id,
                    "query": query,
                    "kind": "work",
                    "rank": rank,
                    "title": text_value(getattr(work, "title", "")),
                    "supervisor_name": text_value(
                        getattr(work, "supervisor_name", "")
                        or getattr(work, "supervisor", "")
                    ),
                    "institution": text_value(getattr(work, "institution", "")),
                    "supervisor": text_value(getattr(work, "supervisor", "")),
                    "score": float(getattr(work, "score", 0.0)),
                    "year": getattr(work, "year", None),
                    "url": text_value(getattr(work, "url", "")),
                    "text": text_value(getattr(work, "abstract", ""), 700),
                }
            )

        first_50 = search(query, institutions=None, top_k=50)
        supervisors = recommend_supervisors(first_50, top_n=3)
        for rank, recommendation in enumerate(
            supervisors.itertuples(index=False), start=1
        ):
            institutions = getattr(recommendation, "institutions", [])
            if isinstance(institutions, (list, tuple, set)):
                institution_text = "; ".join(
                    str(value) for value in institutions if str(value).strip()
                )
            else:
                institution_text = text_value(institutions)
            top_titles = getattr(recommendation, "top_titles", [])
            if not isinstance(top_titles, (list, tuple)):
                top_titles = []
            rows.append(
                {
                    "query_id": query_id,
                    "query": query,
                    "kind": "supervisor",
                    "rank": rank,
                    "title": "",
                    "supervisor_name": text_value(
                        getattr(recommendation, "supervisor_name", "")
                    ),
                    "institution": institution_text,
                    "supervisor": "",
                    "score": float(getattr(recommendation, "score_sum", 0.0)),
                    "year": None,
                    "url": "",
                    "text": "\n".join(
                        text_value(title) for title in top_titles if text_value(title)
                    ),
                }
            )

    columns = [
        "query_id",
        "query",
        "kind",
        "rank",
        "title",
        "supervisor_name",
        "institution",
        "supervisor",
        "score",
        "year",
        "url",
        "text",
    ]
    results = pd.DataFrame(rows, columns=columns)
    results.to_parquet(EVALUATION_DIR / "results.parquet", index=False)
    print(
        f"Saved {len(results)} rows "
        f"(20 queries x 10 work + 3 supervisor) "
        f"to {EVALUATION_DIR / 'results.parquet'}"
    )


if __name__ == "__main__":
    main()
