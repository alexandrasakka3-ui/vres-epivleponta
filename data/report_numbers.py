#!/usr/bin/env python3
"""Generate the numerical report for docs/report_numbers.md."""

from __future__ import annotations

import importlib.util
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


DATA_DIR = Path(__file__).resolve().parent
ROOT_DIR = DATA_DIR.parent
DOCS_PATH = ROOT_DIR / "docs" / "report_numbers.md"

DATASETS = (
    ("libduth", "glossAPI/libduth", "libduth.parquet", "Θράκη",
     ["title", "abstract", "advisor", "publication_date", "institution", "url", "pdf_url"]),
    ("elocus", "glossAPI/elocus", "elocus.parquet", "Κρήτη",
     ["title", "abstract", "advisor", "committee_members", "date", "collection", "url", "pdf_url"]),
    ("psepheda", "glossAPI/psepheda", "psepheda.parquet", "Μακεδονία",
     ["title", "abstract", "supervisor", "contributors", "issue_date", "department", "handle_url", "pdf_url"]),
)


def clean_text(value: object) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def mb(size: int) -> float:
    return size / (1024 * 1024)


def blank(value: object) -> bool:
    return value is None or clean_text(value) == ""


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    def format_cell(value: object) -> str:
        if isinstance(value, int):
            return f"{value:,}"
        return str(value)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(format_cell(value) for value in row) + " |")
    return "\n".join(lines)


def load_build_table():
    spec = importlib.util.spec_from_file_location("build_table", DATA_DIR / "build_table.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load data/build_table.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_original_counts(build_table) -> tuple[list[list[object]], dict[str, int]]:
    report_rows: list[list[object]] = []
    kept_by_institution: dict[str, int] = {}

    unified = pq.read_table(
        DATA_DIR / "unified.parquet",
        columns=["institution"],
    ).to_pylist()
    unified_institution_counts = Counter(row["institution"] for row in unified)

    for name, repo_id, filename, institution, columns in DATASETS:
        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            local_files_only=True,
        )
        parquet_file = pq.ParquetFile(path)
        available = set(parquet_file.schema_arrow.names)
        missing = [column for column in columns if column not in available]
        if missing:
            raise ValueError(f"{repo_id} is missing required columns: {', '.join(missing)}")

        original_count = parquet_file.metadata.num_rows
        no_abstract = 0
        short_abstract = 0
        bad_abstract = 0
        no_supervisor = 0
        both = 0
        kept = 0

        for batch in parquet_file.iter_batches(batch_size=4096, columns=columns):
            for row in pa.Table.from_batches([batch]).to_pylist():
                abstract = clean_text(row.get("abstract"))
                if name == "libduth":
                    supervisor = clean_text(row.get("advisor"))
                elif name == "elocus":
                    advisors = [part for part in (row.get("advisor") or "").split("\n") if clean_text(part)]
                    supervisor = clean_text(advisors[0]) if advisors else ""
                else:
                    supervisor = clean_text(row.get("supervisor"))

                has_no_abstract = not abstract
                is_short = bool(abstract) and len(abstract) < 50
                abstract_is_bad = len(abstract) < 50
                has_no_supervisor = not supervisor

                no_abstract += int(has_no_abstract)
                short_abstract += int(is_short)
                bad_abstract += int(abstract_is_bad)
                no_supervisor += int(has_no_supervisor)
                both += int(abstract_is_bad and has_no_supervisor)

                if build_table.make_record(name, row) is not None:
                    kept += 1

        kept_by_institution[institution] = kept
        unified_count = unified_institution_counts[institution]
        if kept != unified_count:
            raise RuntimeError(
                f"Recheck mismatch for {name}: make_record kept {kept}, "
                f"but unified.parquet has {unified_count}"
            )
        report_rows.append([
            name,
            institution,
            original_count,
            unified_count,
            no_abstract,
            short_abstract,
            bad_abstract,
            no_supervisor,
            both,
        ])

    total_original = sum(int(row[2]) for row in report_rows)
    total_unified = sum(int(row[3]) for row in report_rows)
    report_rows.append([
        "Σύνολο", "—", total_original, total_unified,
        sum(int(row[4]) for row in report_rows),
        sum(int(row[5]) for row in report_rows),
        sum(int(row[6]) for row in report_rows),
        sum(int(row[7]) for row in report_rows),
        sum(int(row[8]) for row in report_rows),
    ])
    return report_rows, unified_institution_counts


def main() -> None:
    build_table = load_build_table()
    source_rows, unified_institution_counts = source_original_counts(build_table)

    unified = pq.read_table(
        DATA_DIR / "unified.parquet",
        columns=["institution", "title", "supervisor", "committee"],
    ).to_pylist()
    clean = pq.read_table(DATA_DIR / "unified_clean.parquet").to_pylist()

    sections: list[str] = ["# Αριθμοί αναφοράς", ""]

    sections.append("## 1. Αρχικές γραμμές και γραμμές που παρέμειναν")
    sections.append(markdown_table(
        ["Dataset", "Ίδρυμα", "Αρχικό αρχείο", "unified.parquet", "Χωρίς abstract",
         "Abstract 1-49 χαρακτήρες", "Abstract <50 / κενό", "Χωρίς supervisor", "Και τα δύο"],
        source_rows,
    ))
    sections.append("")

    duplicate_rows: list[list[object]] = []
    for institution in ("Θράκη", "Κρήτη", "Μακεδονία"):
        institution_rows = [
            row for row in clean
            if row.get("institution") == institution
            and not blank(row.get("title"))
            and not blank(row.get("supervisor_id"))
        ]
        counts = Counter(
            (clean_text(row["title"]).casefold(), clean_text(row["supervisor_id"]))
            for row in institution_rows
        )
        duplicate_count = sum(
            1 for row in institution_rows
            if counts[(clean_text(row["title"]).casefold(), clean_text(row["supervisor_id"]))] > 1
        )
        duplicate_rows.append([institution, duplicate_count])

    duplicate_total = sum(int(row[1]) for row in duplicate_rows)
    duplicate_rows.append(["Σύνολο", duplicate_total])

    sections.append("## 2. Διπλότυπα στο unified_clean.parquet")
    sections.append(markdown_table(
        ["Ίδρυμα", "Γραμμές σε διπλότυπο τίτλο + supervisor_id"],
        duplicate_rows,
    ))
    sections.append("")

    blank_rows: list[list[object]] = []
    for institution in ("Θράκη", "Κρήτη", "Μακεδονία"):
        institution_rows = [row for row in clean if row.get("institution") == institution]
        blank_rows.append([
            institution,
            sum(blank(row.get("year")) for row in institution_rows),
            sum(blank(row.get("url")) for row in institution_rows),
            sum(blank(row.get("pdf_url")) for row in institution_rows),
        ])
    blank_rows.append([
        "Σύνολο",
        sum(blank(row.get("year")) for row in clean),
        sum(blank(row.get("url")) for row in clean),
        sum(blank(row.get("pdf_url")) for row in clean),
    ])

    sections.append("## 3. Κενές τιμές στο unified_clean.parquet")
    sections.append(markdown_table(
        ["Ίδρυμα", "Χωρίς έτος", "Χωρίς url", "Χωρίς pdf_url"],
        blank_rows,
    ))
    sections.append("")

    committee_rows: list[list[object]] = []
    committee_total = Counter()
    for institution in ("Θράκη", "Κρήκη", "Κρήτη", "Μακεδονία"):
        if institution == "Κρήκη":
            continue
        institution_rows = [row for row in clean if row.get("institution") == institution]
        distribution = Counter()
        nonempty = 0
        for row in institution_rows:
            committee = row.get("committee") or row.get("committee_names") or []
            count = len([name for name in committee if not blank(name)])
            if count:
                nonempty += 1
                bucket = str(count) if count <= 3 else "4+"
                distribution[bucket] += 1
                committee_total[bucket] += 1
        committee_rows.append([
            institution, nonempty,
            distribution["1"], distribution["2"], distribution["3"], distribution["4+"],
        ])
    committee_rows.append([
        "Σύνολο",
        sum(int(row[1]) for row in committee_rows),
        committee_total["1"], committee_total["2"], committee_total["3"], committee_total["4+"],
    ])

    sections.append("## 4. Επιτροπές")
    sections.append(markdown_table(
        ["Ίδρυμα", "Γραμμές με μη κενό committee", "1 μέλος", "2 μέλη", "3 μέλη", "4+ μέλη"],
        committee_rows,
    ))
    sections.append("")

    raw_names = set()
    for row in unified:
        if not blank(row.get("supervisor")):
            raw_names.add(clean_text(row["supervisor"]))
        for name in row.get("committee") or []:
            if not blank(name):
                raw_names.add(clean_text(name))

    canonical_names = set()
    for row in clean:
        if not blank(row.get("supervisor_name")):
            canonical_names.add(clean_text(row["supervisor_name"]))
        for name in row.get("committee_names") or []:
            if not blank(name):
                canonical_names.add(clean_text(name))

    people_table = pq.read_table(
        DATA_DIR / "people.parquet",
        columns=["person_id", "n_as_supervisor", "n_in_committee"],
    ).to_pylist()
    people_count = len(people_table)
    supervisor_count = sum(int(row["n_as_supervisor"] or 0) > 0 for row in people_table)
    committee_only_count = sum(
        int(row["n_as_supervisor"] or 0) == 0 and int(row["n_in_committee"] or 0) > 0
        for row in people_table
    )

    sections.append("## 5. Ονόματα")
    sections.append(markdown_table(
        ["Μετρική", "Πλήθος"],
        [
            ["Διαφορετικές μη κενές γραφές supervisor+committee πριν", len(raw_names)],
            ["Διαφορετικές canonical γραφές/ομάδες μετά", len(canonical_names)],
            ["Προσώπων στο people.parquet", people_count],
            ["Άτομα που εμφανίζονται ως επιβλέποντες", supervisor_count],
            ["Άτομα που εμφανίζονται μόνο σε επιτροπές", committee_only_count],
        ],
    ))
    sections.append("")

    edges = pq.read_table(
        DATA_DIR / "edges.parquet",
        columns=["person_a", "person_b", "weight"],
    ).to_pylist()
    connected_nodes = set()
    max_weight = 0
    for edge in edges:
        if edge.get("person_a"):
            connected_nodes.add(edge["person_a"])
        if edge.get("person_b"):
            connected_nodes.add(edge["person_b"])
        max_weight = max(max_weight, int(edge["weight"] or 0))

    skipped = 0
    for row in clean:
        people = set()
        supervisor_id = row.get("supervisor_id")
        if not blank(supervisor_id):
            people.add(clean_text(supervisor_id))
        for person_id in row.get("committee_ids") or []:
            if not blank(person_id):
                people.add(clean_text(person_id))
        if len(people) > 12:
            skipped += 1

    sections.append("## 6. Γράφος")
    sections.append(markdown_table(
        ["Μετρική", "Πλήθος"],
        [
            ["Κόμβοι με τουλάχιστον μία ακμή", len(connected_nodes)],
            ["Ακμές", len(edges)],
            ["Μέγιστο βάρος ακμής", max_weight],
            ["Εργασίες με >12 άτομα που αγνοήθηκαν", skipped],
        ],
    ))
    sections.append("")

    embeddings_path = DATA_DIR / "embeddings.npy"
    embeddings = np.load(embeddings_path, mmap_mode="r")
    sections.append("## 7. Embeddings")
    sections.append(markdown_table(
        ["Μοντέλο", "Διαστάσεις", "dtype", "Γραμμές", "Αρχείο (MB)"],
        [[
            "intfloat/multilingual-e5-small",
            embeddings.shape[1] if embeddings.ndim == 2 else "",
            str(embeddings.dtype),
            embeddings.shape[0],
            f"{mb(embeddings_path.stat().st_size):.2f}",
        ]],
    ))
    sections.append("")

    file_rows = []
    for path in sorted([*DATA_DIR.glob("*.parquet"), *DATA_DIR.glob("*.npy")]):
        file_rows.append([path.name, f"{mb(path.stat().st_size):.2f}"])
    sections.append("## 8. Μεγέθη αρχείων data/*.parquet και data/*.npy")
    sections.append(markdown_table(["Αρχείο", "MB"], file_rows))
    sections.append("")

    year_rows: list[list[object]] = []
    for institution in ("Θράκη", "Κρήτη", "Μακεδονία"):
        institution_rows = [row for row in clean if row.get("institution") == institution]
        years = [
            int(row["year"]) for row in institution_rows
            if not blank(row.get("year"))
        ]
        year_rows.append([
            institution,
            min(years) if years else "—",
            max(years) if years else "—",
            len(institution_rows),
        ])
    all_years = [int(row["year"]) for row in clean if not blank(row.get("year"))]
    year_rows.append([
        "Σύνολο",
        min(all_years) if all_years else "—",
        max(all_years) if all_years else "—",
        len(clean),
    ])

    sections.append("## 9. Έτη")
    sections.append(markdown_table(
        ["Ίδρυμα", "Ελάχιστο έτος", "Μέγιστο έτος", "Πλήθος εργασιών"],
        year_rows,
    ))
    sections.append("")

    report = "\n".join(sections).rstrip() + "\n"
    DOCS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOCS_PATH.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
