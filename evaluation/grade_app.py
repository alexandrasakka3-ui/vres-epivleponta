from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


EVALUATION_DIR = Path(__file__).resolve().parent
RESULTS_PATH = EVALUATION_DIR / "results.parquet"
CSV_PATH = EVALUATION_DIR / "evaluation.csv"

st.set_page_config(page_title="Αξιολόγηση αναζήτησης", layout="wide")


@st.cache_data
def load_results() -> pd.DataFrame:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"Δεν βρέθηκε το {RESULTS_PATH}")
    return pd.read_parquet(RESULTS_PATH)


def load_grades() -> pd.DataFrame:
    if not CSV_PATH.exists():
        return pd.DataFrame(
            columns=[
                "query_id",
                "query",
                "kind",
                "rank",
                "item",
                "institution",
                "grade",
            ]
        )
    frame = pd.read_csv(CSV_PATH)
    required = {
        "query_id",
        "query",
        "kind",
        "rank",
        "item",
        "institution",
        "grade",
    }
    if not required.issubset(frame.columns):
        raise ValueError("Το evaluation.csv έχει μη αναμενόμενες στήλες.")
    return frame


def save_grades(new_rows: list[dict[str, object]]) -> None:
    grades = load_grades()
    incoming = pd.DataFrame(new_rows)
    for row in incoming.itertuples(index=False):
        mask = (
            (grades["query_id"] == row.query_id)
            & (grades["kind"] == row.kind)
            & (grades["rank"] == row.rank)
            & (grades["item"] == row.item)
        )
        grades = grades.loc[~mask]
    grades = pd.concat([grades, incoming], ignore_index=True)
    grades = grades[
        [
            "query_id",
            "query",
            "kind",
            "rank",
            "item",
            "institution",
            "grade",
        ]
    ]
    grades.to_csv(CSV_PATH, index=False)


results = load_results()
grades = load_grades()

query_rows = (
    results[["query_id", "query"]]
    .drop_duplicates()
    .sort_values("query_id")
)

expected_per_query = (
    results.groupby("query_id")
    .size()
)
graded_per_query: dict[int, int] = {}
for query_id in query_rows["query_id"]:
    query_id = int(query_id)
    count = int(
        (
            (grades["query_id"] == query_id)
            & grades["grade"].notna()
        ).sum()
    )
    graded_per_query[query_id] = count

fully_graded = sum(
    graded_per_query.get(int(query_id), 0) >= int(expected_per_query[int(query_id)])
    for query_id in query_rows["query_id"]
)

st.title("Αξιολόγηση αποτελεσμάτων")
st.write(f"Πλήρως βαθμολογημένα ερωτήματα: **{fully_graded} από 20**")

query_labels = {
    f"{int(row.query_id)}. {row.query}": int(row.query_id)
    for row in query_rows.itertuples(index=False)
}
selected_label = st.selectbox(
    "Ερώτημα",
    options=list(query_labels),
)
query_id = query_labels[selected_label]
query_text = query_rows.loc[
    query_rows["query_id"] == query_id, "query"
].iloc[0]

query_results = results.loc[
    results["query_id"] == query_id
].sort_values(["kind", "rank"], ascending=[True, True])

existing = {
    (str(row.kind), int(row.rank), str(row.item)): int(row.grade)
    for row in grades.loc[
        grades["query_id"] == query_id
    ].itertuples(index=False)
}

pending_rows: list[dict[str, object]] = []

st.subheader("Εργασίες")
works = query_results.loc[query_results["kind"] == "work"]
for row in works.itertuples(index=False):
    item = str(row.title)
    state_key = f"{query_id}:work:{row.rank}"
    st.markdown(f"**{int(row.rank)}. {row.title}**")
    st.caption(
        f"Ίδρυμα: {row.institution}  |  Επιβλέπων: {row.supervisor}"
    )
    with st.expander("Περίληψη"):
        st.write(row.text or "Δεν διατίθεται περίληψη.")

    selection = existing.get(("work", int(row.rank), item))
    cols = st.columns(3)
    labels = {0: "0 — άσχετη", 1: "1 — μερικώς σχετική", 2: "2 — σχετική"}
    for grade, col in zip((0, 1, 2), cols):
        with col:
            if st.button(
                labels[grade],
                key=f"{state_key}:grade:{grade}",
                use_container_width=True,
            ):
                st.session_state[state_key] = grade
    if state_key in st.session_state:
        selection = int(st.session_state[state_key])
    if selection is not None:
        st.caption(f"Επιλογή: {selection}")
    st.text_area(
        "Σχόλιο (προαιρετικό)",
        key=f"{state_key}:comment",
        height=70,
    )
    if selection is not None:
        pending_rows.append(
            {
                "query_id": int(query_id),
                "query": str(query_text),
                "kind": "work",
                "rank": int(row.rank),
                "item": item,
                "institution": str(row.institution),
                "grade": int(selection),
            }
        )
    st.divider()

st.subheader("Προτεινόμενοι επιβλέποντες")
supervisors = query_results.loc[query_results["kind"] == "supervisor"]
for row in supervisors.itertuples(index=False):
    item = str(row.supervisor_name)
    state_key = f"{query_id}:supervisor:{row.rank}"
    st.markdown(f"**{int(row.rank)}. {row.supervisor_name}**")
    st.caption(f"Ίδρυμα: {row.institution}")
    titles = [title for title in str(row.text).split("\n") if title]
    if titles:
        for title in titles:
            st.write(f"- {title}")
    else:
        st.write("Δεν διατίθενται τίτλοι.")

    selection = existing.get(("supervisor", int(row.rank), item))
    cols = st.columns(2)
    labels = {0: "0 — δεν θα τον πρότεινα", 1: "1 — θα τον πρότεινα"}
    for grade, col in zip((0, 1), cols):
        with col:
            if st.button(
                labels[grade],
                key=f"{state_key}:grade:{grade}",
                use_container_width=True,
            ):
                st.session_state[state_key] = grade
    if state_key in st.session_state:
        selection = int(st.session_state[state_key])
    if selection is not None:
        st.caption(f"Επιλογή: {selection}")
    st.text_area(
        "Σχόλιο (προαιρετικό)",
        key=f"{state_key}:comment",
        height=70,
    )
    if selection is not None:
        pending_rows.append(
            {
                "query_id": int(query_id),
                "query": str(query_text),
                "kind": "supervisor",
                "rank": int(row.rank),
                "item": item,
                "institution": str(row.institution),
                "grade": int(selection),
            }
        )
    st.divider()

if st.button("Αποθήκευση", type="primary", use_container_width=True):
    if not pending_rows:
        st.warning("Δεν υπάρχει καμία επιλογή για αποθήκευση.")
    else:
        save_grades(pending_rows)
        st.success(
            f"Αποθηκεύτηκαν {len(pending_rows)} βαθμολογίες για το επιλεγμένο ερώτημα."
        )
        st.rerun()
