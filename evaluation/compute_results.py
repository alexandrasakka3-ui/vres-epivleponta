"""Υπολογίζει τα αποτελέσματα της αξιολόγησης από το evaluation/evaluation.csv
και γράφει το evaluation/results.md."""
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
df = pd.read_csv(BASE / "evaluation.csv")
df["grade"] = pd.to_numeric(df["grade"], errors="coerce")

GROUPS = [
    (1, 4, "Πληροφορική/Μηχανική"),
    (5, 8, "Οικονομικά/Διοίκηση"),
    (9, 12, "Εκπαίδευση"),
    (13, 16, "Υγεία/Φυσικές επιστήμες"),
    (17, 20, "Ανθρωπιστικές/Νομικά"),
]

def group_of(qid):
    for a, b, name in GROUPS:
        if a <= qid <= b:
            return name
    return "Άλλο"

def pct(x):
    return f"{100 * x:.1f}%"

def md(table):
    cols = list(table.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)

works = df[df["kind"] == "work"].copy()
sups = df[df["kind"] == "supervisor"].copy()
out = ["# Αποτελέσματα αξιολόγησης", ""]

n_w, n_s = len(works), len(sups)
miss_w, miss_s = int(works["grade"].isna().sum()), int(sups["grade"].isna().sum())
out += [f"Ερωτήματα: {works['query_id'].nunique()}. Εργασίες: {n_w} (αβαθμολόγητες: {miss_w}). "
        f"Προτεινόμενοι επιβλέποντες: {n_s} (αβαθμολόγητοι: {miss_s}).", ""]
if miss_w or miss_s:
    out += ["**ΠΡΟΣΟΧΗ:** υπάρχουν αβαθμολόγητες γραμμές. Τα ποσοστά υπολογίζονται μόνο στις βαθμολογημένες.", ""]
works = works.dropna(subset=["grade"])
sups = sups.dropna(subset=["grade"])
works["strict"] = (works["grade"] == 2).astype(int)
works["lenient"] = (works["grade"] >= 1).astype(int)
works["group"] = works["query_id"].apply(group_of)

out += ["## 1. Συνολικά (εργασίες, top-10)", "",
        md(pd.DataFrame([
            ["Σχετικές (βαθμός 2) = ακριβής ακρίβεια P@10", f"{works['strict'].sum()}/{len(works)}", pct(works['strict'].mean())],
            ["Σχετικές ή μερικώς σχετικές (βαθμός ≥1)", f"{works['lenient'].sum()}/{len(works)}", pct(works['lenient'].mean())],
            ["Άσχετες (βαθμός 0)", f"{(works['grade'] == 0).sum()}/{len(works)}", pct((works['grade'] == 0).mean())],
        ], columns=["Μέτρο", "Πλήθος", "Ποσοστό"])), ""]

rows = []
for k in (1, 3, 5, 10):
    top = works[works["rank"] <= k]
    rows.append([f"P@{k}", pct(top.groupby("query_id")["strict"].mean().mean()),
                 pct(top.groupby("query_id")["lenient"].mean().mean())])
out += ["## 2. Ακρίβεια ανά θέση κατάταξης (μέσος όρος των ερωτημάτων)", "",
        md(pd.DataFrame(rows, columns=["Μέτρο", "Ακριβής (2)", "Ελαστική (≥1)"])), ""]

g = works.groupby("group").agg(n=("grade", "size"), strict=("strict", "mean"), lenient=("lenient", "mean"))
g = g.reindex([x[2] for x in GROUPS]).reset_index()
g["strict"] = g["strict"].apply(pct)
g["lenient"] = g["lenient"].apply(pct)
g.columns = ["Πεδίο", "Εργασίες", "Ακριβής (2)", "Ελαστική (≥1)"]
out += ["## 3. Ανά γνωστικό πεδίο", "", md(g), ""]

i = works.groupby("institution").agg(n=("grade", "size"), strict=("strict", "mean"), lenient=("lenient", "mean")).reset_index()
i["strict"] = i["strict"].apply(pct)
i["lenient"] = i["lenient"].apply(pct)
i.columns = ["Ίδρυμα της εργασίας", "Εργασίες στα αποτελέσματα", "Ακριβής (2)", "Ελαστική (≥1)"]
out += ["## 4. Ανά ίδρυμα", "", md(i), ""]

q = works.groupby(["query_id", "query"]).agg(strict=("strict", "sum"), lenient=("lenient", "sum")).reset_index()
q.columns = ["#", "Ερώτημα", "Βαθμός 2 (από 10)", "Βαθμός ≥1 (από 10)"]
out += ["## 5. Ανά ερώτημα", "", md(q), ""]

sups["good"] = (sups["grade"] == 1).astype(int)
sq = sups.groupby("query_id")["good"].sum().reset_index()
sq.columns = ["#", "Κατάλληλοι επιβλέποντες (από 3)"]
first = sups[sups["rank"] == 1]["good"].mean()
out += ["## 6. Προτεινόμενοι επιβλέποντες (top-3)", "",
        f"Κατάλληλοι: {sups['good'].sum()}/{len(sups)} ({pct(sups['good'].mean())}). "
        f"Ο πρώτος της λίστας ήταν κατάλληλος στο {pct(first)} των ερωτημάτων.", "",
        md(sq), ""]

z = works[works["grade"] == 0][["query_id", "rank", "institution", "item"]].copy()
z["item"] = z["item"].str.slice(0, 90)
z.columns = ["#", "Θέση", "Ίδρυμα", "Τίτλος"]
out += ["## 7. Εργασίες με βαθμό 0 (για την ανάλυση λαθών)", "", md(z), ""]

text = "\n".join(out)
(BASE / "results.md").write_text(text, encoding="utf-8")
print(text)