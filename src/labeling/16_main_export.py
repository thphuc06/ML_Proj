"""Step 3 (main labelling): export MAIN_* projects, check completeness against the assignment, measure agreement.
- raw exports saved untouched to data/labels/raw/ (gitignored: contain account emails)
- one row per (item, annotator); if a task was submitted twice by the same person, the latest annotation is kept
- completeness: every assigned (item, annotator) pair has a label, nothing unassigned
- agreement: test pair (fixed), val pair (fixed), train cross-check (rotating pairs, pooled)
  Cohen kappa on 0/1/I, on eligibility (I vs 0/1), and on 0 vs 1 where both said 0/1
- label distribution by split / annotator, reasons, seconds per image, items needing adjudication
Outputs: data/labels/main/main_labels_<stamp>.csv, main_report_<stamp>.md, main_disagreements_<stamp>.csv"""
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/ holds common.py, ls_client.py

import numpy as np
import pandas as pd

from common import DATA
from ls_client import BASE, projects, session

MAP = {"0 – Còn lối đi": "0", "1 – Bị chặn": "1", "Không đủ thông tin": "I"}
RAW, OUT = DATA / "labels" / "raw", DATA / "labels" / "main"
RAW.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
stamp = datetime.now().strftime("%Y%m%d_%H%M")


def cohen(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if not len(a):
        return np.nan
    cats = sorted(set(a) | set(b))
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def kappas(x, y):
    e = (x != "I") & (y != "I")
    return {"n": len(x), "agree": round(float((x == y).mean()), 3), "kappa_3way": round(cohen(x, y), 3),
            "kappa_eligible": round(cohen(x != "I", y != "I"), 3), "n_both_01": int(e.sum()), "kappa_01": round(cohen(x[e], y[e]), 3)}


s = session()
rows, dup = [], 0
for title, p in sorted(projects(s).items()):
    if not title.startswith("MAIN_"):
        continue
    ex = s.get(BASE + f"/api/projects/{p['id']}/export?exportType=JSON").json()
    (RAW / f"{title}_{stamp}.json").write_text(json.dumps(ex, ensure_ascii=False), encoding="utf-8")
    for t in ex:
        anns = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        dup += max(0, len(anns) - 1)
        for a in sorted(anns, key=lambda a: a.get("updated_at") or a.get("created_at") or "")[-1:]:
            res = {r["from_name"]: r["value"] for r in a["result"]}
            ch = lambda k: res.get(k, {}).get("choices", [])  # noqa: E731
            rows.append({"item": t["data"]["item"], "annotator": title[5:], "label": MAP.get((ch("label") or [None])[0]),
                         "reason": "|".join(ch("reason")), "obstacles": "|".join(ch("obstacles")), "difficult": bool(ch("difficult")),
                         "note": " ".join(res.get("note", {}).get("text", [])), "seconds": a.get("lead_time"),
                         "updated_at": a.get("updated_at") or a.get("created_at")})
L = pd.DataFrame(rows)
asg = pd.read_csv(DATA / "manifest" / "main_v1_assignment.csv", encoding="utf-8-sig")
L = L.merge(asg[["item", "annotator", "role", "split", "street_id"]], on=["item", "annotator"], how="left", indicator=True)
L.drop(columns="_merge").to_csv(OUT / f"main_labels_{stamp}.csv", index=False, encoding="utf-8-sig")

out = [f"# Main labelling report {stamp}", ""]
miss = asg.merge(L[["item", "annotator"]], on=["item", "annotator"], how="left", indicator=True)
out += ["## Completeness",
        f"- labels: {len(L)} (assigned {len(asg)}); missing {int((miss._merge == 'left_only').sum())}; "
        f"not in assignment {int((L._merge == 'left_only').sum())}; empty label {int(L.label.isna().sum())}",
        f"- tasks submitted more than once by the same person (latest kept): {dup}",
        f"- items: {L.item.nunique()} of {asg.item.nunique()}", ""]

W = L.pivot_table(index="item", columns="annotator", values="label", aggfunc="first")
out.append("## Agreement")
ag = []
for name, split, pair in [("test", "test", ("Hoc", "Loan")), ("val", "val", ("Minh", "Khai"))]:
    items = asg[asg.split == split].item.unique()
    w = W.loc[W.index.intersection(items), list(pair)].dropna()
    ag.append({"set": f"{name} ({pair[0]}–{pair[1]})", **kappas(w[pair[0]].to_numpy(), w[pair[1]].to_numpy())})
cross = asg[asg.role.str.startswith("train_cross")].groupby("item").annotator.apply(list)
xa, xb = [], []
for item, (a, b) in cross.items():
    if item in W.index and pd.notna(W.at[item, a]) and pd.notna(W.at[item, b]):
        xa.append(W.at[item, a])
        xb.append(W.at[item, b])
ag.append({"set": "train cross-check (pooled pairs)", **kappas(np.array(xa), np.array(xb))})
out += [pd.DataFrame(ag).to_markdown(index=False), ""]

# final label for double-labelled items: agreed -> that label, else needs adjudication
dbl = L[L.role.isin(["test_double", "val_double", "train_cross_1st", "train_cross_2nd"])]
g = dbl.groupby("item").label.agg(lambda s: s.iloc[0] if s.nunique() == 1 else "DISAGREE")
single = L[L.role == "train_single"].set_index("item").label
final = pd.concat([g, single]).rename("label").to_frame().join(asg.drop_duplicates("item").set_index("item")[["split", "street_id"]])
dis = dbl[dbl.item.isin(g[g == "DISAGREE"].index)].pivot_table(index="item", columns="annotator", values="label", aggfunc="first")
dis = dis.join(final[["split", "street_id"]])
dis.to_csv(OUT / f"main_disagreements_{stamp}.csv", encoding="utf-8-sig")

out.append("## Labels by split (double-labelled items count once; disagreements kept separate)")
tab = pd.crosstab(final.split, final.label, margins=True)
out += [tab.to_markdown(), ""]
el = final[final.label.isin(["0", "1"])]
out.append("Blocked share among eligible items (agreed or single): " + ", ".join(
    f"{sp} {((el[el.split == sp].label == '1').mean()):.0%} of {len(el[el.split == sp])}" for sp in ["train", "val", "test"]))
out += ["", "## Disagreements to adjudicate", pd.crosstab(dis.split, dis.drop(columns=["split", "street_id"]).apply(
    lambda r: "/".join(sorted(r.dropna())), axis=1)).to_markdown(), ""]

out.append("## Per annotator")
out.append(L.groupby("annotator").agg(n=("item", "size"), share0=("label", lambda x: (x == "0").mean()), share1=("label", lambda x: (x == "1").mean()),
                                      shareI=("label", lambda x: (x == "I").mean()), median_s=("seconds", "median"),
                                      difficult=("difficult", "mean"), notes=("note", lambda x: (x.str.strip() != "").sum())).round(2).to_markdown())
out += ["", "## Insufficient reasons", L[L.label == "I"].reason.replace("", "(missing)").value_counts().to_markdown(), "",
        "## Obstacles on items labelled 1", L[L.label == "1"].obstacles.replace("", "(none)").str.split("|").explode().value_counts().to_markdown(), "",
        "## Obstacle tagging on items labelled 0 (share)", L[L.label == "0"].groupby("annotator").obstacles.apply(lambda x: (x != "").mean()).round(2).to_markdown(), "",
        "## Blocked share by street (eligible, agreed or single)",
        el.groupby(["split", "street_id"]).label.apply(lambda x: f"{(x == '1').mean():.0%} of {len(x)}").to_markdown()]
(OUT / f"main_report_{stamp}.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
