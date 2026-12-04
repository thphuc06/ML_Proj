"""Exploratory: on the main set, which annotator's eligibility calls match the agreed 3/5-line rule?
Uses the measure validated on the pilot (near_y: lowest image row where SegFormer-Cityscapes sidewalk covers >= 10% of
the row; eligible if near_y >= 0.60, 89% agreement with the pilot majority). Applied to the test/val disagreements and,
as a calibration check, to a sample of items both annotators agreed on. Adjudication aid only: no label is changed.
Input: crops in data/crops/main (copied from the server for these items). Output: data/labels/main/eligibility_check.csv"""
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/ holds common.py, ls_client.py

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

from common import DATA

H, SW, T = 512, 1, 0.60
M = DATA / "labels" / "main"
L = pd.read_csv(sorted(glob.glob(str(M / "main_labels_*.csv")))[-1], encoding="utf-8-sig", dtype={"label": str})
dbl = L[L.role.isin(["test_double", "val_double"])]
W = dbl.pivot_table(index="item", columns="annotator", values="label", aggfunc="first")
have = {p.stem for p in (DATA / "crops" / "main").glob("*.jpg")}
items = [i for i in W.index if i in have]

proc = SegformerImageProcessor.from_pretrained("nvidia/segformer-b5-finetuned-cityscapes-1024-1024")
net = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b5-finetuned-cityscapes-1024-1024").cuda().eval().half()
near = {}
with torch.no_grad():
    for s in range(0, len(items), 8):
        b = items[s:s + 8]
        ims = [Image.open(DATA / "crops" / "main" / f"{i}.jpg").convert("RGB").resize((H, H)) for i in b]
        lg = net(pixel_values=proc(images=ims, return_tensors="pt").to("cuda")["pixel_values"].half()).logits
        seg = torch.nn.functional.interpolate(lg.float(), size=(H, H), mode="bilinear").argmax(1).cpu().numpy()
        for i, m in zip(b, seg):
            rows = np.where((m == SW).mean(axis=1) >= 0.10)[0]
            near[i] = rows.max() / H if len(rows) else 0.0
F = W.loc[items].assign(near_y=pd.Series(near), rule_eligible=lambda d: d.near_y >= T)
F = F.join(dbl.drop_duplicates("item").set_index("item")[["split"]])
F.round(3).to_csv(M / "eligibility_check.csv", encoding="utf-8-sig")

for split, (a, b) in [("test", ("Hoc", "Loan")), ("val", ("Khai", "Minh"))]:
    d = F[F.split == split]
    agree = d[d[a] == d[b]]
    print(f"\n== {split}: {a} vs {b}")
    print("calibration on agreed items (rule says eligible):",
          {lab: f"{agree[agree[a] == lab].rule_eligible.mean():.0%} of {len(agree[agree[a] == lab])}" for lab in ["0", "1", "I"]})
    elig_split = d[(d[a] != d[b]) & ((d[a] == "I") != (d[b] == "I"))]
    for who, other in [(a, b), (b, a)]:
        x = elig_split[(elig_split[who] != "I") & (elig_split[other] == "I")]
        if len(x):
            print(f"{who} eligible / {other} insufficient: {len(x)} items -> rule says eligible on {x.rule_eligible.mean():.0%}")
