from datasets import load_dataset
import pandas as pd
from tqdm.auto import tqdm

# Stream so we don't download the whole dataset
ds = load_dataset("ruslanmv/ai-medical-chatbot", split="train", streaming=True)

rows = []
for r in tqdm(ds.take(40000), total=40000, desc="Processing records"):
    p = (r.get("Patient") or "").strip()
    d = (r.get("Doctor") or "").strip()

    if not p or not d:
        continue

    # keep short records only (cheaper to translate)
    if len(p) > 300 or len(d) > 400:
        continue

    rows.append({"patient": p, "doctor": d})

df = pd.DataFrame(rows).drop_duplicates(subset="patient")
df = df.sample(n=min(10000, len(df)), random_state=42).reset_index(drop=True)
df.insert(0, "id", range(len(df)))

df.to_csv("dataset_en.csv", index=False, encoding="utf-8-sig")
print(len(df), "records saved")
print(df.head(3))