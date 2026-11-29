"""
Step 2 (v2): clean dataset_en.csv, simplify risky terms, protect drug names,
translate English -> Maithili with IndicTrans2, tidy output, auto-flag bad rows.
Needs: transformers==4.46.3, torch, sentencepiece, sacremoses, pandas
Auth:  set HF_TOKEN env var (model is gated).
"""
import os, re
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

TEST = None           # None = full run
OUT = "dataset_maithili.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SRC, TGT = "eng_Latn", "mai_Deva"
MODEL = "ai4bharat/indictrans2-en-indic-dist-200M"

# ---- add more drug names here as you find them ----
DRUGS = ["Combiflam", "Dynapar", "Lonart", "Harmoni-F"]

# ---- risky English terms -> plain words the model translates correctly ----
TERMS = [
    (r"\bdeciduous teeth\b", "milk teeth"),
    (r"\bwisdom teeth\b", "back molar teeth"),
    (r"\brefractive power\b", "eye power (glasses number)"),
    (r"\bmalocclusion\b", "crooked teeth"),
    (r"\bunlikely\b", "very low chance"),
    (r"\bcold cotton pack\b", "cold wet cotton cloth"),
    (r"\bsaline water mouthrinses\b", "gargles with salt water"),
    (r"\bmouthrinses?\b", "gargles"),
    (r"\bcomedone extractor\b", "blackhead remover"),
    (r"\bI-pill\b", "emergency pill"),
    (r"\bsocket\b", "tooth extraction spot"),
    (r"\binfective pathology\b", "infection"),
    (r"\bonce the power\b", "once the glasses number"),
    (r"\bUSG\b", "ultrasound"),
    (r"\bdark\b", "black"),
]

# ---------- cleaning ----------
def clean(s):
    s = str(s)
    if "-->" in s:
        head = s.split("-->")[0]
        m = list(re.finditer(r"[.!?]\s", head))
        s = head[:m[-1].end()] if m else ""
    return re.sub(r"\s+", " ", s).strip()

def useful(s):
    low = s.lower()
    if any(j in low for j in ["attachment removed", "revert back", "looking forward",
                              "read your query", "hope you are satisfied"]):
        return False
    body = re.sub(r"^(hi|hello|dear)[^.!?]*[.!?]\s*", "", low)
    if len(body) < 80:
        return False
    if s.count("?") / max(1, len(re.findall(r"[.!?]", s))) >= 0.5:
        return False
    return True

df = pd.read_csv("dataset_en.csv")
df["patient"] = df["patient"].apply(clean)
df["doctor"] = df["doctor"].apply(clean)
df = df[(df["doctor"].str.len() > 60) & (df["patient"].str.len() > 15)].reset_index(drop=True)
df = df[df["doctor"].apply(useful)].reset_index(drop=True)
df["id"] = range(len(df))
print("rows after cleaning:", len(df))
if TEST:
    df = df.head(TEST)

# ---------- pre / post processing ----------
def simplify(t):
    for pat, rep in TERMS:
        t = re.sub(pat, rep, t, flags=re.I)
    return t

def protect(t):
    for i, d in enumerate(DRUGS):
        t = re.sub(re.escape(d), f"{7701+i}", t, flags=re.I)
    return t

def restore(t):
    for i, d in enumerate(DRUGS):
        t = t.replace(f"{7701+i}", d)
    return t

def tidy(t):
    t = re.sub(r"\s+([,.;:!?।)])", r"\1", t)
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+-\s+", "-", t)
    t = re.sub(r"([\u0900-\u097F]\.)\s+(?=[\u0900-\u097F]\.)", r"\1", t)
    t = t.replace("डॉक्टरः", "डॉक्टर,")
    return re.sub(r"\s+", " ", t).strip()

DEV = str.maketrans("०१२३४५६७८९", "0123456789")
def nums(t):
    t = t.translate(DEV)
    return {float(x.replace(",", "")) for x in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", t)}

def flags(src_prot, out_raw, out_final):
    f = []
    if nums(src_prot) != nums(out_raw):
        f.append("numbers")
    r = len(out_final) / max(1, len(src_prot))
    if r < 0.5 or r > 1.8:
        f.append("length")
    if any(f"{7701+i}" in src_prot and f"{7701+i}" not in out_raw for i in range(len(DRUGS))):
        f.append("drug_lost")
    if out_final.count("(") != out_final.count(")"):
        f.append("brackets")
    return ",".join(f)

# ---------- model ----------
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL, trust_remote_code=True,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32).to(DEVICE)
model.eval()

def preprocess(sents):
    return [f"{SRC} {TGT} {' '.join(x.split())}" for x in sents]

def translate(sents, bs=8):
    out = []
    for i in range(0, len(sents), bs):
        b = preprocess(sents[i:i + bs])
        x = tok(b, truncation=True, padding="longest", max_length=256,
                return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            g = model.generate(**x, use_cache=True, min_length=0, max_length=256,
                               num_beams=4, num_return_sequences=1)
        out += tok.batch_decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return out

def split_sents(t):
    return [s for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]

def translate_texts(texts):
    parts = [split_sents(t) or [t] for t in texts]
    flat = [s for p in parts for s in p]
    tr = translate(flat)
    res, k = [], 0
    for p in parts:
        res.append(" ".join(tr[k:k + len(p)]))
        k += len(p)
    return res

# ---------- resume-safe loop ----------
done = set(pd.read_csv(OUT)["id"]) if os.path.exists(OUT) else set()
todo = df[~df["id"].isin(done)]
CHUNK = 8
total = (len(todo) + CHUNK - 1) // CHUNK
print(f"to translate: {len(todo)} rows in {total} chunks (TEST={TEST})")
for n, i in enumerate(range(0, len(todo), CHUNK), 1):
    c = todo.iloc[i:i + CHUNK].copy()
    try:
        rows = {}
        for col in ["patient", "doctor"]:
            src = [protect(simplify(t)) for t in c[col]]
            raw = translate_texts(src)
            fin = [tidy(restore(t)) for t in raw]
            rows[col] = [flags(s, r, f) for s, r, f in zip(src, raw, fin)]
            c[f"{col}_maithili"] = fin
        c["flags"] = [",".join(x for x in (a, b) if x) for a, b in zip(rows["patient"], rows["doctor"])]
        c["needs_review"] = c["flags"] != ""
        c[["id", "patient_maithili", "doctor_maithili", "patient", "doctor",
           "flags", "needs_review"]].to_csv(
            OUT, mode="a", index=False, header=not os.path.exists(OUT), encoding="utf-8-sig")
        print(f"chunk {n}/{total} saved (ids {int(c['id'].min())}-{int(c['id'].max())}) | flagged: {int(c['needs_review'].sum())}")
    except Exception as e:
        print(f"chunk {n}/{total} FAILED, skipping:", repr(e))
print("finished. rows in file:", len(pd.read_csv(OUT)))