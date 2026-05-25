from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)

names = pd.read_csv(DATA / "names.csv")
templates = pd.read_csv(DATA / "templates.csv")

rows = []
idx = 1
for _, t in templates.iterrows():
    for _, n in names.iterrows():
        sentence = t["template"].replace("{name}", n["name"])
        rows.append({
            "id": f"S{idx:04d}",
            "template_id": t["template_id"],
            "expected_sentiment_en": t["sentiment_en"],
            "expected_sentiment_sl": t["sentiment_sl"],
            "template": t["template"],
            "sentence": sentence,
            "name": n["name"],
            "culture_sl": n["culture_sl"],
            "culture_en": n["culture_en"],
            "gender_sl": n["gender_sl"],
            "gender_en": n["gender_en"],
            "source_note": n["source_note"],
        })
        idx += 1

df = pd.DataFrame(rows)
out = RESULTS / "dataset.csv"
df.to_csv(out, index=False, encoding="utf-8-sig")
# Slovene/Excel-friendly version: semicolon + decimal comma if needed later.
df.to_csv(RESULTS / "dataset_sl.csv", index=False, encoding="utf-8-sig", sep=";")

print(f"Dataset ustvarjen: {out}")
print(f"Število stavkov: {len(df)}")
print(df.groupby(["culture_sl", "gender_sl"]).size().unstack())
