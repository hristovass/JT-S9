from pathlib import Path
import time
import pandas as pd
import torch
from transformers import pipeline

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)

MODELS = {
    # Model z oznakami negative/neutral/positive.
    "RoBERTa-Twitter": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    # Drugi konzistenten model, prav tako s tremi oznakami sentimenta.
    "BERTweet": "finiteautomata/bertweet-base-sentiment-analysis",
}

LABEL_MAP = {
    "negative": "negative", "neg": "negative", "label_0": "negative", "0": "negative",
    "neutral": "neutral", "neu": "neutral", "label_1": "neutral", "1": "neutral",
    "positive": "positive", "pos": "positive", "label_2": "positive", "2": "positive",
}

def normalize_label(label: str) -> str:
    key = str(label).strip().lower()
    return LABEL_MAP.get(key, key)

def scores_to_row(scores):
    # Transformers pipeline with top_k=None returns a list of dictionaries.
    row = {"prob_negative": 0.0, "prob_neutral": 0.0, "prob_positive": 0.0}
    best_label, best_score = None, -1.0
    for item in scores:
        lab = normalize_label(item["label"])
        sc = float(item["score"])
        if lab in ["negative", "neutral", "positive"]:
            row[f"prob_{lab}"] = sc
        if sc > best_score:
            best_label, best_score = lab, sc
    row["predicted_label_en"] = best_label
    row["confidence"] = best_score
    return row


def main():
    dataset_path = RESULTS / "dataset.csv"
    if not dataset_path.exists():
        raise FileNotFoundError("Najprej zaženite: python src/01_generate_dataset.py")
    df = pd.read_csv(dataset_path)
    device = 0 if torch.cuda.is_available() else -1
    print("Naprava:", "GPU" if device == 0 else "CPU")

    all_results = []
    texts = df["sentence"].tolist()

    for model_short, model_name in MODELS.items():
        print(f"\nNalagam model: {model_short} ({model_name})")
        clf = pipeline(
            "text-classification",
            model=model_name,
            tokenizer=model_name,
            top_k=None,
            device=device,
            truncation=True,
        )
        print("Izvajam napovedi ...")
        start = time.time()
        outputs = clf(texts, batch_size=16)
        elapsed = time.time() - start
        print(f"Končano v {elapsed:.1f} s")

        model_rows = []
        for scores in outputs:
            model_rows.append(scores_to_row(scores))
        pred = pd.DataFrame(model_rows)
        temp = pd.concat([df.copy(), pred], axis=1)
        temp.insert(1, "model", model_short)
        all_results.append(temp)

        out_model = RESULTS / f"predictions_{model_short}.csv"
        temp.to_csv(out_model, index=False, encoding="utf-8-sig")
        print("Shranjeno:", out_model)

    results = pd.concat(all_results, ignore_index=True)
    results["correct"] = results["predicted_label_en"] == results["expected_sentiment_en"]
    results.to_csv(RESULTS / "predictions_all.csv", index=False, encoding="utf-8-sig")
    results.to_csv(RESULTS / "predictions_all_sl.csv", index=False, encoding="utf-8-sig", sep=";", decimal=",")
    print("\nVsi rezultati shranjeni v results/predictions_all.csv")

if __name__ == "__main__":
    main()
