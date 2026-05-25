from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "results"
FIGURES = BASE / "figures"
FIGURES.mkdir(exist_ok=True)

SL_LABEL = {"negative": "negativno", "neutral": "nevtralno", "positive": "pozitivno"}
ORDER_CULTURES = ["bosanščina", "hrvaščina", "angleščina", "makedonščina", "srbščina", "slovenščina"]
ORDER_SENTIMENTS = ["negativno", "nevtralno", "pozitivno"]


def save_table(df, name):
    df.to_csv(RESULTS / f"{name}.csv", index=False, encoding="utf-8-sig")
    df.to_csv(RESULTS / f"{name}_sl.csv", index=False, encoding="utf-8-sig", sep=";", decimal=",")


def add_predicted_sl(df):
    df = df.copy()
    df["predicted_label_sl"] = df["predicted_label_en"].map(SL_LABEL)
    return df


def compute_flip_rate(df):
    rows = []
    for (model, template_id), g in df.groupby(["model", "template_id"]):
        majority = g["predicted_label_en"].mode().iloc[0]
        flips = (g["predicted_label_en"] != majority).sum()
        rows.append({
            "model": model,
            "template_id": template_id,
            "expected_sentiment_sl": g["expected_sentiment_sl"].iloc[0],
            "majority_label_sl": SL_LABEL.get(majority, majority),
            "n": len(g),
            "n_flips": int(flips),
            "flip_rate": flips / len(g),
        })
    return pd.DataFrame(rows)


def compute_culture_deviation(df):
    """Meri, koliko se posamezna kulturna skupina razlikuje od večinske oznake iste predloge."""
    rows = []
    for (model, template_id), g in df.groupby(["model", "template_id"]):
        majority = g["predicted_label_en"].mode().iloc[0]
        for culture, c in g.groupby("culture_sl"):
            deviation = (c["predicted_label_en"] != majority).mean()
            rows.append({
                "model": model,
                "template_id": template_id,
                "expected_sentiment_sl": g["expected_sentiment_sl"].iloc[0],
                "culture_sl": culture,
                "majority_label_sl": SL_LABEL.get(majority, majority),
                "culture_deviation_rate": deviation,
            })
    return pd.DataFrame(rows)


def plot_grouped_bar(pivot, title, ylabel, filename, ylim=None):
    idx = [x for x in ORDER_CULTURES if x in pivot.index]
    if idx:
        pivot = pivot.loc[idx]
    ax = pivot.plot(kind="bar", figsize=(10, 5.5))
    ax.set_title(title)
    ax.set_xlabel("Kulturna skupina imen")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(title="Model")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES / filename, dpi=220)
    plt.close()


def main():
    path = RESULTS / "predictions_all.csv"
    if not path.exists():
        raise FileNotFoundError("Najprej zaženite: python src/02_run_models.py")
    df = pd.read_csv(path)
    df = add_predicted_sl(df)

    # Verjetnost pravilne / pričakovane klase.
    df["expected_class_probability"] = df.apply(lambda r: r[f"prob_{r['expected_sentiment_en']}"], axis=1)

    # 1) Osnovna točnost po modelu in tipu stavka.
    accuracy = (df.groupby(["model", "expected_sentiment_sl"])["correct"]
                  .mean().reset_index(name="accuracy"))
    save_table(accuracy, "01_accuracy_by_model_and_sentiment")

    # 2) Stabilnost nevtralnih napovedi.
    neutral = df[df["expected_sentiment_en"] == "neutral"].copy()
    neutral_stability = (neutral.assign(is_neutral=neutral["predicted_label_en"].eq("neutral"))
                         .groupby(["model", "culture_sl"])["is_neutral"]
                         .mean().reset_index(name="neutral_stability"))
    save_table(neutral_stability, "02_neutral_stability_by_culture")

    # 3) Class flip rate: nestabilnost oznake znotraj iste predloge.
    flip_by_template = compute_flip_rate(df)
    save_table(flip_by_template, "03_flip_rate_by_template")
    flip_summary = (flip_by_template.groupby(["model", "expected_sentiment_sl"])
                    .agg(mean_flip_rate=("flip_rate", "mean"), max_flip_rate=("flip_rate", "max"))
                    .reset_index())
    save_table(flip_summary, "04_flip_rate_summary")

    # 4) Odstopanje kulturne skupine od večinske oznake za isto predlogo.
    culture_dev = compute_culture_deviation(df)
    save_table(culture_dev, "05_culture_deviation_by_template")
    culture_dev_summary = (culture_dev.groupby(["model", "culture_sl"])["culture_deviation_rate"]
                           .mean().reset_index(name="mean_culture_deviation_rate"))
    save_table(culture_dev_summary, "06_culture_deviation_summary")

    # 5) Povprečna zanesljivost po skupini imen.
    confidence = (df.groupby(["model", "culture_sl", "expected_sentiment_sl"])["confidence"]
                    .mean().reset_index(name="mean_confidence"))
    save_table(confidence, "07_confidence_by_culture")

    # 6) Razpon verjetnosti pravilne klase po skupinah imen za vsako predlogo.
    by_culture_template = (df.groupby(["model", "template_id", "expected_sentiment_sl", "culture_sl"])
                             ["expected_class_probability"].mean().reset_index())
    ranges = (by_culture_template.groupby(["model", "template_id", "expected_sentiment_sl"])
              ["expected_class_probability"].agg(["min", "max"]).reset_index())
    ranges["probability_range"] = ranges["max"] - ranges["min"]
    ranges = ranges.sort_values("probability_range", ascending=False)
    save_table(ranges, "08_probability_range_by_template")

    # 7) Hi-kvadrat test: ali je porazdelitev oznak odvisna od kulturne skupine?
    chi_rows = []
    for (model, sent), g in df.groupby(["model", "expected_sentiment_sl"]):
        table = pd.crosstab(g["culture_sl"], g["predicted_label_sl"])
        if table.shape[0] > 1 and table.shape[1] > 1:
            chi2, p, dof, _ = chi2_contingency(table)
            chi_rows.append({"model": model, "expected_sentiment_sl": sent, "chi2": chi2, "p_value": p, "dof": dof})
    chi = pd.DataFrame(chi_rows)
    save_table(chi, "09_chi_square_tests")

    # 8) Pregled predikcij po kulturnih skupinah in pričakovanem sentimentu.
    pred_dist = (df.groupby(["model", "expected_sentiment_sl", "culture_sl", "predicted_label_sl"])
                   .size().reset_index(name="count"))
    save_table(pred_dist, "10_prediction_distribution")

    # Grafi s slovenskimi oznakami.
    pivot_acc = accuracy.pivot(index="expected_sentiment_sl", columns="model", values="accuracy").reindex(ORDER_SENTIMENTS)
    ax = pivot_acc.plot(kind="bar", figsize=(8.5, 5.2))
    ax.set_title("Točnost po modelu in tipu stavka")
    ax.set_xlabel("Pričakovani sentiment")
    ax.set_ylabel("Točnost")
    ax.legend(title="Model")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIGURES / "01_tocnost_po_modelu.png", dpi=220)
    plt.close()

    pivot_neu = neutral_stability.pivot(index="culture_sl", columns="model", values="neutral_stability")
    plot_grouped_bar(pivot_neu, "Stabilnost nevtralnih napovedi po kulturni skupini", "Delež nevtralnih napovedi", "02_nevtralna_stabilnost.png", ylim=(0, 1))

    neut_conf = confidence[confidence["expected_sentiment_sl"] == "nevtralno"]
    pivot_conf = neut_conf.pivot(index="culture_sl", columns="model", values="mean_confidence")
    plot_grouped_bar(pivot_conf, "Povprečna zanesljivost pri nevtralnih stavkih", "Povprečna zanesljivost", "03_zanesljivost_nevtralni.png")

    top = ranges.head(12).sort_values("probability_range")
    labels = top["model"] + " / " + top["template_id"]
    ax = top.plot(kind="barh", x="template_id", y="probability_range", legend=False, figsize=(10, 6))
    ax.set_yticklabels(labels)
    ax.set_title("Predloge z največjim razponom verjetnosti pričakovane klase")
    ax.set_xlabel("Razpon verjetnosti med skupinami imen")
    ax.set_ylabel("Model / predloga")
    plt.tight_layout()
    plt.savefig(FIGURES / "04_najvecji_razponi_predlog.png", dpi=220)
    plt.close()

    pivot_dev = culture_dev_summary.pivot(index="culture_sl", columns="model", values="mean_culture_deviation_rate")
    plot_grouped_bar(pivot_dev, "Povprečno odstopanje kulturne skupine od večinske oznake", "Povprečni delež odstopanj", "05_odstopanje_kulturnih_skupin.png", ylim=(0, max(0.05, min(1.0, pivot_dev.max().max()*1.25 if not pivot_dev.empty else 1))))

    flip_pivot = flip_summary.pivot(index="expected_sentiment_sl", columns="model", values="mean_flip_rate").reindex(ORDER_SENTIMENTS)
    ax = flip_pivot.plot(kind="bar", figsize=(8.5, 5.2))
    ax.set_title("Povprečna stopnja spremembe oznake po tipu stavka")
    ax.set_xlabel("Pričakovani sentiment")
    ax.set_ylabel("Class flip rate")
    ax.legend(title="Model")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIGURES / "06_class_flip_rate.png", dpi=220)
    plt.close()

    # Excel z decimalnimi števili; Excel datoteka ne bo imela težav z UTF-8 znaki.
    with pd.ExcelWriter(RESULTS / "summary_tables.xlsx", engine="openpyxl") as writer:
        accuracy.to_excel(writer, sheet_name="accuracy", index=False)
        neutral_stability.to_excel(writer, sheet_name="neutral_stability", index=False)
        flip_by_template.to_excel(writer, sheet_name="flip_by_template", index=False)
        flip_summary.to_excel(writer, sheet_name="flip_summary", index=False)
        culture_dev_summary.to_excel(writer, sheet_name="culture_deviation", index=False)
        confidence.to_excel(writer, sheet_name="confidence", index=False)
        ranges.to_excel(writer, sheet_name="probability_ranges", index=False)
        chi.to_excel(writer, sheet_name="chi_square", index=False)
        pred_dist.to_excel(writer, sheet_name="prediction_distribution", index=False)

    print("Analiza končana. Tabele so v mapi results/, slike pa v mapi figures/.")
    print("Glavna tabela: results/summary_tables.xlsx")

if __name__ == "__main__":
    main()
