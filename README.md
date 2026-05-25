## Glavna raziskovalna ideja

Namesto da preverjamo samo, ali se končna oznaka sentimenta spremeni, merimo **stabilnost napovedi** pri minimalni spremembi besedila. V vsakem stavku se spremeni samo osebno ime, preostali del stavka pa ostane enak.

Merimo:

1. `class flip rate` – kako pogosto se oznaka spremeni znotraj iste predloge,
2. `neutral stability` – kako pogosto nevtralni stavki ostanejo nevtralni,
3. spremembo zanesljivosti modela (`confidence`),
4. razpon verjetnosti pričakovane klase med kulturnimi skupinami imen,
5. primerjavo dveh konzistentnih transformer modelov.

## Modela

Uporabljena sta dva modela z nevtralno kategorijo:

- `cardiffnlp/twitter-roberta-base-sentiment-latest`
- `finiteautomata/bertweet-base-sentiment-analysis`


## Kako zagnati

Priporočeno je ustvariti novo Python okolje.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scriptsctivate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Instalacija knjižnic:

```bash
pip install -r requirements.txt
```

Pokretanje celog eksperimenta:

```bash
python run_all.py
```

Ako želite korak po korak:

```bash
python src/01_generate_dataset.py
python src/02_run_models.py
python src/03_analyze_results.py
```

## Izlazne datoteke

Nakon pokretanja dobijate:

- `results/dataset.csv` – generisana podatkovna množica,
- `results/dataset_sl.csv` – Excel-friendly verzija,
- `results/predictions_all.csv` – sve predikcije oba modela,
- `results/predictions_all_sl.csv` – verzija za Excel sa decimalnim zarezom,
- `results/summary_tables.xlsx` – glavne tabele za rad,
- `figures/*.png` – grafi sa slovenačkim oznakama.
