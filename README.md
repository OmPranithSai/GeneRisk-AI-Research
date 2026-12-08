# GeneRisk AI research materials

Research code and aggregate results for **GeneRisk AI: Predicting rs699 G-Allele Carrier Status Using Eight Nearby DNA Markers**.

The outcome is AA versus AG/GG at rs699. The study evaluates 2,504 participants in the 1000 Genomes Phase 3 panel. Each of the five regional groups was held out once. No blood-pressure outcomes were used.

## Reported results

| Method | Correct / 2,504 | Accuracy | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Majority rule | 2,189 | 87.42% | 50.00% |
| rs5051 dosage rule | 2,477 | 98.92% | 96.94% |
| Eight-marker CatBoost | 2,495 | 99.64% | 98.84% |

The pooled CatBoost confusion matrix is [[308, 7], [2, 2187]] (rows observed, columns predicted, AA first). The archived report also includes the exploratory GA neural-network comparator. CatBoost is the application classifier.

## Check the saved results

Open **local-panel.json** at the repository root. It is the aggregate report distributed as models/local-panel.json in the original project. The folds array contains per-region counts; overall contains pooled results.

## Reproduce the study

From this directory, use Python 3.12 and a fresh virtual environment:

```sh
python -m pip install -r requirements.txt
python panel_study.py public-cache
```

The first run needs internet access to download public population assignments and genotype calls. It caches downloads in public-cache and writes the fitted model and new aggregate report under models/. Compare models/local-panel.json with the archived local-panel.json. Remote records and dependency versions can change. The original cache and participant-level records are excluded.

panel_study.py implements data collection, allele encoding and regional evaluation. benchmark.py supplies neural-network comparison and resampling functions; its imports use train.py and genetics.py. The runtime dependencies include threadpoolctl via scikit-learn.

## Data sources

- [1000 Genomes Phase 3 panel](https://1000genomes.s3.amazonaws.com/release/20130502/integrated_call_samples_v3.20130502.ALL.panel)
- [Ensembl human variation service](https://rest.ensembl.org/documentation/info/variation_id)
- [Phase 3 reference publication](https://doi.org/10.1038/nature15393)
