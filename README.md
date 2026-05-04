# serie_temp

Script de collecte pour un projet de mémoire en pairs trading.

Le script télécharge:
- les composants actuels du S&P 100;
- les prix de clôture ajustés hebdomadaires sur `2007-01-01` à `2016-12-31`;
- le taux sans risque `^IRX` en fréquence hebdomadaire;
- un mapping vers un groupe GICS niveau II, avec overrides explicites pour les cas où Yahoo et le secteur S&P divergent.

Exécution:

```bash
uv run python main.py
```

Fichiers générés dans `data/`:
- `sp100_constituents_current.csv`
- `sp100_gics_mapping.csv`
- `sp100_weekly_adj_close.csv`
- `sp100_history_coverage.csv`
- `risk_free_irx_weekly.csv`
- `dataset_metadata.json`

Notebooks du mémoire:
- `notebooks/01_analyse_donnees.ipynb`
- `notebooks/02_construction_signaux_cointegration.ipynb`
- `notebooks/03_reproduction_strategie_sequentielle.ipynb`
- `notebooks/04_reproduction_power_statistic.ipynb`
- `notebooks/05_extension_archm.ipynb`
- `notebooks/06_robustesse_reproduction.ipynb`
- `notebooks/07_extension_ml_ranking.ipynb`

Modes de backtest:
- `weekly_rebalance`: mode par défaut, reconstruit chaque semaine le portefeuille top-N, au plus proche du protocole décrit dans le mémoire;
- `buffer_replacement`: conserve les paires ouvertes jusqu'à convergence du résidu ou perte du filtre ADF, utile comme variante de robustesse.

Les métriques peuvent intégrer le taux sans risque hebdomadaire `^IRX` via les colonnes
`annualized_excess_return`, `annualized_excess_volatility` et `annualized_excess_sharpe`.

Notes méthodologiques:
- `docs/ameliorations_reproduction.md`
- `docs/discussion_ecarts_papier.md`

Extension ML:
- le notebook `07_extension_ml_ranking.ipynb` compare les baselines `sequential` et
  `power_stat` à un score ridge appris en walk-forward, sans fuite d'information.
