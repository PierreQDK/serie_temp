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
