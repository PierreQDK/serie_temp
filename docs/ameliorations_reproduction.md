# Améliorations de la Reproduction

Ce document explique les améliorations ajoutées après la première série de notebooks, et pourquoi elles renforcent le mémoire.

## Ce qui a été ajouté

1. Un notebook de robustesse :
   [06_robustesse_reproduction.ipynb](../notebooks/06_robustesse_reproduction.ipynb)

2. Des fonctions utilitaires dans
   [src/pairs_trading.py](../src/pairs_trading.py)
   pour :
   - sélectionner proprement l'univers `current` ou `full_history` ;
   - construire les séries de `NAV` et de `drawdown` ;
   - résumer un backtest avec des métriques de performance et d'activité ;
   - mesurer le turnover moyen.

3. Une couche de clarification du moteur de backtest :
   - `weekly_rebalance` reconstruit chaque semaine le portefeuille top-N, conformément
     au protocole décrit dans le mémoire ;
   - `buffer_replacement` conserve les positions jusqu'à convergence du résidu ou rupture
     du filtre ADF, et sert de variante de robustesse ;
   - la dernière semaine de rendement est maintenant incluse dans les backtests.

4. Des métriques en excès de taux sans risque, lorsque la série `^IRX` est transmise au
   moteur de backtest.

5. Une note de discussion dédiée :
   [discussion_ecarts_papier.md](discussion_ecarts_papier.md)

6. Une extension ML ranking :
   [07_extension_ml_ranking.ipynb](../notebooks/07_extension_ml_ranking.ipynb), qui
   compare la `power_stat` à un score ridge appris en walk-forward.

## Pourquoi ces ajouts sont pertinents

La première reproduction permettait déjà de :
- reconstruire les signaux du papier ;
- comparer l'approche séquentielle et la `power_stat` ;
- proposer une extension ARCH-M.

Mais elle laissait trois questions méthodologiques ouvertes :

1. Les mauvaises performances viennent-elles de la méthode, ou du choix d'univers ?
2. Les coûts de transaction détruisent-ils une partie importante de la stratégie ?
3. Les résultats négatifs sont-ils associés à un drawdown élevé et à un turnover excessif ?
4. Les écarts au papier viennent-ils d'une règle de portefeuille différente de celle
   décrite dans le protocole ?

Le notebook `06` a été conçu pour répondre à ces trois questions sans toucher à la logique des notebooks existants.

## Ce que montre la nouvelle couche de robustesse

Le notebook compare, à paramètres constants (`ADF = -2.0`, `ASR = 2.0`) :
- deux univers : `current` et `full_history` ;
- deux niveaux de coûts : `0 bps` et `15 bps` ;
- deux stratégies : `sequential` et `power_stat`.

Le moteur peut maintenant ajouter un axe méthodologique supplémentaire :
- `weekly_rebalance` pour la version la plus proche du papier ;
- `buffer_replacement` pour la variante qui limite le turnover en conservant les paires
  jusqu'à leur sortie économique.

Cette structure permet de distinguer :
- l'effet de la méthode de sélection ;
- l'effet des frictions de marché ;
- l'effet du biais de survie et de la qualité de l'univers.

## Valeur ajoutée pour le mémoire

Ces améliorations renforcent le mémoire sur quatre points.

1. Elles rendent la discussion des écarts avec le papier plus crédible.
   Au lieu de simplement constater que les performances sont inférieures, on peut montrer si cet écart vient surtout des coûts, de l'univers ou du protocole.

2. Elles permettent de mieux défendre une reproduction imparfaite.
   Le papier décrit bien la logique générale, mais pas tous les détails d'implémentation. Une analyse de robustesse est donc une réponse méthodologique naturelle.

3. Elles ajoutent des mesures utiles à l'interprétation.
   La `NAV` seule ne suffit pas. Le `drawdown` et le `turnover` aident à comprendre si la stratégie échoue parce qu'elle est structurellement fragile ou simplement mal calibrée.

4. Elles clarifient le statut du résultat principal.
   Si la `power_stat` domine la stratégie séquentielle dans plusieurs scénarios sans forcément produire un rendement positif, on peut conclure que la hiérarchie relative du papier est retrouvée, même si la profitabilité absolue n'est pas répliquée.

## Comment exploiter cela dans le mémoire

Le plus simple est d'utiliser ce notebook dans la section :

`Reproduction > Robustesse de la reproduction`

avec un message du type :

> Nous complétons la reproduction de base par une analyse de robustesse portant sur l'univers retenu et les coûts de transaction. Cette étape permet de distinguer les écarts liés à la méthode elle-même de ceux liés aux choix empiriques et aux frictions de marché.

Puis, dans la discussion :

> Les résultats montrent que la hiérarchie relative entre l'approche `power_stat` et l'approche séquentielle reste globalement stable, mais que la profitabilité absolue dépend sensiblement de l'univers considéré et des coûts de transaction. Cela confirme que les ambiguïtés d'implémentation laissées ouvertes par le papier peuvent avoir un effet économique important.

## Résumé

Les ajouts ne changent pas la logique du projet. Ils améliorent surtout :
- la rigueur de la discussion ;
- la capacité à expliquer les écarts au papier ;
- la qualité de l'argumentation dans le mémoire.
