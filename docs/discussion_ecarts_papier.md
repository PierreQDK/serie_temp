# Discussion des écarts avec Law, Li et Yu (2018)

Ce document sert de passerelle entre le PDF de cadrage du mémoire et l'état actuel de
l'implémentation. Il explicite les points sur lesquels la reproduction est alignée avec le
papier, puis les écarts qui peuvent expliquer pourquoi les performances absolues obtenues
sont négatives.

## Alignements avec le protocole décrit

Le projet reproduit les briques principales du papier :

- données hebdomadaires sur un univers d'actions américaines ;
- construction de paires intra-sectorielles via GICS niveau II ;
- fenêtre de formation rolling de 52 semaines ;
- estimation du hedge ratio par moindres carrés totaux (TLS) ;
- calcul du résidu de cointégration, de l'ADF, de l'ASR et de la power statistic ;
- comparaison entre stratégie séquentielle et stratégie single-stage ;
- portefeuille plafonné à 20 paires ;
- coûts de transaction paramétrables, calibrés à 15 bps par côté dans la baseline.

## Écarts empiriques importants

### Univers

Le papier travaille sur des univers historiques plus larges, notamment S&P 500 pour les
États-Unis. Le projet utilise les composants courants du S&P 100, téléchargés en 2026,
puis reconstruit l'historique 2007-2016. Cela crée deux limites :

- un univers plus concentré, donc moins de paires candidates ;
- un biais de survie, car les titres retenus sont connus ex post.

Le mode `full_history` du projet ne signifie pas "composition historique réelle". Il
désigne seulement les tickers courants du S&P 100 qui disposent d'un historique complet
sur 2007-2016.

### Règle de portefeuille

Le PDF décrit un portefeuille reconstruit chaque semaine à partir du top-N. Le projet
disposait initialement d'une règle plus prudente : les paires déjà ouvertes étaient gardées
jusqu'au retour du résidu vers zéro ou jusqu'à la perte du filtre ADF.

Le moteur distingue désormais deux modes :

- `weekly_rebalance` : mode par défaut, portefeuille reconstruit chaque semaine selon le top-N ;
- `buffer_replacement` : conservation des paires jusqu'à convergence ou rupture du filtre ADF.

Le mode `weekly_rebalance` est plus proche du protocole écrit dans le mémoire. Le mode
`buffer_replacement` reste utile comme variante de robustesse, car il réduit le turnover
et documente l'effet des règles de sortie.

### Coûts de transaction

Les coûts ont un effet très marqué dans la reproduction. En baseline `ADF=-2.0`,
`ASR=2.0`, univers `full_history`, la stratégie power statistic reste négative avec ou
sans coûts, mais les coûts font passer la NAV finale d'environ `0.824` à `0.482` dans
l'ancien protocole `buffer_replacement`.

Cet ordre de grandeur suggère que l'écart avec le papier vient autant des frictions et du
turnover que de la capacité de la power statistic à classer les paires.

### Taux sans risque

Le taux `^IRX` est collecté dans les données. Les métriques du moteur intègrent désormais
des mesures en excès de taux sans risque :

- `annualized_excess_return` ;
- `annualized_excess_volatility` ;
- `annualized_excess_sharpe` ;
- `average_weekly_risk_free`.

Le Sharpe historique du projet (`annualized_sharpe`) est conservé pour compatibilité, mais
la discussion du mémoire devrait privilégier l'excess Sharpe lorsqu'un taux sans risque est
fourni.

## Lecture recommandée pour le mémoire

La conclusion ne doit pas être que la power statistic "réplique" parfaitement le papier.
La lecture la plus robuste est la suivante :

> Sur notre univers S&P 100 courant, la power statistic améliore souvent le profil relatif
> par rapport à l'approche séquentielle, notamment en drawdown et en Sharpe, mais la
> profitabilité absolue du papier n'est pas retrouvée. Les écarts semblent venir de la
> différence d'univers, du biais de survie résiduel, de la taille réduite du nombre de
> paires candidates, des coûts de transaction et de la règle de gestion des positions.

Ce résultat reste exploitable : il montre que la hiérarchie économique proposée par Law,
Li et Yu peut être partiellement retrouvée, tout en soulignant que la stratégie est très
sensible au protocole empirique.

## Extension ML ranking

L'extension `07_extension_ml_ranking.ipynb` formalise une innovation technique simple :
la power statistic est traitée comme une règle de classement paramétrique, puis comparée
à un score appris.

Le modèle retenu est volontairement sobre :

- régression ridge standardisée ;
- entraînement walk-forward uniquement sur les dates passées ;
- même univers éligible que la baseline (`ADF <= seuil`, `ASR >= seuil`) ;
- sélection top-N par rendement hebdomadaire prédit.

Cette extension est pertinente pour le mémoire si elle est présentée comme un test
méthodologique, pas comme une promesse de surperformance. Elle permet de poser la
question suivante :

> Une règle supervisée de classement des paires améliore-t-elle la power statistic, ou bien
> le bruit des rendements hebdomadaires rend-il la règle paramétrique difficile à battre ?
