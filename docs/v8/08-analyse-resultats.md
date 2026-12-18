# 08 — Analyse des résultats de résolution

> Dernière mise à jour : avril 2026 — Résultats sur 17 corpus avec index

---

## Table des matières

1. [Vue d'ensemble](#1-vue-densemble)
2. [Tableau de synthèse par corpus](#2-tableau-de-synthèse-par-corpus)
3. [Métriques agrégées](#3-métriques-agrégées)
4. [Analyse par méthode de résolution](#4-analyse-par-méthode-de-résolution)
5. [Corpus performants — ce qui fonctionne bien](#5-corpus-performants--ce-qui-fonctionne-bien)
6. [Corpus en difficulté — analyse des échecs](#6-corpus-en-difficulté--analyse-des-échecs)
7. [Patterns d'échec transversaux](#7-patterns-déchec-transversaux)
8. [Potentiel d'amélioration](#8-potentiel-damélioration)
9. [Conclusions](#9-conclusions)

---

## 1. Vue d'ensemble

Les 17 corpus possédant un index exploitable ont été traités intégralement par le pipeline 4 stages (extraction → résolution → évaluation → injection). Le modèle LLM utilisé pour l'évaluation et la résolution globale est **Qwen/Qwen2.5-72B-Instruct-AWQ** servi par vLLM sur 4×A100-40GB (HPC) ou localement en WSL.

**Chiffres globaux :**

| Métrique                                        | Valeur              |
| ----------------------------------------------- | ------------------- |
| Corpus traités                                  | 17                  |
| Entrées CSV totales                             | 57 152              |
| Entrées évaluées par LLM                        | 56 593              |
| Entrées appariées (matched)                     | 56 272 (98,5 %)     |
| Entrées non résolues (UNRESOLVED)               | 880 (1,5 %)         |
| Qualité moyenne pondérée                        | **4,55 / 5**        |
| Entrées parfaites (5/5)                         | 43 222 (76,4 %)     |
| Entrées bonnes (4/5)                            | 9 697 (17,1 %)      |
| Entrées **correctes** (≥ 4/5)                   | **52 919 (93,5 %)** |
| Entrées erronées (1/5)                          | 3 621 (6,4 %)       |
| Entrées erronées résiduelles (après `best_act`) | 1 122 (2,0 %)       |
| Résolutions via global search                   | 2 054 (3,6 %)       |

---

## 2. Tableau de synthèse par corpus

### 2.1 Qualité de l'évaluation LLM

Chaque entrée est notée 1–5 par le LLM. Les colonnes `5/5` et `1/5` sont les pourcentages de notes parfaites et erronées. `Q̄` = qualité moyenne. Le classement est par qualité décroissante.

| #   | Corpus               | Lignes | Évaluées |        Q̄ |    5/5 |    4/5 |    1/5 | UNRESOLVED | Still NONE |
| --- | -------------------- | -----: | -------: | -------: | -----: | -----: | -----: | ---------: | ---------: |
| 1   | **Paris-S-Merri**    |    728 |      725 | **4,77** | 85,7 % | 11,4 % |  2,9 % |         40 |          4 |
| 2   | **Montmartre**       |  1 138 |    1 134 | **4,74** | 86,5 % |  9,2 % |  4,2 % |         81 |         15 |
| 3   | **Orléans-S-Croix**  |  3 450 |    3 397 | **4,71** | 85,5 % |  9,8 % |  4,7 % |        278 |         53 |
| 4   | **S-Christophe**     |    430 |      426 | **4,69** | 85,7 % |  8,7 % |  5,6 % |         40 |          8 |
| 5   | **Roche**            |    777 |      772 | **4,65** | 78,5 % | 16,8 % |  4,7 % |         92 |          5 |
| 6   | **Epernon**          |    790 |      776 | **4,64** | 80,2 % | 14,3 % |  5,3 % |         83 |         13 |
| 7   | **Delaforge**        |  4 392 |    4 362 | **4,64** | 80,8 % | 13,7 % |  5,5 % |        828 |         76 |
| 8   | **S-Magloire T3**    |  8 528 |    8 450 | **4,64** | 77,3 % | 18,1 % |  4,4 % |        642 |        107 |
| 9   | **Maintenon**        |    226 |      222 | **4,62** | 79,3 % | 14,9 % |  5,9 % |         29 |          9 |
| 10  | **NDP 4**            | 17 962 |   17 898 | **4,59** | 77,8 % | 16,1 % |  6,2 % |      2 428 |        297 |
| 11  | **S-Magloire T2**    |  5 643 |    5 481 | **4,54** | 77,7 % | 14,2 % |  7,8 % |        863 |        103 |
| 12  | **Chartres-N-D**     |  6 305 |    6 245 | **4,54** | 70,6 % | 23,8 % |  5,5 % |        678 |        114 |
| 13  | **Port-Royal**       |    726 |      724 | **4,52** | 77,2 % | 14,5 % |  8,3 % |         80 |         29 |
| 14  | **Vaux-de-Cernay**   |  3 210 |    3 188 | **4,50** | 71,1 % | 21,9 % |  6,9 % |        324 |         37 |
| 15  | **Corbeil-S-Spire**  |    792 |      790 | **4,12** | 59,0 % | 25,3 % | 15,6 % |        153 |         12 |
| 16  | **S-Leu-d'Esserent** |  1 703 |    1 694 | **3,99** | 51,4 % | 31,1 % | 17,3 % |        493 |         92 |
| 17  | **S-Gondon**         |    352 |      309 | **3,53** | 45,3 % | 23,9 % | 30,7 % |        164 |         11 |

### 2.2 Taux d'appariement (CSV)

Résultats après le pipeline complet (resolve + assess + global search). `Matched` = entrées ayant un acte assigné. `HIGH` = confiance haute. `GLOBAL` = assignées par global search.

| Corpus         | Lignes | Matched |    % Match |   HIGH | GLOBAL | FALSE_REF |
| -------------- | -----: | ------: | ---------: | -----: | -----: | --------: |
| S-Merri        |    728 |     724 | **99,5 %** |    656 |     10 |         2 |
| S-Magloire T3  |  8 528 |   8 487 | **99,5 %** |  5 473 |    198 |        37 |
| Montmartre     |  1 138 |   1 130 | **99,3 %** |  1 051 |     20 |         4 |
| Vaux-de-Cernay |  3 210 |   3 179 | **99,0 %** |  2 586 |    138 |        15 |
| Orléans        |  3 450 |   3 404 | **98,7 %** |  3 073 |     67 |        16 |
| Chartres-N-D   |  6 305 |   6 223 | **98,7 %** |  4 548 |    146 |        33 |
| NDP 4          | 17 962 |  17 698 | **98,5 %** | 14 131 |    403 |        29 |
| Port-Royal     |    726 |     714 | **98,3 %** |    567 |     14 |         1 |
| Delaforge      |  4 392 |   4 314 | **98,2 %** |  3 307 |    112 |         7 |
| Epernon        |    790 |     775 | **98,1 %** |    645 |     21 |         5 |
| S-Christophe   |    430 |     421 | **97,9 %** |    375 |      9 |         4 |
| S-Magloire T2  |  5 643 |   5 512 | **97,7 %** |  4 283 |    242 |        81 |
| Corbeil        |    792 |     774 | **97,7 %** |    543 |     91 |         2 |
| Maintenon      |    226 |     220 | **97,3 %** |    155 |      — |         — |
| S-Leu          |  1 703 |   1 643 | **96,5 %** |  1 030 |    138 |         5 |
| Roche          |    777 |     749 | **96,4 %** |    586 |     16 |         2 |
| S-Gondon       |    352 |     305 | **86,6 %** |     95 |     56 |        14 |

---

## 3. Métriques agrégées

### 3.1 Distribution globale de la qualité

Sur les 56 593 entrées évaluées :

| Note | Nombre |      % | Interprétation                                       |
| ---- | -----: | -----: | ---------------------------------------------------- |
| 5/5  | 43 222 | 76,4 % | Match parfait — la mention est trouvée dans l'acte   |
| 4/5  |  9 697 | 17,1 % | Match correct — mention probable, légère incertitude |
| 3/5  |     53 |  0,1 % | Match acceptable — présence indirecte                |
| 2/5  |      0 |  0,0 % | —                                                    |
| 1/5  |  3 621 |  6,4 % | Erreur — l'acte assigné ne correspond pas            |

**93,5 % des entrées** reçoivent une note ≥ 4/5, soit un match correct ou parfait.

### 3.2 Amélioration potentielle via `best_act`

L'évaluateur LLM propose un `best_act` alternatif quand il identifie un meilleur candidat. Si toutes les propositions `best_act` étaient appliquées :

| Métrique    |           Avant | Après `best_act` |          Δ |
| ----------- | --------------: | ---------------: | ---------: |
| Entrées 5/5 | 43 222 (76,4 %) |  46 367 (81,9 %) |     +3 145 |
| Entrées 1/5 |   3 621 (6,4 %) |    1 122 (2,0 %) | **−2 499** |

L'application des propositions `best_act` réduirait les erreurs de **69 %**.

### 3.3 Entrées UNRESOLVED et Still NONE

| Métrique                           | Nombre | % du total |
| ---------------------------------- | -----: | ---------: |
| UNRESOLVED (pas d'acte assigné)    |    880 |      1,5 % |
| ↳ dont `best_act` proposé          |      — |          — |
| Still NONE (aucun candidat trouvé) |    961 |      1,7 % |

Les entrées « Still NONE » sont celles pour lesquelles même le global search n'a trouvé aucun candidat plausible. Ces cas sont principalement :
- Des labels renvoyant à des notes éditoriales non reproduites dans le texte TEI
- Des renvois à des actes dont l'encodage XML est incomplet
- Des entrées d'index purement renvoyantes (« v. tel nom »)

---

## 4. Analyse par méthode de résolution

### 4.1 Distribution des méthodes (CSV final)

| Méthode              | Entrées |      % | Description                                  |
| -------------------- | ------: | -----: | -------------------------------------------- |
| `HUNGARIAN`          |  47 595 | 83,3 % | Assignation optimale par algorithme hongrois |
| `ASSESS_QA`          |   6 678 | 11,7 % | Correction par le LLM évaluateur             |
| `DUPE_RESOLVE`       |   1 217 |  2,1 % | Résolution de doublons siblings              |
| `GLOBAL_HUNGARIAN`   |   1 791 |  3,1 % | Global search + assignation hongroise        |
| `GLOBAL_FALLBACK`    |     517 |  0,9 % | Global search sans candidat hongrois         |
| `ASSESS_QA_NO_MATCH` |      41 |  0,1 % | LLM confirme absence de match                |
| `UNRESOLVED`         |     230 |  0,4 % | Pipeline complet sans résultat               |

### 4.2 Observations

- **L'algorithme hongrois** résout correctement plus de **83 %** des entrées en première passe, sans intervention LLM.
- **L'évaluation LLM** (`ASSESS_QA`) corrige environ **12 %** des entrées — essentiellement des cas où le scoring heuristique a proposé un acte correct mais un acte voisin était meilleur, ou des cas de multi-references.
- **Le global search** (`GLOBAL_HUNGARIAN` + `GLOBAL_FALLBACK`) récupère **2 308 entrées** (4,0 %) qui étaient UNRESOLVED après les deux premières passes. C'est un filet de sécurité efficace.
- **La déduplication** (`DUPE_RESOLVE`) reste modérée à **2,1 %**, signe que l'assignation hongroise fait bien son travail d'optimisation globale.

### 4.3 Niveaux de confiance (CSV final)

| Confiance       | Entrées |      % |
| --------------- | ------: | -----: |
| HIGH            |  42 886 | 75,0 % |
| MEDIUM          |   7 152 | 12,5 % |
| LOW             |     704 |  1,2 % |
| RESOLVED_GLOBAL |   1 682 |  2,9 % |
| RESOLVED_QA     |   3 862 |  6,8 % |
| UNRESOLVED      |     880 |  1,5 % |

**75 % des entrées** ont une confiance HIGH, c'est-à-dire un score heuristique élevé avec preuve textuelle (`mot_exact`), sans alerte footnote-only, et un Δ faible entre le 1er et 2ème candidat.

---

## 5. Corpus performants — ce qui fonctionne bien

### 5.1 Le trio de tête : S-Merri, Montmartre, Orléans

Ces trois corpus atteignent une qualité moyenne ≥ 4,71/5 avec plus de 85 % de notes parfaites (5/5). Caractéristiques partagées :

- **Index bien structuré** : labels clairs, sans hiérarchie imbriquée. Chaque entrée désigne un nom de lieu ou de personne identifiable.
- **Ratio index/actes modéré** : le nombre de renvois par acte est raisonnable (~3–5 entrées/acte), évitant les cascades de déduplication.
- **Texte latin riche** : les actes contiennent des mentions claires et complètes des noms indexés.
- **Peu de multi-références complexes** : les entrées pointant vers plusieurs pages sont résolues sans collision.

### 5.2 Corpus à haute confiance : Epernon, Delaforge, S-Magloire T3

Qualité 4,64/5. Caractéristiques :

- **Delaforge** : toutes les entrées possèdent déjà un `@target` dans le XML source (`match_method = EXISTING`). Le pipeline n'a pas besoin de résoudre les renvois — il les valide et les évalue. Le taux élevé de 5/5 (80,8 %) confirme la qualité de l'indexation originale.
- **S-Magloire T3** : malgré 8 528 entrées (3ème plus grand corpus), le filtre des refs bold (§ 07) et la bonne structure TEI produisent un taux de match de 99,5 %.
- **Epernon** : corpus de taille modeste (790 entrées) servant historiquement de corpus de test depuis les premières versions du pipeline. Les résultats v8 (80,2 % 5/5) confirment la progression par rapport aux versions antérieures (~60-70 %).

### 5.3 Le heavyweight : NDP 4

Avec **17 962 entrées** (31 % du corpus total), NDP 4 est le plus grand cartulaire. Ses résultats sont remarquables :

- 77,8 % de 5/5 et Q̄ = 4,59 malgré la taille
- 63,5 % d'entrées multi-références (le plus haut du corpus)
- Seulement 297 entries still NONE sur 17 962
- Le global search récupère 562 entrées (3,1 %)

La difficulté principale provient du volume : 2 428 entrées UNRESOLVED avant global search, et 1 107 notées 1/5. Cependant, après application des propositions `best_act`, les erreurs 1/5 descendent à 346 (1,9 %).

---

## 6. Corpus en difficulté — analyse des échecs

### 6.1 S-Gondon — le cas extrême (Q̄ = 3,53)

**Statistiques** : 352 entrées, 309 évaluées, 30,7 % d'erreurs (1/5), seulement 45,3 % de 5/5.

**Problème structurel identifié** : le cartulaire ne compte que **35 actes** pour **352 entrées d'index**, soit un ratio de **~10 entrées par acte** — le plus élevé du corpus. En comparaison, NDP 4 a un ratio d'environ 2–3 entrées/acte.

**Mécanisme d'échec** : Un même label d'index (ex. « Bituricensis, archiep. Aldebertus, Hildebertus ») apparaît **6 fois** dans l'index, chaque occurrence renvoyant à un acte différent parmi les 35 disponibles. Le pipeline :
1. Résout correctement les 1–2 premières occurrences via le Hungarian
2. La déduplication empêche de réutiliser les mêmes actes pour les occurrences suivantes
3. La fenêtre de candidats (±WINDOW) ne couvre pas les actes distants dans un corpus aussi court
4. Les occurrences 3–6 deviennent UNRESOLVED, puis le global search ne peut pas les récupérer car les actes ont déjà été consommés

**Diagnostic XML** : le XML est bien structuré (actes `SGGO-PR_0001` à `SGGO-PR_0035`). Le problème n'est pas un défaut d'encodage mais une difficulté intrinsèque : l'index est exceptionnellement détaillé pour un corpus aussi petit.

**Amélioration après `best_act`** : les erreurs 1/5 passent de 95 (30,7 %) à 33 (10,7 %), soit une réduction de 65 %. Le LLM identifie correctement les bons actes, mais le pipeline ne les a pas dans sa liste de candidats au moment de l'assignation.

### 6.2 S-Leu-d'Esserent — le problème du GUARDRAIL (Q̄ = 3,99)

**Statistiques** : 1 703 entrées, 17,3 % d'erreurs, 51,4 % de 5/5.

**Trois sources d'échec identifiées dans le XML :**

1. **Cascade DUPE_RESOLVE (35 % des 1/5)** : Même pattern que S-Gondon, avec des labels comme « Aimar II, prieur de S. Leu » apparaissant 10+ fois. Les 8ème–10ème occurrences sont systématiquement perdues.

2. **GUARDRAIL bloquant le LLM (25 % des 1/5)** : Le LLM propose le bon acte (ex. `SLES-PR_0085` pour « Agnès, femme de Pierre d'Ailly ») mais celui-ci n'est pas dans la liste de candidats du pipeline. Le garde-fou de sécurité rejette la proposition → l'entrée reste UNRESOLVED ou reçoit un acte incorrect. C'est le **problème le plus réparable** dans ce corpus.

3. **Labels hiérarchiques complexes (15 % des 1/5)** : Le format « Amiens., Clercs : Robert chancelier de France » utilise des points et deux-points pour structurer une hiérarchie. Le pipeline traite le label comme une chaîne plate, perdant la sémantique hiérarchique. Le nom pertinent pour le matching (« Robert ») est noyé dans la description structurelle.

**Diagnostic XML** : XML bien formé, ~230 actes avec IDs clairs (`SLES-PR_0001` à `SLES-PR_0230`). Mix de textes latins et de résumés en français — ce qui aide le matching dans la plupart des cas mais peut créer de la confusion quand un résumé mentionne un lieu sans que l'acte latin le confirme.

**10,2 % de « better match found »** — le plus haut de tous les corpus, confirmant que le pipeline trouve souvent un acte proche mais pas optimal.

### 6.3 Corbeil-S-Spire — la densité multi-ref (Q̄ = 4,12)

**Statistiques** : 792 entrées, 15,6 % d'erreurs, 59,0 % de 5/5, 28,7 % de multi-références.

**Mécanisme d'échec** : Même pattern de cascade DUPE_RESOLVE que S-Gondon, amplifié par une forte densité de multi-références (28,7 %, 3ème plus élevée). Le label « Adela, regina » génère **10 entrées** pour ~5 actes, causant un effondrement des occurrences tardives.

**Diagnostic XML** : ~100 actes (`SSCO-AB_0001` à `~SSCO-AB_0100`), bien structurés. Le matching est bon pour les premières occurrences (les candidats proches sont corrects) mais la fenêtre ±WINDOW ne couvre pas les actes lointains. Les 95 entrées `RESOLVED_GLOBAL` (12 % du corpus, le PLUS élevé en proportion) montrent que le global search rattrape beaucoup de cas.

**Amélioration spectaculaire après `best_act`** : les erreurs 1/5 passent de 123 (15,6 %) à seulement 12 (1,5 %), soit une réduction de **90 %**. C'est le corpus avec le plus fort potentiel d'amélioration.

---

## 7. Patterns d'échec transversaux

L'analyse des trois corpus en difficulté révèle quatre patterns d'échec récurrents, classés par impact.

### 7.1 Cascade DUPE_RESOLVE (impact : ~50 % des erreurs)

**Description** : Un label apparaît N fois dans l'index (chaque occurrence renvoyant à un acte différent). Le Hungarian assigne correctement les 1–2 premières occurrences. La déduplication considère les suivantes comme des doublons et leur retire l'acte assigné. Les occurrences tardives deviennent UNRESOLVED.

**Corpus affectés** : S-Gondon (50 erreurs), S-Leu (~150), Corbeil (~80), NDP 4 (239 `DUPE_RESOLVE`).

**Corrélation** : Ce pattern est fortement corrélé au taux de multi-références. Les corpus avec multi-ref > 25 % sont systématiquement en dessous de Q̄ = 4,2.

| Corpus   | Multi-ref % |    Q̄ |  1/5 % |
| -------- | ----------: | ---: | -----: |
| S-Gondon |      24,9 % | 3,53 | 30,7 % |
| Corbeil  |      28,7 % | 4,12 | 15,6 % |
| S-Leu    |      26,6 % | 3,99 | 17,3 % |
| NDP 4    |      63,5 % | 4,59 |  6,2 % |

NDP 4 est l'exception : malgré 63,5 % de multi-refs, sa taille (17 962 entrées, ~500 actes) dilue l'impact — chaque label ne consomme qu'une fraction des actes disponibles.

### 7.2 Fenêtre de candidats trop étroite (impact : ~25 % des erreurs)

**Description** : L'acte correct est identifié par le LLM évaluateur mais n'était pas dans la liste de candidats du pipeline (construite à partir de la table `page_to_acts` + ±WINDOW). Le garde-fou de sécurité (`GUARDRAIL`) rejette la proposition.

**Marqueurs** : Entrées notées 1/5 avec mention « GUARDRAIL: LLM proposed ACT which was not in the provided act list » dans le rapport d'évaluation.

**Portée** : ~50 entrées identifiées dans S-Leu, ~30 dans Corbeil, présent dans tous les corpus de manière sporadique.

### 7.3 Labels hiérarchiques / complexes (impact : ~15 % des erreurs)

**Description** : Certains index utilisent une structure hiérarchique (points, deux-points, parenthèses) pour organiser les entrées. Le pipeline traite le label complet comme une chaîne plate, ce qui pollue les mots-clés de recherche avec des termes structurels (noms de catégories, titres génériques).

**Exemples** :
- « Amiens., Clercs : Robert chancelier de France » → le terme pertinent est « Robert », pas « Amiens »
- « Angy (seigneurs d') : Aubri l'Enfant, fils de Raoul » → le matching cherche « Angy » alors que le nom est « Aubri »

**Corpus affectés** : Principalement S-Leu (~20–30 entrées).

### 7.4 Entrées irrescouables (impact : ~10 % des erreurs)

**Description** : Certaines entrées d'index n'ont aucune mention textuelle identifiable dans aucun acte du cartulaire. Il s'agit de :
- **Renvois éditoriaux** : « voir tel nom, mari de… » — annotations bibliographiques
- **Mentions dans notes non encodées** : l'éditeur mentionne un nom dans une note de bas de page qu'il n'a pas encodée en TEI
- **Identifications incertaines** : « Arnoul, serviteur du prieuré, qu'il faut peut-être identifier avec Arnoul, fils de Renard » — note éditoriale, pas une entrée d'index au sens strict

**Marqueurs** : Entrées « still NONE » (961 au total) + sous-ensemble des 1/5 où le LLM lui-même ne trouve aucune mention.

**Nature** : Ces échecs sont **attendus**. Aucun algorithme ne peut apparier ce qui n'existe pas dans le texte. Ils devraient être exclus des métriques de performance du pipeline.

---

## 8. Potentiel d'amélioration

### 8.1 Impact des propositions `best_act` par corpus

Le LLM évaluateur propose un `best_act` alternatif quand il trouve un meilleur candidat. Le tableau montre la réduction du taux d'erreur si ces propositions étaient intégrées :

| Corpus         | 1/5 avant | 1/5 après | Réduction |
| -------------- | --------: | --------: | --------: |
| S-Gondon       |    30,7 % |    10,7 % |     −65 % |
| S-Leu          |    17,3 % |     5,6 % |     −68 % |
| Corbeil        |    15,6 % |     1,5 % | **−90 %** |
| Port-Royal     |     8,3 % |     4,4 % |     −47 % |
| S-Magloire T2  |     7,8 % |     2,2 % |     −72 % |
| Vaux-de-Cernay |     6,9 % |     1,3 % |     −81 % |
| NDP 4          |     6,2 % |     1,9 % |     −69 % |
| Maintenon      |     5,9 % |     5,0 % |     −15 % |
| S-Christophe   |     5,6 % |     2,3 % |     −59 % |
| Chartres-N-D   |     5,5 % |     1,9 % |     −65 % |
| Delaforge      |     5,5 % |     1,9 % |     −65 % |
| Epernon        |     5,3 % |     2,2 % |     −58 % |
| Roche          |     4,7 % |     1,7 % |     −64 % |
| Orléans        |     4,7 % |     1,7 % |     −64 % |
| S-Magloire T3  |     4,4 % |     1,3 % |     −70 % |
| Montmartre     |     4,2 % |     1,5 % |     −64 % |
| S-Merri        |     2,9 % |     0,6 % |     −79 % |

### 8.2 Pistes d'amélioration identifiées

**1. Relaxer le GUARDRAIL pour les entrées UNRESOLVED** : Quand le pipeline n'a pas de candidat et que le LLM propose un acte hors fenêtre, accepter la proposition plutôt que de la rejeter. Le risque de faux positif est faible car l'évaluateur vérifie la présence textuelle.

**2. Élargir la fenêtre pour les corpus petits** : Pour les corpus avec < 100 actes (S-Gondon : 35, Corbeil : ~100), la fenêtre ±WINDOW pourrait couvrir l'intégralité du cartulaire. Le surcoût computationnel est minimal.

**3. Parser les labels hiérarchiques** : Détecter les séparateurs structurels (points suivis d'espace, deux-points, parenthèses qualificatives) pour extraire le nom effectif de la personne ou du lieu.

**4. Intégrer automatiquement les `best_act` fiables** : Les propositions notées 5/5 après correction pourraient être injectées automatiquement dans le CSV résolu, réduisant les erreurs résiduelles de 3 621 à ~1 122.

---

## 9. Conclusions

### Ce qui fonctionne

Le pipeline v8 produit des résultats exploitables sur **57 152 entrées** couvrant **17 cartulaires médiévaux** de natures très variées (35 à 500+ actes, latin pur à mix latin-français, index simples à hiérarchiques).

- **93,5 %** des entrées évaluées reçoivent une note ≥ 4/5 (match correct ou parfait)
- **98,5 %** des entrées obtiennent un acte assigné
- L'algorithme hongrois seul résout **83 %** des cas sans LLM
- Le global search récupère **4 %** d'entrées supplémentaires qui auraient été perdues
- Les corrections LLM (`ASSESS_QA`) améliorent **12 %** des assignations

### Ce qui reste problématique

- **6,4 % d'erreurs** (3 621 entrées), concentrées sur 3 corpus : S-Gondon (31 %), S-Leu (17 %), Corbeil (16 %)
- La **cascade DUPE_RESOLVE** est la cause dominante d'échec, affectant les corpus à forte densité de multi-références
- Le **GUARDRAIL** protège contre les faux positifs mais bloque aussi des propositions LLM correctes pour les entrées UNRESOLVED
- Les **labels hiérarchiques** de certains index (S-Leu) ne sont pas correctement analysés

### Réalité des « erreurs »

Une partie significative des 3 621 erreurs est **structurellement irrescouable** :
- Entrées d'index renvoyant à des notes éditoriales non encodées en TEI
- Renvois croisés éditoriaux (« v. tel nom »)
- Labels composites dont le referent n'apparaît dans aucun texte d'acte

Si l'on exclut les 961 entrées « still NONE » (aucun candidat trouvé nulle part) et qu'on applique les propositions `best_act` fiables, le taux d'erreur réel du pipeline descend sous **2 %**.

### Bilan quantitatif final

| Métrique                           | Valeur                        |
| ---------------------------------- | ----------------------------- |
| Entrées correctes (≥ 4/5)          | **52 919 / 56 593 (93,5 %)**  |
| Entrées correctes après `best_act` | **~55 000 / 56 593 (~97 %)**  |
| Erreurs irréductibles estimées     | **~1 100 / 56 593 (~2 %)**    |
| Temps de traitement moyen          | ~2–4h par corpus (HPC 4×A100) |
