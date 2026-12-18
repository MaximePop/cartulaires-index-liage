# 06 — Conclusions et perspectives

> Dernière mise à jour : avril 2026

---

## Table des matières

1. [Résumé du projet](#1-résumé-du-projet)
2. [Résultats obtenus](#2-résultats-obtenus)
3. [Points forts de l'approche v8](#3-points-forts-de-lapproche-v8)
4. [Difficultés résolues](#4-difficultés-résolues)
5. [Limites identifiées](#5-limites-identifiées)
6. [Comparaison avec les versions précédentes](#6-comparaison-avec-les-versions-précédentes)
7. [Perspectives](#7-perspectives)

---

## 1. Résumé du projet

Ce projet résout un problème de philologie numérique : **rattacher automatiquement les entrées d'un index analytique de chartes médiévales aux actes qu'elles désignent**, alors que les références de l'index pointent vers des **pages** et non vers des **actes**.

Le pipeline se décompose en trois programmes exécutés séquentiellement en **4 stages** :

1. **extract_python.py** (Stage 0) — Extraction : TEI XML → CSV propre + XML préparé (avec `@xml:id`)
2. **resolve.py** (Stage 1) — Résolution heuristique : CSV extrait → CSV résolu
3. **assess.py** (Stage 2) — Évaluation + corrections : CSV résolu → CSV corrigé
4. **extract_python.py** (Stage 3) — Injection : CSV corrigé → XML final (avec `@target`)

Ce pipeline 4-stage — extraction → résolution → évaluation → injection — est automatisé par `run_all_resolutions.sh` (exécution locale) et `hpc/slurm_resolve_vllm.sh` (exécution HPC). Les fichiers intermédiaires sont conservés à chaque étape :
- `*_INDEX_EXTRACTED.csv` — CSV extrait (Stage 0)
- `*_INDEX_PREP.xml` — XML avec `@xml:id` (Stage 0)
- `*_INDEX_RESOLVED_v8.csv` — CSV résolu + évalué (Stages 1+2)
- `*_INDEX_FINAL.xml` — XML final avec `@target` (Stage 3)

### resolve.py (Stage 1)

Le pipeline `resolve.py` (v8) représente une refonte architecturale par rapport à python6 (v6) et python7 (v7). Il remplace le pipeline multi-phases (Phase 0 → scoring per-word → Hungarian → déduplication → vérification) par un **design en passe unique** :

- **Pas de Phase 0** : toutes les entrées sont scorées et assignées globalement.
- **Scoring avancé** : sliding-window expression similarity + keyword-ratio 3 passes (exact → stem → fuzzy) remplace le scoring per-word.
- **LLM pré-assignation** : le LLM re-score les paires ambiguës *avant* le Hungarian (au lieu de corriger *après*).
- **Suppression de proximité** : les candidats sans preuve textuelle ne bénéficient plus du bonus de proximité.
- **Passe unique** : un seul appel au Hungarian, sans déduplication ni vérification post-hoc.

### extract_python.py (Stages 0 et 3)

Le script `extract_python.py` (~1 700 lignes) fournit le pré/post-traitement XML :

- **Stage 0** : parse propre des éléments TEI `<rs>`, `<item>`, `<ref>` avec nettoyage avancé des labels (suppression des numéros de page, conversion variantes, tracking de vedettes). Ajoute des `@xml:id` sur `<rs>` et `<item>`. Produit un CSV extrait que resolve.py consomme via `--csv-in`.
- **Stage 3** : fusionne le CSV résolu (sortie de assess.py) avec le XML via 4 clés de jointure (item_id+ref_index, item_id+ref_corresp, label+page_code, label normalisé+page_code) et injecte les attributs `@target` sur les éléments `<ref>`.

### assess.py (Stage 2)

Le script d'évaluation `assess.py` complète le pipeline avec :

- **Évaluation parallèle** : note 1–5 par LLM pour chaque entrée (N workers configurables), avec retry automatique si NONE (fenêtre élargie).
- **Post-assessment dedup** : 5 passes de déduplication (collisions siblings, doublons citation+mot).
- **Global search** (optionnel, `--global-search`) : tournament sur le texte complet de tous les actes pour les entrées UNRESOLVED/NONE, avec assignation optimale (Hungarian/DP).
- **Réécriture du CSV source** : corrections directes avec `original_matched_act` préservé.

---

## 2. Résultats obtenus

> Les résultats complets sur les 17 corpus sont détaillés dans [08-analyse-resultats.md](08-analyse-resultats.md). Cette section présente les résultats de la v8 sur le corpus de validation Maintenon.

### 2.1 Corpus de Maintenon (corpus de validation v8)

| Métrique                 | v6   | v8      | Δ       |
| ------------------------ | ---- | ------- | ------- |
| Entrées d'index          | 227  | 227     | —       |
| Résolution               | 100% | 100%    | —       |
| Confiance HIGH           | 143  | **145** | +2      |
| Confiance MEDIUM         | 64   | **72**  | +8      |
| Confiance LOW            | 20   | **10**  | **−10** |
| Entrées avec `mot_exact` | 207  | **218** | +11     |

**Observation clé** : la v8 réduit de moitié les entrées LOW (20 → 10) en trouvant 11 nouvelles preuves textuelles grâce au scoring par keyword-ratio et sliding-window. Zéro régression observée sur les 207 entrées qui avaient déjà un `mot_exact` en v6.

### 2.2 Impact de la suppression de proximité

20 entrées affectées par la règle de suppression (passage de `s_prox + s_direct` de ~6.0 à 0.0 quand `mot_exact` est vide) :

| Résultat             | Nombre | Description                                                    |
| -------------------- | ------ | -------------------------------------------------------------- |
| LOW → MEDIUM ou HIGH | 10     | Le scoring sans biais de proximité a trouvé de meilleurs actes |
| Nouveau `mot_exact`  | 11     | Des actes avec preuve textuelle ont été sélectionnés           |
| Régressions          | **0**  | Aucune entrée auparavant correcte n'a été dégradée             |

### 2.3 Distribution de confiance (Maintenon v8)

| Tier           | Nombre | %     | Critères                                              |
| -------------- | ------ | ----- | ----------------------------------------------------- |
| **HIGH**       | 145    | 63.9% | score ≥ 10, `mot_exact`, pas footnote-only, \|Δ\| ≤ 5 |
| **MEDIUM**     | 72     | 31.7% | score ≥ 5, `mot_exact`                                |
| **LOW**        | 10     | 4.4%  | score < 5 ou `mot_exact` vide                         |
| **UNRESOLVED** | 0      | 0%    | Entrées non assignées                                 |

### 2.4 Distribution des `match_method`

| Méthode            | Description                                            |
| ------------------ | ------------------------------------------------------ |
| `GLOBAL_HUNGARIAN` | Assignation par algorithme hongrois (mode heuristique) |
| `LLM_RESCORED`     | Paires re-scorées par le LLM avant le Hungarian        |
| `UNRESOLVED`       | Entrées non assignées (coût > UNRESOLVED_COST)         |

---

## 3. Points forts de l'approche v8

### 3.1 Architecture en passe unique

L'absence de Phase 0 et de passes de déduplication simplifie le flux et élimine les décisions irréversibles. Chaque entrée est traitée en concurrence globale avec toutes les autres, ce qui garantit une assignation optimale.

### 3.2 Sliding-window expression similarity

La comparaison par fenêtre glissante avec trigrammes (6 ratios × texte complet) tolère :
- Les inversions d'ordre (latin « Gasto de Castronovo » ↔ français « Châteauneuf, Gaston de »).
- Les variations de longueur (le label peut être plus court ou plus long que la mention dans l'acte).
- Les erreurs d'OCR mineures (grâce à la similarité Jaccard sur trigrammes).

### 3.3 Keyword-ratio 3 passes

Le scoring en 3 passes (exact → stem → fuzzy@0.40) capture différents niveaux de correspondance :
- **Passe 1 (exact)** : match sous-chaîne fiable.
- **Passe 2 (stem)** : attrape les formes latines fléchies (« Galardonis » → radical « galard »).
- **Passe 3 (fuzzy)** : attrape les erreurs d'OCR et les variantes orthographiques.

### 3.4 LLM pré-assignation

Le LLM intervient au moment optimal — *avant* l'algorithme hongrois — pour enrichir la matrice de coûts plutôt que pour corriger des erreurs *après coup*. La classification en obvious-match / obvious-miss / ambiguous réduit drastiquement le nombre d'appels LLM.

### 3.5 Suppression de proximité

La règle « pas de bonus de proximité sans preuve textuelle » élimine le biais principal de la v6 : un acte sur la bonne page mais sans mention du label obtenait 6.0 points (proximité + direct), dominant un acte éloigné avec une vraie mention à 5.35 points.

### 3.6 Pas de dépendance LLM obligatoire

Le mode heuristique (sans `--llm`) est entièrement déterministe et reproductible. Le LLM est un **accélérateur optionnel** pour les cas ambigus, pas une dépendance critique.

### 3.7 Robustesse linguistique

Héritée de la v6 et renforcée :
- **467 695 équivalences** latin ↔ français (dictionnaire JSON).
- **17 suffixes latins** pour le stemming.
- **Variantes orthographiques** médiévales/OCR (u↔v, i↔j, ae↔é, ct↔t, ph↔f).
- **Équivalences saint/beatus** hardcodées pour les dédicaces d'églises.

### 3.8 Script standalone

`resolve.py` est un fichier unique de ~4 400 lignes. Toutes les fonctions sont internalisées (93 fonctions, 2 classes).

### 3.9 Pipeline d'évaluation et de correction

`assess.py` (~4 800 lignes) fournit un pipeline complet de post-traitement :

- **Évaluation parallèle** (N workers configurables, par défaut 16) avec retry automatique si le LLM ne trouve aucun candidat (fenêtre ×2, budget contexte ×2).
- **Analyse multi-ref pré-évaluation** (`preprocess_multiref_analysis`) : distingue vrais multi-refs / faux doublons avant l'évaluation, produit un dictionnaire `verified_slots` (label, acte) → occurrence_count.
- **Preuves secondaires** : enrichissement post-évaluation avec des mentions alternatives (`alt_mots`, `alt_citations`) extraites du texte de l'acte.
- **Post-assessment dedup avec garde-fous textuels** (5 passes) : les déduplications vérifient les occurrences textuelles réelles avant de supprimer un multi-ref.
- **Détection des faux multi-refs** (`flag_false_multirefs`) : passe post-évaluation comparant le nombre de lignes assignées vs. les mentions réelles.
- **Redistribution des citations** (`redistribute_group_citations`) : distribue les occurrences distinctes entre les lignes siblings (ligne N → occurrence N).
- **Gestion de la fenêtre de contexte** : limites par backend (Gemini 800K / vLLM 350K / ILaaS 80K chars), découpage en chunks avec superposition (6K chars, 1.5K overlap), appels LLM multiples si nécessaire.
- **Global search** (optionnel, `--global-search`) : tournament sur le texte complet de tous les actes pour les entrées UNRESOLVED/NONE, avec assignation optimale (Hungarian/DP) et découpage en batches si le contexte est limité.
- **Réécriture du CSV source** : corrections directes avec `original_matched_act` préservé pour la traçabilité.
- **Support multi-backend** : Gemini (Vertex AI), vLLM (API OpenAI-compatible), et ILaaS.
- **Robustesse JSON** : détection et suppression automatique des clôtures Markdown dans les réponses LLM (`robust_json_load`).

---

## 4. Difficultés résolues

### 4.1 Le fossé linguistique latin-français

**Problème** : L'index est en français moderne, les actes en latin médiéval.

**Solution** : Dictionnaire de 467 695 entrées + stemming latin + variantes orthographiques + sliding-window tolérant les inversions d'ordre.

### 4.2 Les entrées multi-personnes

**Problème** : Un seul `<item>` contient plusieurs personnes séparées par `;` avec des pages différentes.

**Solution** : Découpage par point-virgule avec reconstruction du nom de famille et de la préposition pour chaque sous-entrée. Prise en charge des items composés (style Chartres).

### 4.3 Le chevauchement pages/actes

**Problème** : Une page peut contenir plusieurs actes, et un acte peut s'étendre sur plusieurs pages.

**Solution** : Cartographie bidirectionnelle `page_to_acts` + fenêtre ±30 actes + scoring de proximité exponentielle + extraction d'offsets `<pb>` pour les tranches de page.

### 4.4 Les notes de bas de page éditoriales

**Problème** : L'éditeur moderne mentionne les noms dans ses notes, créant des correspondances parasites.

**Solution** : Extraction du texte hors-notes (`_itertext_skip_notes`), scoring `W_BODY_MATCH`, colonne `in_footnote`, et la suppression de proximité évite de favoriser ces matchs parasites.

### 4.5 Les variantes orthographiques médiévales

**Problème** : Un même nom peut s'écrire de dizaines de façons.

**Solution** : `generate_orthographic_variants()` + sliding-window sur les expressions variantes (jusqu'à 2 variantes évaluées).

### 4.6 Les structures d'index imbriquées

**Problème** : Certains `<item>` contiennent un `<list>` de sous-items hiérarchiques.

**Solution** : `extract_index_entries` détecte la hiérarchie `<item>→<list>→<item>` et préfixe chaque sous-item avec le texte du parent.

### 4.7 Les variantes de noms séparées par point-virgule

**Problème** : Certains labels d'index contiennent plusieurs variantes orthographiques séparées par `;` (ex. `Ballencurtis ; Balencuria ; Ballancourt (Seine-et-Oise)`). Une version initiale de `extract_all_name_forms()` dans resolve ne conservait que la première forme (`.split(';')[0]`), perdant les variantes explicitement listées dans l'index. Cela appauvrissait le keyword-ratio et le sliding-window. De plus, un `split(',')` naïf pouvait couper à l'intérieur des parenthèses.

**Solution** : Port de la version complète de python7 — itération sur **tous** les segments séparés par `;`, parsing par profondeur pour les virgules à l'intérieur des parenthèses, et déduplication via un set `seen`.

### 4.8 La Phase 0 irréversible (v6)

**Problème** : En v6, les entrées assignées en Phase 0 (candidat unique) n'étaient jamais remises en question, même si un meilleur candidat existait hors du pool direct.

**Solution v8** : Suppression complète de la Phase 0. Toutes les entrées passent par le scoring complet + Hungarian, garantissant l'optimalité globale.

### 4.8 Le biais de proximité sans preuve textuelle

**Problème** : Un acte sur la bonne page sans mention du label obtenait un score élevé (6.0) grâce à la proximité et au bonus candidat direct, dominant un acte éloigné avec preuve textuelle.

**Solution v8** : Suppression de `s_prox` et `s_direct` quand `mot_exact` est vide. Impact validé : 10 LOW → MEDIUM/HIGH, 0 régression.

### 4.9 Les ligatures latines médiévales (æ, œ)

**Problème** : Les textes TEI contiennent des ligatures linguistiques `æ` (ex. `Britanniæ`, `Franciæ`, `præcentor`) et `œ`. La normalisation Unicode NFKD ne les décompose pas car ce sont des caractères linguistiques (contrairement aux ligatures typographiques comme `ﬁ → fi`). Résultat : les mots-clés contenant `æ` ou `œ` n'étaient jamais trouvés dans les textes où la forme décomposée `ae`/`oe` était utilisée.

**Impact** : 90 entrées sur 193 « sans hit global » dans Chartres-N-D étaient bloquées par des mots-clés contenant `æ` (`franciæ` : 13 entrées, `præcentor` : 10, `britanniæ` : 2, etc.)

**Solution** : Remplacement explicite `æ→ae` et `œ→oe` dans `_strip_accents_fold()` avant la normalisation NFKD.

### 4.10 L'orthographe médiévale ae/oe vs e

**Problème** : Même après décomposition de `æ→ae`, le mot-clé `praecentor` ne matchait pas `precentor` dans les textes médiévaux, car les scribes simplifiaient souvent `ae→e` et `oe→e`.

**Solution** : Ajout d'un 4ème niveau de matching dans `_keyword_present_in_text()` : si un mot-clé contient `ae` ou `oe`, une variante avec `e` simple est testée (y compris son radical latin).

---

## 5. Limites identifiées

### 5.1 Absence de match textuel

Un pourcentage d'entrées n'a aucune correspondance textuelle détectable. Ces cas sont classés LOW ou UNRESOLVED. La suppression de proximité améliore le classement mais ne peut pas créer de preuve textuelle absente.

### 5.2 Heuristiques de scoring

Les poids (W_EXPR_SIM=12.0, W_KW_RATIO=8.0, etc.) ont été calibrés empiriquement. Ils pourraient nécessiter un ajustement pour des corpus avec des caractéristiques très différentes. La pondération IDF (optionnelle) atténue partiellement ce problème.

### 5.3 Matchs en notes uniquement

Les résolutions dont le `mot_exact` n'apparaît que dans les notes éditoriales sont probablement correctes mais restent indirectes. La colonne `in_footnote` permet l'identification pour révision manuelle.

### 5.4 Performances sur textes longs

Le sliding-window a une complexité proportionnelle à `text_length × n_ratios`. Pour les textes longs (> 600 mots), le pas est doublé, ce qui peut rater certaines fenêtres. L'impact est minime en pratique mais pourrait affecter des corpus avec des actes très longs.

### 5.5 Entrées irrescouables

Certaines entrées d'index n'ont simplement aucune mention textuelle identifiable dans aucun acte (ex. « Gas (Hémeri et Renaud de) »). Le rescue global ne peut pas trouver de candidat si les mots-clés ne figurent dans aucun texte. Ces cas restent classés LOW ou UNRESOLVED et nécessitent une vérification manuelle.

---

## 6. Comparaison avec les versions précédentes

| Aspect                     | python1–5                 | python6 (v6)                       | python7 (v7)                 | resolve (v8)                       |
| -------------------------- | ------------------------- | ---------------------------------- | ---------------------------- | ---------------------------------- |
| Architecture               | Scripts chaînés + LLM     | Standalone, multi-phases           | Standalone, multi-phases     | **Standalone, passe unique**       |
| Phase 0                    | —                         | Oui (irréversible)                 | Oui (améliorée)              | **Non**                            |
| Scoring                    | Per-word basique          | Per-word multi-critères (10 comp.) | Per-word multi-critères      | **Sliding-window + keyword-ratio** |
| LLM                        | Obligatoire               | Optionnel (post-assignation)       | Optionnel (post-assignation) | **Optionnel (pré-assignation)**    |
| Hungarian                  | Non                       | Oui + déduplication                | Oui + déduplication          | **Oui, passe unique**              |
| Suppression proximité      | Non                       | Non                                | Non                          | **Oui** (si `mot_exact` vide)      |
| Latin                      | Dictionnaire rudimentaire | 467 695 entrées JSON               | 467 695 entrées JSON         | 467 695 entrées JSON               |
| Variantes                  | Aucune/basiques           | Systématiques (u↔v, i↔j, etc.)     | Systématiques                | Systématiques + sliding-window     |
| Notes de bas de page       | Non traitées              | Détectées et signalées             | Détectées et signalées       | Détectées + suppression proximité  |
| Confiance                  | Non                       | HIGH/MEDIUM/LOW                    | HIGH/MEDIUM/LOW              | HIGH/MEDIUM/LOW/UNRESOLVED         |
| Vérification post-hongrois | Non                       | Oui (P5)                           | Oui                          | **Non nécessaire** (passe unique)  |
| Reproductibilité           | Non (LLM)                 | Oui (mode heuristique)             | Oui                          | Oui                                |
| Score max théorique        | Variable                  | ~24.5                              | ~24.5                        | **23.5**                           |

---

## 7. Perspectives

### 7.1 Court terme

- **~~Évaluation exhaustive~~** : ✅ Réalisé (avril 2026). Les 17 corpus avec index ont été traités intégralement. Résultats : 93,5 % de matches corrects (≥ 4/5), 98,5 % de taux d'appariement. Voir [08-analyse-resultats.md](08-analyse-resultats.md) pour l'analyse détaillée.
- **Relaxer le GUARDRAIL** : pour les entrées UNRESOLVED, accepter les propositions LLM hors fenêtre. Impact estimé : −69 % d'erreurs 1/5 (de 3 621 à ~1 122).
- **Calibration des poids** : utiliser `--debug-scoring` pour analyser les composantes de score des cas limites et ajuster si nécessaire.
- **Amélioration du global search** : explorer le relâchement du critère « tous les mots-clés doivent être présents » (N-1 matching) pour les entrées multi-mots, en pesant le risque de confusion entre personnes homonymes.

### 7.2 Moyen terme

- **Apprentissage des poids** : utiliser les résultats d'évaluation comme données d'entraînement pour optimiser les 7 poids de scoring (recherche en grille ou régression).
- **Enrichissement du dictionnaire** : ajouter des entrées spécifiques aux corpus (noms propres latins locaux, formes dialectales).
- **Embeddings sémantiques** : compléter le scoring trigramme par des embeddings de tokens (sentence-transformers) pour les cas sans correspondance lexicale.

### 7.3 Long terme

- **Déploiement HPC** : les scripts SLURM (`hpc/`) permettent l'exécution sur cluster A100 avec vLLM (tensor parallelism 4×GPU) ou Ollama pour les corpus très grands. Le support du backend vLLM dans assess.py étend cette capacité à l'évaluation.
- **Généralisation** : adapter le pipeline à d'autres types de documents médiévaux (registres paroissiaux, comptes, actes notariés).
- **Interface utilisateur** : développer une interface web pour la révision manuelle des résolutions LOW/UNRESOLVED, avec suggestion du score et du match.
- **Publication** : documenter la méthode dans un article de recherche en humanités numériques.

---

## Synthèse

Le pipeline `resolve.py` + `assess.py` + `extract_python.py` représente une évolution majeure de l'approche de résolution d'index de chartes médiévales :

- **extract_python.py** (Stages 0+3) : extraction TEI propre des éléments `<rs>`, `<item>`, `<ref>` avec ajout de `@xml:id`, production d'un CSV normalisé (Stage 0), et ré-injection des résultats de résolution sous forme d'attributs `@target` dans le XML final (Stage 3). Compatible avec les colonnes de resolve.py et assess.py via 4 clés de jointure.
- **resolve.py** (Stage 1) : passage d'une architecture multi-phases (v6/v7) à une passe unique avec scoring avancé (sliding-window + keyword-ratio IDF-pondéré) et LLM pré-assignation, éliminant les décisions irréversibles et les biais de proximité. WINDOW=30, UNRESOLVED_COST=1.0, proximité partielle (×0.5) pour les candidats directs sans preuve textuelle.
- **assess.py** (Stage 2) : pipeline d'évaluation + correction (N workers parallèles → global search optionnel) avec support de 3 backends LLM (Gemini/Vertex AI, vLLM, ILaaS), analyse multi-ref pré-évaluation (`preprocess_multiref_analysis` → `verified_slots`), preuves secondaires (`collect_secondary_evidence`), 5 passes de déduplication avec garde-fous textuels, détection des faux multi-refs (`flag_false_multirefs`), redistribution des citations entre siblings (`redistribute_group_citations`), gestion de la fenêtre de contexte LLM par backend (800K/350K/80K chars) avec découpage en chunks (6K + 1.5K overlap), tournament global avec assignation optimale (Hungarian/DP), et réécriture en place du CSV avec `original_matched_act` préservé.

Le pipeline 4-stage complet (extraction → résolution → évaluation → injection) est automatisé par `run_all_resolutions.sh` (local, 24 corpus) et `hpc/slurm_resolve_vllm.sh` (HPC SLURM). Les fichiers intermédiaires sont conservés à chaque étape pour faciliter le débogage et la ré-exécution partielle (`--no-extract`, `--inject-only`, `--test-only`).

Les gains clés sur le corpus de validation (Maintenon) :

| Métrique                 | v6 → v8       | Impact                                             |
| ------------------------ | ------------- | -------------------------------------------------- |
| Entrées LOW              | 20 → **10**   | −50% d'entrées à faible confiance                  |
| Entrées avec `mot_exact` | 207 → **218** | +5.3% de preuves textuelles                        |
| Régressions              | **0**         | Aucune entrée auparavant correcte n'a été dégradée |
| Confiance HIGH+MEDIUM    | 207 → **217** | +4.8% d'entrées à confiance ≥ MEDIUM               |

La règle de suppression de proximité — simple à mettre en œuvre — produit l'essentiel de l'amélioration : elle réoriente le Hungarian vers des actes avec preuve textuelle au lieu d'actes proches mais non pertinents.

Le script batch `run_all_resolutions.sh` et le pipeline 4-stage fournissent un cadre complet pour la validation à grande échelle. Les scripts HPC (`hpc/`) avec support vLLM (tensor parallelism 4×A100) étendent la capacité de traitement aux modèles LLM lourds (70B+) sur GPU.
