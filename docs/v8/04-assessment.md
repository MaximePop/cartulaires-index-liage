# Évaluation de la qualité — assess.py

## 1. Objectif

`assess.py` est le **Stage 2** du pipeline de résolution. Il utilise un LLM pour :
1. **Évaluer** chaque assignation (note 1–5) en parallèle (N workers configurables).
2. **Dédupliquer** les résultats (5 passes — collisions siblings, doublons citation+mot, word-overlap).
3. **Compter les occurrences** d'entités via LLM full-text chunké + fenêtre ±3 actes (`MentionCache`).
4. **Distinguer `FALSE_REF` / `UNRESOLVED`** : FALSE_REF = pas assez de slots dans la fenêtre ; UNRESOLVED = à réassigner.
5. **Rechercher globalement** (optionnel, `--global-search`) un meilleur acte pour les entrées UNRESOLVED/NONE.
6. **Réécrire** le CSV source avec les corrections (`original_matched_act` préservé).

Le script recharge le XML TEI et construit sa propre vue des actes. Il traite les CSV produits par `resolve.py`.

> **Changements v2 (2026-04-03)** : intégration de la logique de déduplication par word-overlap (`_citations_near_identical`), du comptage LLM full-text (`_llm_count_occurrences_fulltext`), de la classe `MentionCache` thread-safe, du tag `FALSE_REF` distinct de `UNRESOLVED`, de `analyze_slots()` wrapper unifié, et de `CONF_RANK`/`METHOD_RANK` module-level.
>
> **Changements v2.1 (2026-04-04)** : variantes morphologiques latines automatiques (`_latin_morpho_variants`) pour les déclinaisons de noms de lieux et personnes (1re/2e/3e déclinaison) — injectées dans `_parse_label_keywords`, `_label_variants` et le prompt LLM ; suppression du double `extract_focused_context` dans `prompt_global_batch` (le contexte est déjà extrait par `_run_batch`) ; stem de recherche allongé à 5 caractères pour les mots ≥ 6 chars.
>
> **Changements v2.2 (2026-04-04)** :
>
> **A. Pré-filtre co-occurrence** (`_prefilter_acts_cooccurrence`) : avant le tournoi global, les actes sont filtrés par co-occurrence de « familles de mots » (mot-clé + variantes morphologiques). Les familles sont classées « discriminantes » (< 25 % des actes) ou « génériques » (≥ 25 %). Pour les labels multi-mots, seuls les actes contenant ≥ 2 familles discriminantes sont retenus. Réduction moyenne de 67 % des batches LLM.
>
> **B. Mots-clés génériques latins** : intégré dans le pré-filtre A via la classification générique/discriminant (seuil `_COOCCURRENCE_GENERIC_RATIO = 0.25`). Les mots très courants (Sanctus, Villa, etc.) sont automatiquement classés « génériques » et n'entrent pas dans le critère de co-occurrence.
>
> **C. Extension de `_latin_morpho_variants`** : ajout de 5 familles de règles : terminaisons en -æ (Stampæ → Stampas, Stampis), ethniques -ii → -iensis (Lexovii → Lexoviensis), pluriels 3e déclinaison -es → -um/-ibus (Turones → Turonum), alternance scribale -n/-m (Houdan → Houdam), et génitif -ii pour les stems en -ia (Sodobria → Sodobrii).
>
> **D. Longueur minimale des mots-clés** : `_parse_label_keywords` exige désormais ≥ 4 caractères ; les mots de 3 lettres ne sont conservés qu'en fallback (quand aucun mot ≥ 4 n'existe).
>
> **E. Harmonisation et amélioration des 4 prompts LLM** :
> - `prompt_global_batch` : ajout section MÉTHODE (recherche par radical), exemples concrets de déclinaisons (Alnetum/Alneto, Stampæ/Stampis, Rothomagus/Rothomagi), échelle de qualité recalibrée (quality=4 = « forme déclinée, variante orthographique »), règle plancher « toute déclinaison latine directe ≥ quality=4 », suppression de « (sois STRICT) ».
> - `prompt_assess_combined` : mêmes ajouts (MÉTHODE, exemples, échelle recalibrée, règle plancher, adjectifs dérivés).
> - `prompt_assess_unresolved` : ajout des sections MÉTHODE, CONVENTIONS (entièrement absente avant), CITATION, échelle recalibrée, règle plancher. C'était le prompt le plus déficient.
> - `prompt_count_occurrences` : accents rétablis, ajout d'une section CONVENTIONS abrégée (déclinaisons, adjectifs dérivés, abréviations).
>
> **F. `full_text_mode` pour `prompt_assess_unresolved`** : les 3 sites d'appel (UNRESOLVED normal, fallback après delta, finale du global search) passent désormais `full_text_mode=True` avec batching via `_budget_acts_for_prompt`. Le LLM reçoit le texte intégral des actes (découpé en batches si le volume dépasse le budget context), au lieu d'extraits tronqués par `extract_focused_context`.

## 2. Interface en ligne de commande

Construite par `build_cli()` (~L3492).

| Flag                          | Type  | Défaut                      | Requis  | Description                                                  |
| ----------------------------- | ----- | --------------------------- | ------- | ------------------------------------------------------------ |
| `--xml`                       | str   | —                           | **Oui** | Fichier XML TEI contenant les actes                          |
| `--xml-extra`                 | str*  | `[]`                        | Non     | Fichiers XML supplémentaires (actes sans index)              |
| `--csv`                       | str   | —                           | **Oui** | CSV de résolution à évaluer                                  |
| `--n`                         | int   | `30`                        | Non     | Nombre de lignes à échantillonner (0 = toutes)               |
| `--window`                    | int   | `2`                         | Non     | Fenêtre ±N actes autour de `matched_act` comme candidats     |
| `--out`                       | str   | `<csv_stem>_assessment.txt` | Non     | Fichier de rapport textuel                                   |
| `--out-csv`                   | str   | `None`                      | Non     | CSV d'assessment séparé (legacy)                             |
| `--seed`                      | int   | `None`                      | Non     | Seed aléatoire pour la reproductibilité                      |
| `--backend`                   | choix | `"gemini"`                  | Non     | Backend LLM : `gemini`, `vllm` ou `ilaas`                    |
| `--model`                     | str   | `None`                      | Non     | Nom du modèle LLM (override)                                 |
| `--vllm-url`                  | str   | `None`                      | Non     | URL de base vLLM (API OpenAI-compatible)                     |
| `--ilaas-key`                 | str   | `None`                      | Non     | Clé API ILaaS (sinon : var env `ILAAS_API_KEY`)              |
| `--ilaas-url`                 | str   | `https://llm.ilaas.fr/v1`   | Non     | URL de base ILaaS                                            |
| `--confidence`                | str   | `""`                        | Non     | Filtrer par confiance (ex. `LOW,UNRESOLVED`)                 |
| `--workers`                   | int   | `16`                        | Non     | Nombre de workers parallèles                                 |
| `--min-score`                 | int   | `0`                         | Non     | Écrire uniquement les matches avec `best_quality >= N`       |
| `--global-search`             | flag  | `False`                     | Non     | Lancer un tournament global pour les entrées UNRESOLVED/NONE |
| `--global-search-min-quality` | int   | `4`                         | Non     | Qualité minimum pour garder une suggestion du global search  |
| `--vertex-project`            | str   | `"cartulaire"`              | Non     | ID de projet GCP pour Vertex AI                              |
| `--vertex-location`           | str   | `"global"`                  | Non     | Location Vertex AI                                           |

### Exemples d'utilisation

```bash
# Échantillon de 30 lignes (défaut)
python assess.py --xml Maintenon.xml --csv Maintenon_RESOLVED_v8.csv

# Toutes les lignes + global search (mode complet)
python assess.py --xml Maintenon.xml --csv Maintenon_RESOLVED_v8.csv \
    --n 0 --global-search

# Backend vLLM (serveur OpenAI-compatible)
python assess.py --xml Maintenon.xml --csv Maintenon_RESOLVED_v8.csv \
    --backend vllm --vllm-url http://localhost:8000

# Filtrer uniquement les entrées LOW/UNRESOLVED
python assess.py --xml Maintenon.xml --csv Maintenon_RESOLVED_v8.csv \
    --confidence LOW,UNRESOLVED --n 0

# Multi-XML (NDP tome 4 + tomes 1-3)
python assess.py --xml Cartulaire_NDP_4.xml --csv NDP4_RESOLVED_v8.csv \
    --xml-extra Cartulaire_NDP_1.xml Cartulaire_NDP_2.xml Cartulaire_NDP_3.xml \
    --n 0 --global-search
```

## 3. Configuration LLM

### Backends supportés

| Backend    | Modèle par défaut                   | URL par défaut            | Timeout |
| ---------- | ----------------------------------- | ------------------------- | ------- |
| **gemini** | `gemini-2.0-flash`                  | API Google (Vertex AI)    | —       |
| **vllm**   | `Qwen/Qwen2.5-72B-Instruct`         | `http://localhost:8000`   | 300 s   |
| **ilaas**  | `meta-llama/Llama-3.3-70B-Instruct` | `https://llm.ilaas.fr/v1` | 300 s   |

### Constantes LLM

| Constante                | Valeur | Description                    |
| ------------------------ | ------ | ------------------------------ |
| `DEFAULT_GEMINI_WORKERS` | `16`   | Workers parallèles par défaut  |
| `BASE_SLEEP_SEC`         | `1.2`  | Pause de base entre appels API |
| `MAX_RETRIES_429`        | `10`   | Retries max sur rate-limit     |

Le script supporte **multi-client Gemini** (Vertex AI) : N workers avec chacun son client, répartis en parallèle.

### Robustesse du parsing JSON (`robust_json_load`)

Les réponses LLM (en particulier des modèles open-source via vLLM) sont parfois encapsulées dans des clôtures Markdown (` ```json ... ``` `). La fonction `robust_json_load()` (~L234) détecte et supprime automatiquement ces clôtures avant le parsing JSON, via `re.sub(r"^```(?:json)?\s*", "", s)` et `re.sub(r"\s*```$", "", s)`.

## 4. Constantes et seuils

### Contexte et évaluation

| Constante             | Valeur | Description                                 |
| --------------------- | ------ | ------------------------------------------- |
| `MAX_ACT_CHARS`       | `4000` | Budget max de texte par acte dans le prompt |
| `SHORT_ACT_THRESHOLD` | `2000` | En-dessous → texte complet envoyé au LLM    |

### Gestion de la fenêtre de contexte LLM

Les backends LLM ont des fenêtres de contexte différentes. Le script adapte automatiquement la quantité de texte envoyée au LLM en fonction du backend choisi.

| Constante                  | Valeur    | Description                                              |
| -------------------------- | --------- | -------------------------------------------------------- |
| `CONTEXT_LIMITS["gemini"]` | `800 000` | Budget contexte Gemini (~230K tokens)                    |
| `CONTEXT_LIMITS["vllm"]`   | `350 000` | Budget contexte vLLM (~100K tokens)                      |
| `CONTEXT_LIMITS["ilaas"]`  | `80 000`  | Budget contexte ILaaS (~23K tokens)                      |
| `PROMPT_TEMPLATE_OVERHEAD` | `3 000`   | Réserve pour instructions/schéma JSON dans chaque prompt |
| `FULL_TEXT_CHUNK_SIZE`     | `6 000`   | Taille par chunk lors du découpage des actes longs       |
| `FULL_TEXT_CHUNK_OVERLAP`  | `1 500`   | Superposition entre chunks consécutifs                   |
| `SLOT_WINDOW`              | `3`       | Fenêtre ±N actes pour le comptage de slots multi-ref     |

Trois fonctions gèrent le budget de contexte :

- **`_get_context_budget()`** (~L506) — Retourne le nombre maximal de caractères disponibles pour le contenu des actes dans un seul appel LLM : `CONTEXT_LIMITS[backend] − PROMPT_TEMPLATE_OVERHEAD`.
- **`_chunk_act_text(text, chunk_size, overlap)`** (~L511) — Découpe un texte d'acte long en morceaux de `FULL_TEXT_CHUNK_SIZE` caractères avec `FULL_TEXT_CHUNK_OVERLAP` de chevauchement. Retourne un seul chunk si le texte tient en entier.
- **`_budget_acts_for_prompt(candidate_acts, item_label, full_text_mode)`** (~L536) — Répartit les actes candidats en lots (batches) qui tiennent dans la fenêtre de contexte du backend. Retourne `(batches, needed_chunking)`. Utilisée en Phase 2 (global search full-text) pour émettre plusieurs appels LLM si nécessaire.

Lorsque le texte complet d'un acte dépasse le budget, le système émet **plusieurs appels LLM** (un par batch) et conserve le meilleur résultat par qualité.

### Retry automatique

| Constante                  | Valeur | Description                                       |
| -------------------------- | ------ | ------------------------------------------------- |
| `RETRY_WINDOW_MULTIPLIER`  | `2`    | Facteur d'élargissement de fenêtre sur retry NONE |
| `RETRY_MAX_ACTS`           | `12`   | Max actes inclus lors d'un retry                  |
| `RETRY_CURRENT_ACT_BUDGET` | `8000` | Budget texte pour l'acte courant lors du retry    |

### Global search

| Constante                      | Valeur | Description                                          |
| ------------------------------ | ------ | ---------------------------------------------------- |
| `GLOBAL_SEARCH_PER_ACT_BUDGET` | `1500` | Chars par acte dans le scan global (extract_focused) |
| `GLOBAL_SEARCH_BATCH_SIZE`     | `15`   | Actes par batch LLM (Pass 1 du tournoi)              |
| `GLOBAL_SEARCH_MIN_QUALITY`    | `4`    | Note LLM minimale pour garder suggestion             |

## 5. Flux principal (`main`)

Le flux `main()` (~L4501) orchestre le pipeline en 13 étapes :

```
 1.  Parse CLI + configure backend LLM
      │
 2.  Load XML acts (+ merge --xml-extra)
      │
 3.  Load CSV → DataFrame
      │   └─ cleanup_csv_dupes (nettoyage doublons cross-run)
      │   └─ Filtre optionnel --confidence
      │
 4.  Échantillonner (--n lignes) ou tout prendre (--n 0)
      │   └─ preprocess_python7_dupes
      │
 4b. ═══ ANALYSE MULTI-REF v2 (pré-évaluation) ═══
      │   → MentionCache créé (partagé pré- et post-)
      │   → analyze_slots(df, acts, window=3, mention_cache=mc)
      │     └─ preprocess_multiref_analysis(df, acts, window, mc)
      │   → Comptage LLM full-text chunké + fenêtre ±3 actes
      │   → FALSE_REF si rows > slots fenêtre
      │   → UNRESOLVED si 0 mention dans acte + fenêtre
      │   → Retourne verified_slots + MentionCache peuplé
      │
 5.  Multi-reference sibling lookup (label → acts)
      │
 6.  ═══ ÉVALUATION PARALLÈLE ═══
      │   split_df_multiref_safe → N chunks
      │   N threads → _worker_assess_chunk()
      │     → label_act_slots + live_assigned_count
      │     → assess_one_entry() pour chaque ligne
      │     → enrich_result_with_secondary_evidence()
      │     → retry auto si NONE (fenêtre ×2)
      │
 7.  ═══ POST-ASSESSMENT DEDUP (avec garde-fous textuels) ═══
      │   → dedup_best_act_collisions(results, acts)
      │       3 garde-fous : occurrence_count, citations distinctes,
      │       mentions textuelles
      │   → dedup_same_citation_same_mot(results, acts)
      │       Groupage par mot_norm + garde-fou textuel
      │
 7b. ═══ DÉTECTION FALSE_REF (post-assessment, réutilise MentionCache) ═══
      │   → analyze_slots(df, acts, results=results, mention_cache=mc)
      │     └─ flag_false_multirefs(results, acts, csv, window=3, mc)
      │   → Comptage LLM + fenêtre ±3 (cache hit si déjà calculé)
      │   → FALSE_REF si refs > slots (distinct de UNRESOLVED)
      │   → Injecte llm_occurrences dans results pour redistribution
      │
 7c. ═══ REDISTRIBUTION DES CITATIONS ═══
      │   → redistribute_group_citations(results, acts)
      │   → Distribue les occurrences distinctes entre siblings
      │   → Ligne N reçoit l'occurrence N (mot_exact + citation)
      │
 8.  ═══ GLOBAL SEARCH (optionnel) ═══
      │   (uniquement si --global-search)
      │   → run_global_search()
      │   → Tournament sur texte complet
      │   → Assignation optimale (Hungarian/DP)
      │   → Découpage en batches si contexte limité
      │
 9.  Réécriture du CSV source
      │   → merge_results_into_source_csv(results, csv, acts)
      │   → original_matched_act préservé
      │   → Génération rapport + écriture
```

## 6. Évaluation (`assess_one_entry`)

### 6.1 Évaluation initiale

Pour chaque ligne du CSV :

1. **Collecte des actes candidats** : l'acte assigné (`matched_act`) + les actes dans la fenêtre ±`window` + les actes candidats originaux du pipeline, cap à 8 actes.
2. **Détection multi-référence** : si d'autres lignes du CSV ont le même `item_label`, les actes déjà assignés à ces lignes sont signalés au LLM comme « siblings ».
3. **Construction du prompt** : `prompt_assess_combined()` construit un prompt bilingue (français) demandant au LLM de :
   - Noter l'assignation actuelle sur une échelle **1–5**.
   - Identifier le **meilleur acte** parmi les candidats.
   - Fournir `mot_exact`, `citation_preuve`, et `raison`.
4. **Annotation de pages** : les textes d'actes sont annotés avec des marqueurs de page (`«p.67»`) pour que le LLM puisse vérifier la cohérence de page.
5. **Envoi au LLM** : le prompt est envoyé au LLM choisi.
6. **Recalcul page_correct côté serveur** : la page de mention est déduite des offsets `<pb>` et comparée (±1 tolérance) au `page_code` de référence.

### 6.2 Retry automatique

Si le LLM répond `best_act = "NONE"` (aucun acte candidat ne contient le nom indexé), un retry est immédiatement tenté :

- **Fenêtre élargie** : `window × RETRY_WINDOW_MULTIPLIER` (par défaut ×2).
- **Plus d'actes** : jusqu'à `RETRY_MAX_ACTS` = 12 actes.
- **Plus de contexte** : `RETRY_CURRENT_ACT_BUDGET` = 8000 caractères pour l'acte courant.
- Le résultat du retry **remplace** le résultat initial.

### 6.3 Détection des faux négatifs siblings

Après l'évaluation (et éventuel retry), si le LLM propose un meilleur acte qui est **déjà assigné à une autre ligne du même label** (sibling), c'est un faux négatif. L'entrée est marquée `sibling_covered = True` et `current_is_best` est forcé à `True`.

### 6.4 Échelle de qualité

| Score | Signification                                         |
| ----- | ----------------------------------------------------- |
| 5     | Match parfait — l'acte mentionne clairement l'entrée  |
| 4     | Bon match — référence plausible avec preuve textuelle |
| 3     | Match acceptable mais pas idéal                       |
| 2     | Match douteux — peu de preuves textuelles             |
| 1     | Mauvais match — aucune relation avec l'entrée         |

### 6.5 Parallélisme

L'évaluation utilise N threads lancés par `main()`. Chaque thread reçoit un chunk du DataFrame (réparti de façon safe vis-à-vis des multi-références, via `split_df_multiref_safe()`). La concurrence des appels LLM est contrôlée par `API_SEM` (BoundedSemaphore).

## 6b. Preuves secondaires (`secondary evidence`)

Après l'évaluation LLM de chaque entrée, le script enrichit le résultat avec des **preuves secondaires** extraites du texte de l'acte assigné. Cela fournit des éléments de vérification additionnels pour l'évaluation humaine.

### Fonctions (~L669–958)

| Fonction                                                                                     | Description                                                                                                               |
| -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `_normalize_for_match(s)`                                                                    | Normalisation accent-fold + lowercase pour la comparaison                                                                 |
| `_label_forms_for_secondary_evidence(item_label)`                                            | Construit jusqu'à 40 formes plausibles du label (variantes, abréviations type « G. Accart »)                              |
| `collect_secondary_evidence(item_label, act_text, primary_citation, primary_mot, max_items)` | Recherche des mentions distinctes du label dans l'acte, hors citation/mot principal. Retourne `(alt_mots, alt_citations)` |
| `enrich_result_with_secondary_evidence(result, acts)`                                        | Peuple les champs `alt_mots` et `alt_citations` du résultat depuis l'acte effectif                                        |

Ces preuves sont appelées **après chaque évaluation** dans `_worker_assess_chunk()` et sont accessibles dans le rapport et le CSV.

## 6c. Variantes morphologiques latines et extraction de contexte

### `_latin_morpho_variants(word)` (v2.1)

Génère automatiquement les formes déclinées latines courantes d'un mot, permettant le matching dans les actes même quand la forme dans le texte diffère du nominatif de l'index.

| Terminaison source   | Déclinaison       | Variantes générées              | Exemple                            |
| -------------------- | ----------------- | ------------------------------- | ---------------------------------- |
| `-ia`                | 1re (lieux fém.)  | -ie, -iae, -iam, -ias, -iis     | Anagnia → **Anagnie**, Anagniae, … |
| `-a`                 | 1re (fém.)        | -e, -ae, -am, -as, -is          | Carnota → Carnote, Carnotae, …     |
| `-us`                | 2e (masc.)        | -o, -i, -um, -e                 | Albertus → **Alberto**, Alberti, … |
| `-um`                | 2e (neutre)       | -o, -i, -a, -is                 | Carnotum → Carnoto, Carnoti, …     |
| `-ensis`             | 3e (adj.)         | -ensi, -ensem, -enses, -ensibus | Carnotensis → Carnotensi, …        |
| `-æ` (v2.2)          | 1re (variante)    | -as, -is, -am, -arum            | Stampæ → **Stampas**, Stampis, …   |
| `-ii` (v2.2)         | ethnique          | -iensis, -iensem, -iensi        | Lexovii → **Lexoviensis**, …       |
| `-es` (v2.2)         | 3e pluriel        | -um, -ibus                      | Turones → **Turonum**, Turonibus   |
| `-n/-m` (v2.2)       | alternance scrib. | -m ↔ -n                         | Houdan → **Houdam**                |
| `-ia` → `-ii` (v2.2) | génitif           | -ii                             | Sodobria → **Sodobrii**            |

### Intégration dans le pipeline

Les variantes morphologiques sont injectées à **trois niveaux** :

1. **`_parse_label_keywords(item_label)`** — Les variantes sont ajoutées aux mots-clés de recherche (max 20). `extract_focused_context` les utilise pour le matching direct dans le texte des actes, ce qui évite de tomber dans le fallback par stem.

2. **`_label_variants(item_label)`** — Pour les labels sans séparateur `;`, génère les variantes morphologiques au lieu de retourner une liste vide. Elles apparaissent dans le bloc « VARIANTES POSSIBLES » du prompt LLM, guidant explicitement le modèle.

3. **`extract_focused_context`** — Le stem de recherche (fallback quand aucun mot-clé ne matche directement) utilise **5 caractères** pour les mots ≥ 6 chars (au lieu de 4). Exemple : `"anagn"` au lieu de `"anag"` → plus discriminant, moins de faux positifs.

### `prompt_global_batch` — suppression du double filtrage (v2.1)

Avant v2.1, `_run_batch` appelait `extract_focused_context(text, label, 1500 chars)` puis `prompt_global_batch` re-filtrait le résultat avec `extract_focused_context(ctx, label, 800 chars)`. Le contexte visible par le LLM était réduit à 800 chars/acte au lieu de 1500. Désormais, `prompt_global_batch` utilise directement le texte pré-extrait par `_run_batch` sans re-filtrage.

## 6d. Architecture de déduplication et détection FALSE_REF

### Ranking unifié module-level

Les dictionnaires `CONF_RANK` et `METHOD_RANK` sont définis **une seule fois** au niveau module (plus de copies inline dans `preprocess_resolve_dupes`, `cleanup_csv_dupes`, `preprocess_multiref_analysis`). La fonction `row_priority(row, conf_rank, method_rank)` fournit un tuple de scoring unifié `(exploitable, cand_match, conf, meth, cit_len)` utilisé par tous les algorithmes de déduplication.

| Clé CONF_RANK          | Valeur | Clé METHOD_RANK          | Valeur |
| ---------------------- | ------ | ------------------------ | ------ |
| `HIGH`                 | 5      | `GLOBAL_HUNGARIAN`       | 5      |
| `RESOLVED_QA`          | 4      | `PHASE0_UNIQUE_ACT`      | 4      |
| `RESOLVED_GLOBAL`      | 4      | `ASSESS_QA`              | 3      |
| `MEDIUM`, `ASSESS_QA`  | 3      | `MANUAL_FIX`             | 2      |
| `LOW`                  | 2      | `ASSESS_QA_NO_MATCH`     | 1      |
| `UNRESOLVED`           | 1      | `DUPE_RESOLVE/PYTHON7/…` | 0      |
| `FALSE_REF/MULTIREF/…` | 0      | `FALSE_REF/MULTIREF/…`   | 0      |

### `MentionCache` (thread-safe)

Classe centralisée pour le cache des comptages d'occurrences LLM. Clé : `(label, act_id)` → `list[dict]` d'occurrences. Partagée entre `preprocess_multiref_analysis` (pré-assessment) et `flag_false_multirefs` (post-assessment) via `analyze_slots()`, évitant les double appels LLM.

Interface :
- `get_cached(label, act_id)` → résultat ou `None`
- `get_or_compute(label, act_id, act_text)` → résultat (calcul lazy + cache)

### `_citations_near_identical(c1, c2, threshold=0.85)`

Comparaison par **word-overlap ratio** (Jaccard-like) au lieu de la simple comparaison préfixe/substring. Deux citations sont quasi-identiques si :
- Elles sont identiques (après accent-fold + nettoyage)
- L'une contient l'autre (substring)
- Le ratio `|intersection| / |min_set|` ≥ 0.85

Utilisée dans `_same_act_group_split()` pour distinguer citations vraiment distinctes (multi-ref) vs. citations quasi-identiques (dupe déguisée).

### `_same_act_group_split()` (merged)

Logique fusionnée pipeline (page_pbN) + v2 (word-overlap) avec 5 priorités :

1. **Citations exploitables toutes distinctes** (word-overlap < 0.85) → multi-ref légitime, garder tout.
2. **Citations quasi-identiques** → vraie dupe, scoring.
3. **Une seule citation exploitable** → insuffisant pour prouver multi-ref → scoring.
4. **Aucune citation exploitable + pages distinctes** (`page_pbN`) → bénéfice du doute, garder tout.
5. **Sinon** → dupe, garder le meilleur par `row_priority()`.

### Comptage LLM full-text

| Fonction                                                 | Description                                                           |
| -------------------------------------------------------- | --------------------------------------------------------------------- |
| `_chunk_act_text(text, chunk_size, overlap)`             | Découpe un acte long en chunks de 6000 chars avec 1500 d'overlap      |
| `prompt_count_occurrences(label, act_id, chunk)`         | Prompt LLM : lister toutes les occurrences d'une entité dans un chunk |
| `_llm_count_occurrences_fulltext(label, act_id, text)`   | Appelle le LLM sur chaque chunk, déduplique par citation normalisée   |
| `_get_window_act_ids(act_id, acts, window)`              | Retourne les IDs d'actes dans ±window (trié)                          |
| `_count_mentions_in_window(label, act_id, acts, window)` | Somme des mentions heuristiques dans la fenêtre ±window               |

### `preprocess_multiref_analysis(df, acts, window, mention_cache)` — v2

Avant l'évaluation parallèle, analyse les groupes multi-refs par label :

1. Si toutes les rows sont sur des actes distincts → légitime, skip.
2. Comptage LLM full-text sur chaque acte revendiqué + actes de la fenêtre ±`SLOT_WINDOW`.
3. **Si rows ≤ slots_fenêtre** → légitime, rien n'est libéré.
4. **Si rows > slots_fenêtre** → excédent marqué `FALSE_REF` (confidence + match_method).
5. Parmi les rows gardées, celles dont l'acte direct + fenêtre n'a aucune mention → `UNRESOLVED` / `MULTIREF_NO_MENTION`.

Retourne `(df_modifié, verified_slots)`. Le `MentionCache` est peuplé pour réutilisation post-assessment.

### `_count_label_mentions_in_act(item_label, act_text)`

Heuristique regex comptant les occurrences des mots-clés du label dans le texte d'un acte (accent-fold, case-insensitive). Conservée comme fallback rapide ; le comptage LLM full-text est préféré pour les décisions FALSE_REF.

### `analyze_slots()` — wrapper unifié

Orchestre les deux phases de slot analysis avec un seul `MentionCache` :
- **Phase 1** (pré-assessment, `results=None`) → `preprocess_multiref_analysis`
- **Phase 2** (post-assessment, `results` fourni) → `flag_false_multirefs`

Évite la duplication de code et les double appels LLM entre les deux phases.

## 7. Post-assessment dedup (avec garde-fous textuels)

Après l'évaluation parallèle, deux fonctions de déduplication sont appliquées, enrichies de **garde-fous textuels** qui empêchent la déduplication abusive quand le texte confirme un vrai multi-ref.

### 7.1 `dedup_best_act_collisions(results, acts)` (~L2593–2703)

Si plusieurs entrées du même label proposent le même `best_act`, la déduplication est **bloquée** si l'un des 3 garde-fous est satisfait :

1. **`occurrence_count >= nb_rows`** — le pré-traitement multi-ref a confirmé assez d'occurrences.
2. **Citations distinctes** — toutes les citations extraites sont différentes → vrai multi-ref.
3. **Mentions textuelles** — `_count_label_mentions_in_act()` trouve assez de mentions dans l'acte.

Sinon, seule l'entrée de meilleur score est conservée, les autres reviennent à `current_is_best = True`.

### 7.2 `dedup_same_citation_same_mot(results, acts)` (~L2704–2847)

Détecte les cas où deux entrées pointent vers le même acte avec la même citation **et** le même `mot_exact`. Améliorations :

- **Groupage par `mot_norm`** : la clé de regroupement inclut le `mot_exact` normalisé, évitant de confondre des entrées aux mots différents.
- **Garde-fou textuel** : si `_count_label_mentions_in_act()` trouve assez de mentions pour toutes les lignes du groupe, la déduplication est bloquée.
- L'entrée de moindre qualité est rejetée uniquement si le texte ne confirme pas le multi-ref.

## 7b. Détection FALSE_REF (post-assessment)

### `flag_false_multirefs(results, acts, source_csv_path, window, mention_cache)`

Passe post-évaluation v2 qui compare, pour chaque label, le nombre total de refs vs. les slots disponibles dans la fenêtre ±`SLOT_WINDOW` (comptage LLM full-text via `MentionCache`).

**Différences avec l'ancienne version (`FALSE_MULTIREF`)** :
- Groupement **par label** (pas par label+acte) → vision globale des slots disponibles.
- Comptage via **LLM full-text chunké** (pas heuristique regex seule).
- **Fenêtre ±3 actes** : un slot dans un acte voisin compte aussi.
- **`MentionCache`** : réutilise les résultats calculés en pré-assessment → pas de double appel LLM.
- Tag **`FALSE_REF`** (au lieu de `FALSE_MULTIREF`) pour mieux distinguer : pas assez de slots = ref en trop dans l'index, indépendamment de l'assignation.
- Les occurrences LLM trouvées sont injectées dans `r["llm_occurrences"]` pour le `redistribute_group_citations` en aval.

## 7c. Redistribution des citations

Trois fonctions collaborent pour distribuer les preuves textuelles entre les lignes siblings :

| Fonction                                                       | Description                                                                                        |
| -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `_effective_act_for_result(r)` (~L3955)                        | Retourne l'acte effectif d'une ligne (best_act ou matched_act)                                     |
| `collect_all_distinct_evidence(item_label, act_text)` (~L3970) | Collecte jusqu'à 12 occurrences distinctes du label dans un acte                                   |
| `redistribute_group_citations(results, acts)` (~L3991)         | Distribue les occurrences entre siblings : la ligne N reçoit l'occurrence N (mot_exact + citation) |

## 8. Global search (`run_global_search`)

Activée par le flag `--global-search`. Cette phase tente de trouver un acte pertinent pour les entrées restées UNRESOLVED/NONE après l'évaluation.

### 8.1 Algorithme

```
Pour chaque entrée UNRESOLVED ou avec best_act = NONE :
  │
  ├─ Extraire mots-clés du label (_parse_label_keywords)
  │   └─ inclut variantes morphologiques latines (_latin_morpho_variants)
  │      ex: Anagnia → Anagnie, Anagniae, Anagniam
  │   └─ minimum 4 caractères ; 3 chars en fallback uniquement (v2.2)
  │
  ├─ Construire des variantes pour le prompt LLM (_label_variants)
  │   └─ labels multi-variantes (;) : utilise les parties
  │   └─ labels simples : génère déclinaisons latines
  │
  ├─ ═══ PRÉ-FILTRE CO-OCCURRENCE (v2.2) ═══
  │   _prefilter_acts_cooccurrence(item_label, acts, all_ids)
  │   Pour chaque mot-clé : construit une « famille » (mot + variantes morpho)
  │   Familles classées « discriminantes » (< 25 % des actes) ou « génériques »
  │   Multi-mots : garde les actes avec ≥ 2 familles discriminantes
  │   Mono-mot : garde si famille discriminante (≤ 50 % des actes)
  │   Réduction moyenne : 67 % des batches éliminés
  │
  ├─ ═══ PASS 1 — TOURNAMENT PARALLÈLE ═══
  │   Actes pré-filtrés découpés en batches de GLOBAL_SEARCH_BATCH_SIZE (15)
  │   Pour chaque batch :
  │     _run_batch → extract_focused_context (1500 chars/acte)
  │     prompt_global_batch (utilise le texte déjà extrait, sans re-filtrage)
  │     Le LLM retourne son top-3 par batch (quality ≥ 2)
  │
  ├─ ═══ PASS 2 — FINALE (full_text_mode, v2.2) ═══
  │   Tous les finalistes (top-3 × N batches, dédupliqués)
  │   → prompt_assess_unresolved avec full_text_mode=True
  │   → _budget_acts_for_prompt découpe en batches si nécessaire
  │   → Meilleur best_quality parmi les batches = gagnant
  │
  ├─ Filtrer : q ≥ GLOBAL_SEARCH_MIN_QUALITY (4)
  │
  ├─ Label overlap bonus (_global_label_overlap_bonus)
  │   bonus si mots du label dans citation/mot_exact
  │   anti-faux-positifs : tokens courts (<5 chars) = bonus réduit
  │
  └─ Assignation optimale (_assign_group_optimally)
      │   Hungarian ou DP pour les groupes multi-référence
      │   Évite les doublons (un acte par entrée sibling)
      │
      └─ Réinjection directe dans best_act/best_quality/...
          si score ≥ MIN_ASSIGNMENT_SCORE (30)
```

### 8.2 Assignation optimale

Pour les entrées multi-références (même label), l'assignation utilise un algorithme optimal :

- **Petits groupes** (≤ 20 candidats) : programmation dynamique avec masque de bits.
- **Grands groupes** : scipy `linear_sum_assignment` (Hungarian).

Le score d'assignation combine la qualité LLM, le bonus de chevauchement label/citation, et un bonus de qualité.

## 9. Merge et réécriture du CSV

### 9.1 `merge_results_into_source_csv(results, source_csv_path, acts, out_path, min_score)` (~L4064)

Après l'évaluation et le global search, les résultats sont fusionnés dans le CSV source :

1. **Colonnes ajoutées** : `best_quality`, `best_act`, `best_mot`, `best_citation`, `best_explanation`, `page_correct`, `alt_mots`, `alt_citations`, etc.
2. **Préservation** : avant modification, `original_matched_act` est sauvegardé pour traçabilité.
3. **Correction** : si `best_act` ≠ `matched_act` et que la qualité est suffisante (selon `--min-score`), `matched_act` est mis à jour.
4. **Réécriture** : le CSV source est réécrit en place (pas de fichier `*c.csv` séparé).
5. **Paramètre `acts`** : le dictionnaire des actes est passé pour enrichir les preuves textuelles et la vérification croisée des citations.

## 10. Rapport de sortie (`generate_report`)

### 10.1 Rapport textuel (`.txt`)

Le rapport textuel comprend :

1. **En-tête** : date, XML, CSV, nombre de lignes évaluées, backend, modèle.
2. **Détail par entrée** :
   - Label, page, acte assigné, confiance.
   - Note de qualité (1–5).
   - Meilleur acte proposé par le LLM.
   - Citation et raison.
   - Indicateur `✓` (confirmé) ou `✗` (correction proposée).
   - Indicateurs `RETRY` et `SIBLING` le cas échéant.
3. **Résumé** :
   - Distribution des notes de qualité (1 à 5).
   - Taux de confirmation (qualité ≥ 3).
   - Nombre de corrections proposées.
   - Résumé par tier de confiance (HIGH/MEDIUM/LOW/UNRESOLVED).

## 11. Dépendances

| Paquet           | Rôle                                     |
| ---------------- | ---------------------------------------- |
| **pandas**       | Manipulation du CSV                      |
| **numpy**        | Matrices pour l'assignation optimale     |
| **requests**     | Appels vLLM, ILaaS                       |
| **lxml**         | Parsing XML TEI (fallback: stdlib ET)    |
| **google-genai** | API Gemini (si `--backend gemini`)       |
| **scipy**        | Hungarian pour global search (optionnel) |

## 12. Intégration avec le pipeline batch

Dans `run_all_resolutions.sh`, le pipeline 4-stage est exécuté pour chaque corpus :

| Stage | Script              | Description                                                 |
| ----- | ------------------- | ----------------------------------------------------------- |
| 0     | `extract_python.py` | Extraction TEI XML → CSV propre + XML avec `@xml:id`        |
| 1     | `resolve.py`        | Résolution heuristique + Hungarian → CSV résolu             |
| 2     | `assess.py`         | `--n 0 --global-search` → évaluation complète + corrections |
| 3     | `extract_python.py` | Injection `@target` dans le XML depuis le CSV résolu        |

Le CSV source est réécrit en place par assess.py ; `original_matched_act` préserve la traçabilité de l'assignation initiale de resolve.py. Le Stage 3 réinjecte le résultat final dans le XML TEI.
