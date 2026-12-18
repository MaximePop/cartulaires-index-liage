# Référence technique — resolve.py

## Table des matières

1. [Dépendances](#1-dépendances)
2. [Interface en ligne de commande](#2-interface-en-ligne-de-commande)
3. [Constantes et configuration](#3-constantes-et-configuration)
4. [Classes de données](#4-classes-de-données)
5. [Inventaire des fonctions](#5-inventaire-des-fonctions)
6. [Flux principal (`main`)](#6-flux-principal-main)
7. [Format du CSV de sortie](#7-format-du-csv-de-sortie)

---

## 1. Dépendances

### Bibliothèque standard

`argparse`, `collections` (defaultdict, OrderedDict), `concurrent.futures` (ThreadPoolExecutor, as_completed), `csv`, `json`, `math`, `os`, `pathlib` (Path), `random`, `re`, `sys`, `threading`, `time`, `unicodedata`, `__future__` (annotations)

### Tiers — obligatoires

| Paquet       | Import                | Rôle                                |
| ------------ | --------------------- | ----------------------------------- |
| **numpy**    | `import numpy as np`  | Matrices de coûts pour le Hungarian |
| **pandas**   | `import pandas as pd` | Manipulation du CSV et du DataFrame |
| **requests** | `import requests`     | Appels HTTP vers le backend LLM     |

### Tiers — optionnels (avec fallback)

| Paquet           | Import                                             | Fallback                                    |
| ---------------- | -------------------------------------------------- | ------------------------------------------- |
| **lxml**         | `from lxml import etree as ET`                     | `xml.etree.ElementTree` (stdlib)            |
| **scipy**        | `from scipy.optimize import linear_sum_assignment` | `_greedy_assignment()` (approche gloutonne) |
| **google-genai** | `from google import genai` (dans `get_client`)     | Requis seulement si `--backend gemini`      |

---

## 2. Interface en ligne de commande

Construite par `build_cli()` (~L2778).

| Flag              | Type           | Défaut                             | Requis  | Description                                                     |
| ----------------- | -------------- | ---------------------------------- | ------- | --------------------------------------------------------------- |
| `--xml`           | str            | —                                  | **Oui** | XML TEI primaire (contenant l'index)                            |
| `--xml-extra`     | str (nargs=\*) | `[]`                               | Non     | Fichiers XML supplémentaires contenant des actes (sans index)   |
| `--csv-in`        | str            | `None`                             | Non     | CSV existant à utiliser (saute l'extraction)                    |
| `--csv-out`       | str            | `{xml_stem}_INDEX_RESOLVED_v8.csv` | Non     | Chemin du CSV de sortie                                         |
| `--extract-only`  | flag           | `False`                            | Non     | Extraire l'index → CSV seulement, sans résolution               |
| `--window`        | int            | `30`                               | Non     | Fenêtre de recherche ±N actes autour des candidats              |
| `--llm`           | flag           | `False`                            | Non     | Activer le scoring LLM des paires ambiguës avant le Hungarian   |
| `--backend`       | choix          | `"gemini"`                         | Non     | Backend LLM : `gemini` ou `vllm`                                |
| `--model`         | str            | `None` (→ défaut du backend)       | Non     | Nom du modèle LLM                                               |
| `--debug-scoring` | flag           | `False`                            | Non     | Exporter un CSV de debug avec le détail par composante de score |
| `--no-idf`        | flag           | `False`                            | Non     | Désactiver la pondération IDF des mots-clés                     |

### Exemples d'utilisation

```bash
# Résolution heuristique seule
python resolve.py --xml Cartulaires/Maintenon/Maintenon.xml

# Résolution avec LLM (Gemini)
python resolve.py --xml Cartulaires/Maintenon/Maintenon.xml --llm

# Résolution avec LLM (vLLM)
python resolve.py --xml Cartulaires/Maintenon/Maintenon.xml \
    --llm --backend vllm --vllm-url http://localhost:8000

# Extraction seule
python resolve.py --xml Cartulaires/Maintenon/Maintenon.xml --extract-only

# Multi-XML (NDP tome 4 + tomes 1-3)
python resolve.py --xml Cartulaires/Cartulaire_NDP_4/Cartulaire_NDP_4.xml \
    --xml-extra Cartulaires/Cartulaire_NDP_4/Cartulaire_NDP_1.xml \
               Cartulaires/Cartulaire_NDP_4/Cartulaire_NDP_2.xml \
               Cartulaires/Cartulaire_NDP_4/Cartulaire_NDP_3.xml \
    --llm

# Debug scoring
python resolve.py --xml Cartulaires/Maintenon/Maintenon.xml --debug-scoring
```

---

## 3. Constantes et configuration

### Espaces de noms XML

| Constante | Valeur                                     |
| --------- | ------------------------------------------ |
| `TEI`     | `"{http://www.tei-c.org/ns/1.0}"`          |
| `XML_NS`  | `"{http://www.w3.org/XML/1998/namespace}"` |
| `NS`      | `{"tei": "http://www.tei-c.org/ns/1.0"}`   |

### Traitement de texte

| Constante          | Valeur / Type                                 | Description                                         |
| ------------------ | --------------------------------------------- | --------------------------------------------------- |
| `_LIGATURE_MAP`    | `str.maketrans({æ→ae, œ→oe, ...})`            | Table d'expansion des ligatures                     |
| `LATIN_SUFFIXES`   | liste de 17 suffixes triés par longueur desc. | Suffixes latins pour la racinisation                |
| `_STOPWORDS`       | frozenset (20 mots)                           | Mots vides français/latins                          |
| `_LATIN_STOPWORDS` | frozenset (~100 mots)                         | Mots fonction latins/français filtrés des variantes |

### Équivalences latin-français

| Constante                   | Description                                              |
| --------------------------- | -------------------------------------------------------- |
| `LATIN_FRENCH_EQUIV`        | ~50 entrées hardcodées (semences)                        |
| `_LATIN_FRENCH_JSON_PATH`   | Chemin vers `latin_french_equiv.json` (~467 695 entrées) |
| `LATIN_FRENCH_EQUIV_MERGED` | Dictionnaire fusionné (semences + JSON)                  |

### Parsing d'index

| Constante                     | Valeur     | Description                                    |
| ----------------------------- | ---------- | ---------------------------------------------- |
| `EXPLODE_MULTI_PERSON_LABELS` | `True`     | Décomposer les labels multi-personnes par page |
| `ROMAN_TO_INT`                | dict I–VII | Conversion chiffres romains → entiers          |
| `PAGE_CONTEXT_MARGIN`         | `50`       | Marge en caractères pour les tranches de page  |

### Poids de scoring

| Constante         | Valeur | Description                                         |
| ----------------- | ------ | --------------------------------------------------- |
| `W_EXPR_SIM`      | `12.0` | Similarité d'expression sliding-window (max)        |
| `W_KW_RATIO`      | `8.0`  | Ratio de mots-clés trouvés (max)                    |
| `W_FORM_SIM`      | `3.0`  | Similarité trigramme entre label et `mot_exact`     |
| `W_PAGE_PROX`     | `4.0`  | Proximité de page (décroissance exponentielle)      |
| `W_DIRECT_CAND`   | `2.0`  | Bonus candidat direct (acte sur la page référencée) |
| `W_BODY_MATCH`    | `1.0`  | Match dans le corps du texte (vs. notes)            |
| `W_PAGE_KW_BONUS` | `1.5`  | Bonus mots-clés trouvés sur la page spécifique      |

### Paramètres de fenêtre et seuils

| Constante             | Valeur                           | Description                                               |
| --------------------- | -------------------------------- | --------------------------------------------------------- |
| `WINDOW`              | `30`                             | ±N actes autour des page-candidats                        |
| `MAX_DIST`            | `30`                             | Rejet si distance > cette valeur sans preuve textuelle    |
| `MIN_SCORE_THRESHOLD` | `0.5`                            | Score minimum pour conserver une paire                    |
| `PROX_DECAY`          | `5.0`                            | Constante de décroissance exponentielle pour la proximité |
| `EXPR_WIN_RATIOS`     | `(0.6, 0.8, 1.0, 1.3, 1.6, 2.0)` | Ratios de taille des fenêtres glissantes                  |
| `EXPR_MIN_SIM`        | `0.10`                           | Seuil minimum de similarité d'expression                  |

### Confiance et assignation

| Constante                           | Valeur | Description                                            |
| ----------------------------------- | ------ | ------------------------------------------------------ |
| `MIN_CONFIDENCE_SCORE`              | `3.0`  | En-dessous + pas de match textuel → UNRESOLVED         |
| `UNRESOLVED_COST`                   | `1.0`  | Score seuil « laisser non-résolu » dans le Hungarian   |
| `MAX_CANDS_FOR_GRAPH`               | `1`    | Seul le top-1 pour la connectivité du graphe           |
| `OCC_MERGE_RADIUS`                  | `30`   | Rayon de fusion des occurrences (caractères)           |
| `IGNORE_FIRST_ACT_UNLESS_CANDIDATE` | `True` | Ignorer l'acte 1 (intro) sauf s'il est candidat direct |
| `USE_IDF_WEIGHTING`                 | `True` | Activer la pondération IDF des mots-clés               |
| `MIN_VARIANT_KW_LEN`                | `4`    | Longueur min. des mots-clés de variantes               |

### Configuration LLM

| Constante      | Valeur               | Description              |
| -------------- | -------------------- | ------------------------ |
| `LLM_BACKEND`  | `"gemini"`           | Backend actif par défaut |
| `GEMINI_MODEL` | `"gemini-2.0-flash"` | Modèle Gemini            |

| `BASE_SLEEP_SEC`  | `1.2`                      | Pause de base entre appels API    |
| `MAX_RETRIES_429` | `10`                       | Retries max. sur rate-limit (429) |

### Seuils LLM-scored Hungarian (v8)

| Constante                 | Valeur | Description                                           |
| ------------------------- | ------ | ----------------------------------------------------- |
| `LLM_OBVIOUS_MATCH_SCORE` | `12.0` | Score heuristique au-dessus duquel le LLM est inutile |
| `LLM_OBVIOUS_MATCH_GAP`   | `3.0`  | Écart min. entre #1 et #2 pour « obvious match »      |
| `LLM_MISS_THRESHOLD`      | `1.0`  | Tous les candidats en-dessous → skip LLM              |
| `LLM_TOP_K`               | `5`    | Max candidats par entrée envoyés au LLM               |
| `LLM_SCORE_WEIGHT`        | `2.0`  | Multiplicateur : score LLM (0–10) × cette valeur      |
| `LLM_PAIR_WORKERS`        | `4`    | Workers parallèles pour le scoring LLM                |

### Contexte LLM

| Constante                       | Valeur  | Description                                    |
| ------------------------------- | ------- | ---------------------------------------------- |
| `CTX_SNIPPETS_MAX_CHARS`        | `14000` | Max caractères pour contexte de snippets       |
| `CTX_SNIPPETS_WINDOW`           | `350`   | Taille de fenêtre autour des hits de mots-clés |
| `CTX_RAW_MAX_CHARS`             | `7000`  | Max caractères pour contexte brut              |
| `CTX_RAW_PHASE0_MAX_CHARS`      | `20000` | Max caractères pour contexte Phase-0           |
| `SHORT_ACT_FULL_TEXT_THRESHOLD` | `6000`  | Actes plus courts → texte complet au LLM       |
| `DOUBLE_PASS_CONFIRM`           | `True`  | Double passe LLM (snippet + raw)               |

### Poids hérités (legacy per-word)

| Constante         | Valeur | Description                  |
| ----------------- | ------ | ---------------------------- |
| `W_TEXT_PRESENT`  | `5.0`  | Texte présent (par mot)      |
| `W_KW_RICHNESS`   | `3.0`  | Richesse mots-clés (par mot) |
| `W_FUZZY_BONUS`   | `2.0`  | Bonus fuzzy (par mot)        |
| `W_VARIANT_BONUS` | `1.5`  | Bonus variante (par mot)     |
| `W_STEM_MATCH`    | `1.5`  | Match de radical (par mot)   |

---

## 4. Classes de données

### `Entry` (~L2796)

Entrée d'index pré-traitée. Utilise `__slots__` pour l'efficacité mémoire.

| Slot             | Type              | Description                                                   |
| ---------------- | ----------------- | ------------------------------------------------------------- |
| `idx`            | `int`             | Index de la ligne dans le DataFrame                           |
| `label_raw`      | `str`             | Label brut (`item_label` du CSV)                              |
| `label_clean`    | `str`             | Label nettoyé (hiérarchie résolue, explosion page, nettoyage) |
| `expr_norm`      | `str`             | Expression normalisée pour le sliding-window                  |
| `page_code`      | `str`             | Code de page (ex. `t1_p067`)                                  |
| `page_num`       | `int \| None`     | Numéro de page extrait                                        |
| `candidates_str` | `str`             | IDs d'actes candidats (séparés par espaces)                   |
| `cand_nums`      | `list[int]`       | Numéros séquentiels des actes candidats                       |
| `keywords`       | `list[str]`       | Mots-clés normalisés du label                                 |
| `stems`          | `list[str]`       | Radicaux latins des mots-clés                                 |
| `root`           | `str`             | 6 premiers caractères du premier mot-clé                      |
| `variants`       | `list[str]`       | Variantes orthographiques du label                            |
| `variant_kws`    | `list[list[str]]` | Listes de mots-clés pour chaque variante                      |
| `variant_exprs`  | `list[str]`       | Expressions normalisées des variantes (max 2)                 |

### `_SyntheticRef` (~L1286)

Substitut léger pour un élément `<ref>` TEI (numéros de page nus dans le texte d'un `<item>`).

| Attribut | Type            | Description                 |
| -------- | --------------- | --------------------------- |
| `text`   | `str`           | Texte de la référence       |
| `_attrs` | `dict[str,str]` | Attributs (vide par défaut) |

Méthode : `get(key, default)` — simule `Element.get()`.

---

## 5. Inventaire des fonctions

### 5.1 Utilitaires texte (14 fonctions)

| #   | Fonction                   | ~Ligne | Description                                                 |
| --- | -------------------------- | ------ | ----------------------------------------------------------- |
| 1   | `_itertext_skip_notes`     | 94     | Itère le texte d'un élément en ignorant les `<note>`        |
| 2   | `_expand_ligatures`        | 164    | Développe æ→ae, œ→oe, etc.                                  |
| 3   | `strip_accents_keep_len`   | 168    | Supprime les accents (NFD), conserve les caractères de base |
| 4   | `fold_for_search`          | 174    | Minuscules sans accents pour la recherche                   |
| 5   | `strip_accents_aggressive` | 178    | Supprime les accents (NFKD, plus agressif)                  |
| 6   | `norm`                     | 183    | Normalisation agressive : accents + min. + espaces          |
| 7   | `latin_stem`               | 207    | Racinisation latine (suppression de suffixes)               |
| 8   | `trigrams`                 | 214    | Trigrammes de caractères d'une chaîne normalisée            |
| 9   | `trigram_sim`              | 220    | Similarité trigramme (Jaccard) entre deux chaînes           |
| 10  | `_word_regex`              | 250    | Regex compilée avec frontière de mot (cache)                |
| 11  | `find_word_pos`            | 256    | Position d'un mot dans le texte d'un acte                   |
| 12  | `_extract_word_around`     | 264    | Mot complet autour d'une position                           |
| 13  | `build_snippet`            | 275    | Snippet de ±N caractères autour d'une position              |
| 14  | `nearest_candidate_delta`  | 281    | Distance au candidat le plus proche                         |

### 5.2 Équivalences latin-français (1 fonction)

| #   | Fonction                            | ~Ligne | Description                                            |
| --- | ----------------------------------- | ------ | ------------------------------------------------------ |
| 15  | `_load_and_merge_latin_french_dict` | 346    | Charge le JSON et fusionne avec les entrées hardcodées |

### 5.3 Traitement de labels (9 fonctions)

| #   | Fonction                          | ~Ligne | Description                                                                       |
| --- | --------------------------------- | ------ | --------------------------------------------------------------------------------- |
| 16  | `clean_item_label`                | 383    | Nettoie les numéros de page, notes, ponctuation du label                          |
| 17  | `resolve_hierarchical_label`      | 391    | Résout les sous-entrées hiérarchiques (tirets)                                    |
| 18  | `extract_all_name_forms`          | 407    | Extrait toutes les formes de noms : variantes par `;`, parenthèses, déduplication |
| 19  | `label_keywords_extended`         | 425    | Extrait mots-clés, radicaux, racine d'un label                                    |
| 20  | `extract_candidate_nums_from_str` | 447    | Parse les IDs d'actes → numéros séquentiels                                       |
| 21  | `page_num_from_page_code`         | 500    | Extrait le numéro de page d'un code de page                                       |
| 22  | `explode_label_for_page`          | 507    | Sous-label spécifique à une page (multi-personnes)                                |
| 23  | `prepare_label_for_resolution`    | 579    | Chaîne hiérarchie → explosion → nettoyage pour une entrée                         |
| 24  | `generate_orthographic_variants`  | 591    | Variantes médiévales/OCR (u↔v, i↔j, ae↔é)                                         |

### 5.4 Découpage par point-virgule (5 fonctions)

| #   | Fonction                        | ~Ligne | Description                                              |
| --- | ------------------------------- | ------ | -------------------------------------------------------- |
| 25  | `_extract_head_and_preposition` | 655    | Extrait le nom-tête et la préposition du premier segment |
| 26  | `_clean_segment_text`           | 676    | Nettoie un segment de texte                              |
| 27  | `_build_subentry_label`         | 684    | Construit un label de sous-entrée complet                |
| 28  | `_determine_ref_subentry`       | 720    | Détermine quel segment contient une `<ref>`              |
| 29  | `split_item_by_semicolons`      | 740    | Assigne des labels par-ref en découpant par `;`          |

### 5.5 Parseur d'items composés (4 fonctions)

| #   | Fonction                 | ~Ligne | Description                                              |
| --- | ------------------------ | ------ | -------------------------------------------------------- |
| 30  | `_walk_item_tokens`      | 773    | Aplatit un `<item>` en liste de tokens texte/ref         |
| 31  | `_extract_compound_head` | 802    | Extrait le nom-tête des `<hi rend='sc'>`                 |
| 32  | `_parse_segment_label`   | 832    | Extrait (label, tome) d'un segment de texte              |
| 33  | `_compound_ref_labels`   | 841    | Parse un `<item>` composé avec tirets → {id(ref): label} |

### 5.6 Chargement XML / actes (9 fonctions)

| #   | Fonction                      | ~Ligne | Description                                            |
| --- | ----------------------------- | ------ | ------------------------------------------------------ |
| 34  | `_find_all`                   | 916    | `findall` compatible lxml/stdlib                       |
| 35  | `_detect_tome_from_filename`  | 922    | Détecte le tome depuis le nom de fichier               |
| 36  | `_detect_tome_from_pb`        | 929    | Détecte le tome depuis le premier `<pb>`               |
| 37  | `_collect_witness_texts`      | 935    | Collecte les textes de témoins (`<witness>`)           |
| 38  | `strip_editorial_metadata`    | 944    | Supprime les métadonnées éditoriales                   |
| 39  | `_format_pb_page_key`         | 949    | Normalise `<pb n>` en format `t1_p067`                 |
| 40  | `_build_text_with_pb_offsets` | 963    | Construit le texte avec offsets `<pb>` par caractère   |
| 41  | `get_page_text_bounds`        | 1058   | Bornes (start, end) dans le texte pour un code de page |
| 42  | `load_acts_multi`             | 1082   | Charge les actes de multiples XML                      |

### 5.7 Extraction d'index (7 fonctions)

| #   | Fonction                    | ~Ligne | Description                                            |
| --- | --------------------------- | ------ | ------------------------------------------------------ |
| 43  | `detect_page_format`        | 1296   | Détecte le format de page : multi_tome/vol_page/simple |
| 44  | `detect_act_prefixes`       | 1306   | Extrait les préfixes d'IDs d'actes                     |
| 45  | `page_code_to_pbN`          | 1313   | Convertit un code de page en clé de tri numérique      |
| 46  | `infer_tome_from_text`      | 1327   | Infère le tome depuis un chiffre romain dans le texte  |
| 47  | `_resolve_vol_page`         | 1334   | Résout un numéro de page en clé vol_page               |
| 48  | `_serialize_item_with_refs` | 1347   | Sérialise `<item>` + localise chaque `<ref>`           |
| 49  | `extract_index_entries`     | 1404   | Parse l'index TEI → lignes (item, page-ref)            |
| 50  | `_slugify`                  | 1729   | Normalise une chaîne en slug ASCII                     |

### 5.8 Helpers de scoring hérités (5 fonctions)

| #   | Fonction                    | ~Ligne | Description                                           |
| --- | --------------------------- | ------ | ----------------------------------------------------- |
| 51  | `score_act_for_label`       | 1806   | Score basique mots-clés/racine/radicaux (sous-chaîne) |
| 52  | `score_act_for_label_fuzzy` | 1820   | Scoring étendu avec fuzzy trigramme en fallback       |
| 53  | `check_term_in_act`         | 1838   | Vérifie si un terme du label apparaît dans le texte   |
| 54  | `check_term_in_neighbor`    | 1853   | Vérifie les termes dans les actes voisins (fenêtre)   |
| 55  | `phase0_python_fallback`    | 1874   | Fallback lexical Python pour Phase 0                  |

### 5.9 Infrastructure LLM (9 fonctions)

| #   | Fonction                      | ~Ligne | Description                                    |
| --- | ----------------------------- | ------ | ---------------------------------------------- |
| 56  | `robust_json_load`            | 2010   | Parse JSON avec fallback regex                 |
| 57  | `_sleep_with_jitter`          | 2023   | Backoff exponentiel avec jitter                |
| 58  | `_call_gemini`                | 2028   | Appel API Gemini avec retry rate-limit         |
| 59  | `call_gemini_json`            | 2077   | Dispatcher LLM selon `LLM_BACKEND`             |
| 60  | `extract_relevant_context`    | 2082   | Snippets centrés sur les mots-clés pour le LLM |
| 61  | `ctx_raw`                     | 2137   | Texte brut tronqué pour le LLM                 |
| 62  | `prompt_confirm_one_with_ctx` | 2141   | Prompt de confirmation d'un match unique       |
| 63  | `gemini_confirm_one`          | 2176   | Double passe LLM (snippet puis brut)           |
| 64  | `get_client`                  | 2210   | Initialise le client LLM                       |

### 5.10 Sortie CSV (1 fonction)

| #   | Fonction               | ~Ligne | Description                       |
| --- | ---------------------- | ------ | --------------------------------- |
| 65  | `write_extraction_csv` | 2244   | Écrit le CSV d'extraction d'index |

### 5.11 Pré-traitement / structures (3 fonctions)

| #   | Fonction               | ~Ligne | Description                                        |
| --- | ---------------------- | ------ | -------------------------------------------------- |
| 66  | `prepare_entries`      | 2862   | Crée la liste d'objets `Entry` depuis le DataFrame |
| 67  | `precompute_act_folds` | 2878   | Cache le texte plié pour chaque acte               |
| 68  | `compute_keyword_idf`  | 2888   | Calcule les scores IDF de tous les tokens          |

### 5.12 Scoring v8 (cœur) (8 fonctions)

| #   | Fonction                  | ~Ligne | Description                                                |
| --- | ------------------------- | ------ | ---------------------------------------------------------- |
| 69  | `build_candidate_pool`    | 2917   | Construit le pool de candidats (±window + fallback global) |
| 70  | `_first_act_num`          | 2943   | Retourne le numéro du premier acte                         |
| 71  | `find_occurrence`         | 2948   | Localise la meilleure citation du label dans l'acte        |
| 72  | `_build_expr`             | ~2900  | Expression normalisée pour le sliding-window               |
| 73  | `_raw_trigrams`           | ~2910  | Trigrammes sans re-normalisation                           |
| 74  | `sliding_window_best_sim` | ~2918  | Meilleure similarité trigramme par fenêtre glissante       |
| 75  | `score_pair`              | 2976   | Score une paire (entrée, acte) — 6 composantes             |
| 76  | `score_all_entries`       | 3177   | Score toutes les paires avec filtre page-candidat          |

### 5.13 Assignation globale (Hungarian) (4 fonctions)

| #   | Fonction                    | ~Ligne | Description                                      |
| --- | --------------------------- | ------ | ------------------------------------------------ |
| 77  | `find_connected_components` | 3240   | Groupement par composantes connexes (Union-Find) |
| 78  | `_greedy_assignment`        | 3278   | Assignation gloutonne (fallback sans scipy)      |
| 79  | `solve_component`           | 3301   | Résolution Hungarian pour une composante         |
| 80  | `global_assign`             | 3388   | Orchestre : composantes → résolution → fusion    |

### 5.14 LLM-scored Hungarian — v8 (4 fonctions)

> **Changements v2.2 (2026-04-04)** : `prompt_llm_score_pair` amélioré et aligné avec les prompts assess.py v2.2 — ajout section MÉTHODE (recherche par radical systématique), section TYPE D'ENTITÉ (personne/lieu/institution), CONVENTIONS LATIN MÉDIÉVAL enrichies avec exemples concrets de déclinaisons (Alnetum/Alneto, Stampæ/Stampis, Rothomagus/Rothomagi, adjectifs dérivés Lexoviensis ← Lexovii), règle plancher « toute déclinaison latine directe ≥ score=7 » (équivalent du quality=4 dans assess.py), et RÈGLE CITATION verbatim obligatoire.

| #   | Fonction                | ~Ligne | Description                                               |
| --- | ----------------------- | ------ | --------------------------------------------------------- |
| 81  | `prompt_llm_score_pair` | 3427   | Prompt pour scorer une paire (label, acte) 0–10           |
| 82  | `llm_score_one_pair`    | 3470   | Appelle le LLM pour scorer une paire                      |
| 83  | `needs_llm_scoring`     | 3498   | Détermine si les candidats sont assez ambigus pour le LLM |
| 84  | `llm_enhance_scores`    | 3520   | Re-score les entrées ambiguës via LLM parallèle           |

### 5.15 Sortie / reporting (6 fonctions)

| #   | Fonction                    | ~Ligne | Description                                             |
| --- | --------------------------- | ------ | ------------------------------------------------------- |
| 85  | `_detect_footnote`          | 3605   | Détecte si le match est dans une note de bas de page    |
| 86  | `_confidence_tier`          | 3623   | Classifie en HIGH/MEDIUM/LOW/UNRESOLVED                 |
| 87  | `build_output_df`           | 3647   | Remplit le DataFrame avec les résultats d'assignation   |
| 88  | `print_summary`             | 3720   | Affiche le résumé (deltas, méthodes, scores, confiance) |
| 89  | `write_score_breakdown_csv` | 3788   | CSV de diagnostic par composante de score               |
| 90  | `write_debug_scoring_csv`   | 3824   | CSV de debug de toutes les paires scorées               |

### 5.16 CLI et main (2 fonctions)

| #   | Fonction    | ~Ligne | Description                            |
| --- | ----------- | ------ | -------------------------------------- |
| 91  | `build_cli` | 2718   | Construit le parser argparse           |
| 92  | `main`      | 3845   | Point d'entrée — orchestre le pipeline |

**Total : 92 fonctions, 2 classes.**

---

## 6. Flux principal (`main`)

Le flux `main()` (~L3845) orchestre 17 étapes :

```
1. Parse CLI (build_cli)
   │
2. Validate inputs (--xml exists)
   │
3. Determine output path (csv_out)
   │
4. Print banner (pipeline mode)
   │
5. Stage 1: Load acts (load_acts_multi)
   │
6. Cache first act number
   │
7. Stage 1b: Load or extract index
   │  ├─ --csv-in → load existing CSV
   │  └─ else → extract_index_entries → write _EXTRACTED_v8.csv
   │     └─ --extract-only → return
   │
8. Validate required columns
   │
9. Step A: Pre-compute
   │  ├─ precompute_act_folds()
   │  └─ compute_keyword_idf() (unless --no-idf)
   │
10. Step A: Prepare entries
    │  └─ prepare_entries(df, acts_by_num)
    │
11. Step B: Heuristic scoring
    │  └─ score_all_entries(entries, acts, window)
    │
12. Step C: LLM scoring (if --llm)
    │  ├─ get_client()
    │  └─ llm_enhance_scores(client, entries, scored, acts)
    │
13. Step D: Hungarian assignment
    │  └─ global_assign(entries, scored, acts)
    │
14. Step E: Build output
    │  └─ build_output_df(df, assignments, entries, acts)
    │
15. Write output CSV (df.to_csv)
    │
16. Write debug CSVs (if --debug-scoring)
    │  ├─ write_score_breakdown_csv()
    │  └─ write_debug_scoring_csv()
    │
17. Print summary (print_summary)
```

---

## 7. Format du CSV de sortie

Délimiteur : point-virgule (`;`). Encodage : UTF-8 avec BOM.

| #   | Colonne               | Type | Description                                               |
| --- | --------------------- | ---- | --------------------------------------------------------- |
| 1   | `REF`                 | str  | Identifiant de la référence (attribut XML)                |
| 2   | `page_code`           | str  | Code de page normalisé (ex. `t1_p014`)                    |
| 3   | `page_pbN`            | str  | Numéro de page brut du `<pb>`                             |
| 4   | `item_label`          | str  | Label brut de l'entrée d'index                            |
| 5   | `candidates`          | str  | Actes candidats (IDs séparés par espaces)                 |
| 6   | `existing_target`     | str  | Cible existante (si `<ref target>` pré-rempli)            |
| 7   | `existing_n`          | str  | Numéro existant (si `<ref n>` pré-rempli)                 |
| 8   | `matched_act`         | str  | **Acte assigné** par la résolution                        |
| 9   | `gemini_reason_match` | str  | Méthode et score (ex. `HUNGARIAN (score=16.85)`)          |
| 10  | `citation_preuve`     | str  | Citation prouvant le match (extrait du texte de l'acte)   |
| 11  | `gemini_mot`          | str  | Forme exacte du label trouvée dans l'acte (`mot_exact`)   |
| 12  | `occ_offset`          | int  | Position en caractères de l'occurrence dans l'acte        |
| 13  | `cand_nearest`        | int  | Numéro de l'acte candidat le plus proche                  |
| 14  | `cand_delta`          | int  | Distance (en actes) entre l'assignation et le plus proche |
| 15  | `match_method`        | str  | `GLOBAL_HUNGARIAN`, `LLM_RESCORED`, ou `UNRESOLVED`       |
| 16  | `in_footnote`         | str  | `yes` si match dans note, `no` sinon                      |
| 17  | `confidence`          | str  | `HIGH`, `MEDIUM`, `LOW`, ou `UNRESOLVED`                  |
