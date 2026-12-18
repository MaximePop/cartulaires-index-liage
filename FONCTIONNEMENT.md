# Fonctionnement détaillé de la chaîne `resolve` / `assess`

Ce document décrit le fonctionnement technique de chaque script du dépôt, les formats de fichiers échangés et l'ordre d'exécution recommandé. Pour les pièges, bugs non résolus et précautions critiques, lire en complément [LIMITES_ET_BUGS_CONNUS.md](LIMITES_ET_BUGS_CONNUS.md).

---

## 1. Principes généraux et prérequis XML TEI

La chaîne a été conçue pour des éditions TEI de cartulaires contenant :
- des actes encodés dans `<text subtype="article" xml:id="...">` (et éventuellement des pièces justificatives dans `<back><div type="appendice"><div xml:id="...">`) ;
- des sauts de page `<pb n="..."/>` ;
- un ou plusieurs index dans `<list type="index"><item xml:id="...">...<ref n="...">...</ref>...</item></list>`.

Les fichiers CSV échangés tout au long de la chaîne utilisent :
- **séparateur** : `;` (point-virgule) ;
- **encodage** : `utf-8-sig` (UTF-8 avec BOM, directement ouvrable dans Excel).

> **Multi-tomes** : si l'index se trouve dans un volume séparé (ex. tome III) ou renvoie vers des actes répartis sur plusieurs fichiers XML, passer le fichier contenant l'index à `--xml` et les autres volumes à `--xml-extra vol1.xml vol2.xml`.

---

## 2. Étape 0 — Audit préalable (`audit_index.py`)

Avant de lancer `resolve.py` sur un nouveau cartulaire, lancer `audit_index.py` en lecture seule :

```bash
python audit_index.py <dossier_racine_xml> <rapport_erreurs.csv> [fichier_relatif.xml ...]
```

Le script :
1. recense tous les `xml:id` du corpus (pour détecter les renvois inter-fichiers dans les index communs) ;
2. déduit automatiquement par fichier si l'index renvoie à des **numéros d'acte** ou à des **pages** (selon la règle la plus respectée par les `@target` déjà présents) ;
3. produit deux fichiers :
   - `<rapport_erreurs.csv>` : détail ligne à ligne de chaque anomalie ;
   - `<rapport_erreurs>_resume.csv` : synthèse par fichier.

Codes d'anomalies principaux :
- `CIBLE_INEXISTANTE` : `@target` pointe vers un `xml:id` absent du corpus ;
- `CIBLE_DANS_INDEX` : `@target` pointe vers l'index lui-même ;
- `NUMERO_ACTE_DIFFERENT` / `PAGE_HORS_ACTE` : incohérence entre le numéro du `<ref>` et l'acte ciblé ;
- `PAGE_ACTE_PLUS_MOINS_1` : décalage d'une page (souvent un `<pb>` mal placé ou une note) ;
- `NUMERO_DECROISSANT` : rupture d'ordre croissant dans une même suite de renvois (indice fort d'erreur OCR) ;
- `RENVOI_SANS_ACTE` / `SANS_TARGET` / `VEDETTE_ABSENTE` (indicatif sur les 4 premières lettres pliées).

> **Note CLI** : `audit_index.py` lit directement `sys.argv[1]` et `sys.argv[2]` (pas d'option `--help`).

---

## 3. Étape 1 — Extraction et résolution (`resolve.py` et `extract_python.py`)

### 3.1 Ce que fait `resolve.py`

`resolve.py` exécute un pipeline complet en plusieurs phases (détaillé aussi dans [docs/v8/03-resolve-reference.md](docs/v8/03-resolve-reference.md)) :

1. **Chargement des actes et indexation page → actes** : parse `--xml` (et `--xml-extra`), supprime les métadonnées éditoriales bruyantes (`Original`, `Copie`, `Vidimus`, cotes d'archives, `<listWit>`), construit la table des pages couvertes par chaque acte.
2. **Extraction de l'index** (sauf si `--csv-in` est fourni) : parcourt les `<item>` d'index, normalise la vedette (`item_label`), repère les `<ref>` numériques et associe à chaque renvoi la liste des actes candidats (`candidates`) présents sur la page visée (ou le numéro d'acte).
   - Cas directs (`link_type` = `censier_page` ou `index_reference`) : court-circuite la résolution probabiliste et copie directement `direct_target` dans `matched_act`.
3. **Pré-scoring heuristique dans une fenêtre ±N actes (`--window`, défaut `30`)** :
   - normalisation linguistique (pliage accents, ligatures `æ`/`œ`, variantes médiévales `v`/`u`, `j`/`i`, `ph`/`f`, `th`/`t`) ;
   - dictionnaire d'équivalences latin ↔ français (`latin_french_equiv.json`, 467 695 entrées incluses à la racine du dépôt, fusionnées avec les 41 entrées intégrées) ;
   - pondération **IDF** des tokens rares dans le corpus (désactivable avec `--no-idf`) ;
   - proximité de page / rang d'acte ;
   - extraction d'une preuve textuelle (`citation_preuve`, `gemini_mot`, `occ_offset`) via `find_occurrence`.
4. **Scoring LLM optionnel (`--llm`)** : uniquement sur les paires jugées ambiguës par l'heuristique, avant l'affectation globale.
5. **Affectation globale par algorithme hongrois** (`scipy.optimize.linear_sum_assignment`, avec repli glouton si `scipy` manque) : pour une même vedette ayant plusieurs renvois dans l'index, résout simultanément l'attribution renvois ↔ actes afin d'éviter que plusieurs renvois ne choisissent naïvement le même acte alors que d'autres actes candidats sont disponibles.
6. **Fallback global** : pour les renvois restés non résolus, recherche élargie sur l'ensemble du corpus pour les noms complets suffisamment discriminants.

### 3.2 Options CLI principales de `resolve.py`

```bash
python resolve.py \
  --xml FICHIER.xml \
  [--xml-extra VOL1.xml VOL2.xml] \
  [--csv-in DEJA_EXTRAIT.csv] \
  [--csv-out SORTIE_RESOLVED.csv] \
  [--extract-only] \
  [--window 30] \
  [--llm --backend {gemini,ilaas,vllm} --model <nom>] \
  [--ilaas-key <cle> --ilaas-url https://llm.ilaas.fr/v1] \
  [--vllm-url http://localhost:8000] \
  [--debug-scoring] \
  [--no-idf]
```

> **Attention `--extract-only`** : voir le bug documenté dans [LIMITES_ET_BUGS_CONNUS.md](LIMITES_ET_BUGS_CONNUS.md#5-bug-de-resolvepy---extract-only) (`--csv-out` est ignoré dans ce mode). Pour une extraction TEI dédiée avec contrôle fin des `xml:id`, des tomes et du filtrage topographique, `extract_python.py` propose des options complémentaires (`--default-tome`, `--pad`, `--skip-topographic`, `--dedup`, `--inject-targets`, `--no-xml-out`).

### 3.3 Colonnes clés du CSV de sortie (`*_INDEX_RESOLVED_v8.csv`)

- Identification XML : `item_xml_id` (ou `source_item_xml_id`), `ref_index`, `ref_n`, `REF`, `page_code`, `item_label` ;
- Candidats et résultat : `candidates`, `matched_act`, `original_matched_act`, `confidence` (`HIGH`, `MEDIUM`, `LOW`, `UNRESOLVED`, etc.), `match_method` ;
- Preuve et traçabilité : `citation_preuve`, `gemini_mot`, `occ_offset`, `gemini_reason_match`, `in_footnote`.

---

## 4. Étape 2 — Évaluation et correction par LLM (`assess.py`)

`assess.py` relit un CSV produit par `resolve.py` face aux textes réels des actes du XML, évalue chaque appariement sur une échelle de **1 à 5** et peut proposer un meilleur acte dans la fenêtre locale (ou globale).

### 4.1 Modes de fonctionnement

| Mode / Flag | Effet sur le CSV source | Usage recommandé |
| --- | --- | --- |
| `--report-only` | **Aucune modification** du CSV source | Toujours commencer par là sur un échantillon (`--n 30` ou `50`) pour jauger la qualité et le comportement du modèle. |
| `--preflag-only` | **Modifie le CSV** (sans appel LLM) | Exécute uniquement `cleanup_csv_dupes` + pré-scan multi-occurrences (`preflag_multi_occ_citations_in_csv`) puis quitte. |
| `--review-pages [RAPPORT]` | **Aucune modification** du CSV (sans LLM) | Cherche des pistes locales dans le XML pour les lignes vides ou notées `1/5 NONE` dans un rapport précédent. |
| Mode standard (sans `--report-only`) | **Met à jour le CSV source** via `merge_results_into_source_csv` | Lance nettoyage préalable, évaluation LLM multi-threads (`--workers`), déduplications post-LLM (`dedup_best_act_collisions`, `dedup_same_citation_same_mot`, `flag_false_multirefs`), redistribution de citations (`redistribute_group_citations`), puis fusion dans le CSV. |
| `--global-search` | **Met à jour le CSV** (si non `--report-only`) | Pour les lignes non résolues, cherche dans l'ensemble du XML en exigeant une preuve de page et une qualité ≥ `--global-search-min-quality`. |

### 4.2 Options CLI principales de `assess.py`

```bash
python assess.py \
  --xml FICHIER.xml \
  [--xml-extra VOL1.xml VOL2.xml] \
  --csv FICHIER_INDEX_RESOLVED_v8.csv \
  --n 0                          # 0 = toutes les lignes ; défaut = 30 \
  --window 2                     # fenêtre ±N actes autour de matched_act/candidates \
  --backend {gemini,ilaas,vllm} \
  --model <nom_modele> \
  --workers 4 \
  [--confidence LOW,UNRESOLVED]  # cibler uniquement certains niveaux de confiance \
  [--min-score 4]                # n'écrire que les matches de qualité >= 4/5 \
  [--report-only] \
  [--out rapport_assess.txt]
```

> **Mode censier automatique** : si toutes les lignes du CSV ont `match_method == DIRECT_CENSIER_PAGE`, `assess.py` bascule automatiquement vers `assess_censier_pages` (évaluation par page du censier ; `--report-only` n'est pas supporté dans ce mode).

> **Backends LLM — rappel important** :
> - `--backend ilaas` : lit `ILAAS_API_KEY` (ou `--ilaas-key`) et appelle `https://llm.ilaas.fr/v1` (modèle par défaut `qwen-3-30b`, surchargeable par `--model`).
> - `--backend vllm` : appelle `--vllm-url` (défaut `http://localhost:8000`).
> - `--backend gemini` : utilise **Vertex AI** (`--vertex-project`, défaut `cartulaire`, `--vertex-location`, défaut `global`), **pas** `GEMINI_API_KEY`.

---

## 5. Étape 3 — Scripts de réparation déterministes sur CSV

Ces trois scripts importent directement les fonctions de normalisation et de vérification d'`assess.py` (ils doivent donc rester dans le même dossier qu'`assess.py` ou avec le dossier dans `PYTHONPATH`). Tous créent des sauvegardes `.bak_*` avant écriture et proposent `--dry-run`.

### 5.1 `fix_multi_occ_csv.py` (multi-occurrences dans un même acte)

```bash
python fix_multi_occ_csv.py --xml FICHIER.xml --csv FICHIER_INDEX_RESOLVED_v8.csv --dry-run
python fix_multi_occ_csv.py --xml FICHIER.xml --csv FICHIER_INDEX_RESOLVED_v8.csv
```

Utilise le texte TEI comme vérité terrain pour :
1. restaurer des lignes précédemment éliminées en `DUPE_RESOLVE` lorsque l'acte contient réellement des emplacements d'occurrences encore libres ;
2. libérer les renvois excédentaires (`FALSE_MULTIREF_CANDIDATE`) quand il y a plus de lignes CSV que d'occurrences textuelles distinctes ;
3. redistribuer des `citation_preuve` distinctes à chaque ligne légitime d'un même couple `(vedette, acte)`.

### 5.2 `repair_anchor_mismatch_matches.py` (réparation des preuves sur mots secondaires)

```bash
python repair_anchor_mismatch_matches.py \
  --pair FICHIER_INDEX_RESOLVED_v8.csv FICHIER.xml \
  [--allow-candidates] [--allow-global] --dry-run
```

Détecte via `_evidence_anchor_status` les lignes où `citation_preuve` / `gemini_mot` ne correspond qu'à un mot secondaire de la vedette (titre, fonction, lien de parenté…) et non à son ancre principale :
- par défaut : cherche une vraie preuve de l'ancre **dans l'acte actuellement assigné** (mode le plus sûr) ;
- `--allow-candidates` : élargit aux autres actes listés dans `candidates` ;
- `--allow-global` : élargit à tout le XML (utile en audit, **risqué en écriture** sur les prénoms fréquents).

### 5.3 `apply_anchor_mismatch_fixes.py` (nettoyage conservateur)

```bash
python apply_anchor_mismatch_fixes.py FICHIER_INDEX_RESOLVED_v8.csv --mode safe --dry-run
```

Ne réaffecte pas d'acte : vide `matched_act` et pose `confidence=ANCHOR_MISMATCH` sur les lignes qui échouent au contrôle d'ancre :
- `--mode safe` (défaut) : ne nettoie que si les mots secondaires matchés appartiennent à une liste fermée de mots faibles (`abbas`, `episcopus`, `filius`, `miles`, `ecclesia`, suffixes `-ensis`, etc.) ;
- `--mode all` : nettoie tous les `anchor_mismatch` (beaucoup plus agressif, à vérifier d'abord dans le rapport `--report`).

---

## 6. Étape 4 — Réinjection des `@target` dans les XML TEI

### 6.1 `apply_ref_targets_from_csv.py`

```bash
python apply_ref_targets_from_csv.py --dry-run
python apply_ref_targets_from_csv.py --only-csv HDPAR-index_INDEX_RESOLVED_v8.csv
```

Aligne les lignes du CSV sur les `<ref>` du XML selon trois stratégies :
- `keyed` : alignement exact par `(item_xml_id, ref_index, ref_n)` ;
- `commented-keyed` : décommente des `<ref>` mis en commentaire XML puis les aligne par clé ;
- `sequential` : alignement séquentiel par ordre d'apparition des `<ref>` numériques (utilisé lorsque les `item_xml_id` n'existaient pas lors de l'extraction).

Avant toute écriture, le script sauvegarde `<xml>.bak_ref_targets_<horodatage>` et interrompt l'opération sans rien écrire en cas d'erreur d'alignement.

> **Limitation importante** : les paires `(XML, CSV, mode)` sont actuellement codées en dur dans `main()` (`HDPAR-index.xml`, `SMAG-01.xml`, `SMPO-AB.xml`) et `ACT_ID_RE` n'accepte qu'une seule lettre en suffixe (voir [LIMITES_ET_BUGS_CONNUS.md](LIMITES_ET_BUGS_CONNUS.md#6-limites-de-apply_ref_targets_from_csvpy)).

### 6.2 Scripts spécialisés `HDPAR-HD.xml`

- `apply_act_ref_uncomment.py [--dry-run]` : matérialise dans `HDPAR-HD.xml` les renvois commentés `<!--, <ref n="911">911</ref>-->` en `<ref n="911" target="#HDPAR-HD_0911">911</ref>` si l'ancre existe, puis revérifie l'absence de cibles pendantes.
- `apply_censier_targets.py [--dry-run]` : pose `xml:id="HDPAR-HD_censier_pN"` sur chaque `<pb>` du censier et matérialise les renvois `type="censier"` en les recoupant avec `HDPAR-HD_INDEX_CENSIER_RESOLVED_v8.csv`.

---

## 7. Étape 5 — Vérification finale

Relancer `audit_index.py` sur le XML mis à jour et comparer les compteurs (`CIBLE_INEXISTANTE`, `PAGE_HORS_ACTE`, `NUMERO_ACTE_DIFFERENT`, `SANS_TARGET`) avec ceux de l'étape 0.

---

## 8. Documentation complémentaire historique (`docs/`)

Le dossier [docs/](docs/) conserve les analyses détaillées rédigées pendant le développement :
- [docs/explication_bug_multi_occ.md](docs/explication_bug_multi_occ.md) : décorticage pas-à-pas du problème multi-occurrences ;
- [docs/v8/03-resolve-reference.md](docs/v8/03-resolve-reference.md) : référence algorithmique de `resolve.py` v8 ;
- [docs/v8/04-assessment.md](docs/v8/04-assessment.md) : conception du module d'évaluation `assess.py` ;
- [docs/v8/06-conclusions.md](docs/v8/06-conclusions.md), [07-analyse-donnees.md](docs/v8/07-analyse-donnees.md), [08-analyse-resultats.md](docs/v8/08-analyse-resultats.md) : bilans expérimentaux sur les cartulaires pilotes.
