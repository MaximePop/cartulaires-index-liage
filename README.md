# cartulaires-index-liage

Chaîne de scripts Python pour le **liage semi-automatique des index TEI vers les actes** des éditions de cartulaires (projets ÉLEC / ENC) : extraction des entrées d'index, résolution heuristique + LLM avec affectation globale (algorithme hongrois), évaluation/correction par LLM, réparations déterministes post-traitement, réinjection des attributs `@target` dans le XML TEI et audit de cohérence en lecture seule.

> **Avertissement important (passation)**
>
> Ce dépôt rassemble l'état de travail réel de la chaîne `resolve` / `assess` et de ses scripts compagnons. **Ce n'est pas un outil clé en main sans défaut** : plusieurs bugs complexes et limites structurelles restent ouverts (multi-occurrences dans un même acte, sauts de page `<pb>` mal placés qui tronquent le contexte vu par le LLM, faux positifs de `FALSE_MULTIREF`, hétérogénéité des conventions d'index d'un cartulaire à l'autre, asymétrie Gemini/Vertex AI, etc.).
>
> **Avant de lancer la chaîne en écriture sur un corpus**, lisez impérativement [LIMITES_ET_BUGS_CONNUS.md](LIMITES_ET_BUGS_CONNUS.md) et travaillez toujours sur une copie ou en mode `--dry-run` / `--report-only`.

---

## Vue d'ensemble de la chaîne

```text
  XML TEI (index + actes)
          │
          ▼  (0) Diagnostic préalable en lecture seule
     audit_index.py  ──► détermine si l'index renvoie à des pages ou à des n° d'acte
          │
          ▼  (1) Extraction & Résolution (heuristique + affectation hongroise + LLM optionnel)
     resolve.py      ──► *_INDEX_EXTRACTED_v8.csv  ──►  *_INDEX_RESOLVED_v8.csv
     (ou extract_python.py pour l'extraction / préparation TEI autonome)
          │
          ▼  (2) Évaluation qualité & correction par LLM (1–5)
     assess.py       ──► rapport *_assessment.txt (+ mise à jour du CSV sauf --report-only)
          │
          ▼  (3) Réparations déterministes post-traitement sur les CSV
     fix_multi_occ_csv.py              (redistribution multi-occurrences dans un même acte)
     repair_anchor_mismatch_matches.py (réparation des preuves matchant un mot secondaire)
     apply_anchor_mismatch_fixes.py    (nettoyage conservateur des faux appariements faibles)
          │
          ▼  (4) Réinjection des @target dans le XML TEI (avec sauvegarde .bak_*)
     apply_ref_targets_from_csv.py     (et scripts spécialisés HDPAR-HD si besoin)
          │
          ▼  (5) Contrôle final en lecture seule
     audit_index.py  ──► contrôle des cibles inexistantes, écarts de page/numéro, etc.
```

---

## Inventaire des fichiers du dépôt

### Cœur du pipeline
| Fichier | Rôle |
| --- | --- |
| `resolve.py` | **Étape 1** : extraction des renvois d'index TEI, scoring heuristique (fenêtre glissante, IDF, proximité de page, équivalences latin/français), scoring LLM optionnel (`--llm`), affectation globale hongroise (`scipy.optimize.linear_sum_assignment`), fallback global. |
| `assess.py` | **Étape 2** : évaluation par LLM (notes 1–5) et proposition de correction, exécution multi-workers, déduplication de collisions, détection `FALSE_MULTIREF`, modes `--report-only`, `--preflag-only`, `--review-pages` et `--global-search`. |
| `extract_python.py` | Extracteur/préparateur TEI autonome (injection d'`xml:id`, export CSV d'index, réinjection de `@target`). |
| `latin_french_equiv.json` | Dictionnaire d'équivalences latin ↔ français (~31 Mio, 467 695 entrées) chargé automatiquement au démarrage par `resolve.py`. |

### Réparations déterministes, réinjection XML et utilitaires
| Fichier | Rôle |
| --- | --- |
| `fix_multi_occ_csv.py` | Réparation déterministe des collisions multi-occurrences dans `*_INDEX_RESOLVED_v8.csv` à partir du texte XML réel (importe `assess.py`). |
| `repair_anchor_mismatch_matches.py` | Répare les lignes dont `citation_preuve` / `gemini_mot` n'a capturé qu'un mot secondaire (ex. *abbas*, *episcopus*) au lieu du mot-vedette (importe `assess.py`). |
| `apply_anchor_mismatch_fixes.py` | Variante conservatrice : vide et marque (`ANCHOR_MISMATCH`) les lignes dont la preuve ne repose que sur des mots faibles (importe `assess.py`). |
| `apply_ref_targets_from_csv.py` | Synchronise les `<ref target="#...">` dans le XML TEI à partir des CSV résolus (modes `keyed`, `commented-keyed`, `sequential`). Crée une sauvegarde `.bak_ref_targets_*`. |
| `audit_index.py` | Audit **en lecture seule** des liens index → actes d'un ou plusieurs fichiers TEI (détecte `CIBLE_INEXISTANTE`, `NUMERO_ACTE_DIFFERENT`, `PAGE_HORS_ACTE`, `NUMERO_DECROISSANT`, etc.). |
| `apply_act_ref_uncomment.py` | Script spécialisé `HDPAR-HD.xml` : décommente les références d'actes commentées dont l'ancre existe. |
| `apply_censier_targets.py` | Script spécialisé `HDPAR-HD.xml` : pose les ancres `<pb xml:id="HDPAR-HD_censier_pN">` et matérialise les renvois `type="censier"`. |
| `list_ilaas_models.py` | Liste les identifiants de modèles disponibles sur l'API universitaire ILaaS (`https://llm.ilaas.fr/v1`) via `ILAAS_API_KEY`. |

### Documentation
| Fichier | Contenu |
| --- | --- |
| [FONCTIONNEMENT.md](FONCTIONNEMENT.md) | Guide technique détaillé : options CLI, backends LLM, formats CSV, ordre d'exécution recommandé et cas particuliers. |
| [LIMITES_ET_BUGS_CONNUS.md](LIMITES_ET_BUGS_CONNUS.md) | **À lire en priorité** : inventaire honnête des 10 bugs complexes / limites structurelles qui restent à régler ou contourner. |
| [docs/explication_bug_multi_occ.md](docs/explication_bug_multi_occ.md) | Analyse détaillée du bug multi-occurrences (plusieurs `<ref>` d'une même vedette pointant vers le même acte). |
| [docs/v8/](docs/v8/) | Documentation d'architecture et analyses empiriques de la v8 (`03-resolve-reference.md`, `04-assessment.md`, `06-conclusions.md`, `07-analyse-donnees.md`, `08-analyse-resultats.md`). |

---

## Démarrage rapide

### 1. Prérequis et installation

Python 3.10+ recommandé.

```bash
git clone https://github.com/MaximePop/cartulaires-index-liage.git
cd cartulaires-index-liage
python -m venv .venv
# Windows (PowerShell) : .venv\Scripts\Activate.ps1
# Linux / macOS        : source .venv/bin/activate
pip install -r requirements.txt
```

> **Note sur `latin_french_equiv.json`** : le dictionnaire d'équivalences latin ↔ français (`latin_french_equiv.json`, ~31 Mio, 467 695 entrées) est inclus à la racine du dépôt et chargé automatiquement à l'import par `resolve.py` (ce qui ajoute quelques secondes au démarrage, même pour `--help`). En son absence, `resolve.py` se replie sur 41 équivalences codées en dur (voir [LIMITES_ET_BUGS_CONNUS.md](LIMITES_ET_BUGS_CONNUS.md#10-dictionnaire-latin_french_equivjson-et-scripts-historiques-exclus)).

### 2. Configurer le backend LLM (si utilisé)

Voir [.env.example](.env.example). **Ne jamais commiter de clé API.**

- **ILaaS (OpenAI-compatible, `https://llm.ilaas.fr/v1`)** — fonctionne de manière identique dans `resolve.py` et `assess.py` :
  ```bash
  # PowerShell : $env:ILAAS_API_KEY="votre_cle"
  # Bash       : export ILAAS_API_KEY="votre_cle"
  python list_ilaas_models.py
  ```
- **vLLM local** (`http://localhost:8000`) — passer `--backend vllm --vllm-url http://localhost:8000 --model <id>`.
- **Gemini** — **attention à l'asymétrie entre les deux scripts** :
  - `resolve.py --llm --backend gemini` utilise **Google AI Studio** via `GEMINI_API_KEY`.
  - `assess.py --backend gemini` utilise **Google Cloud Vertex AI** (authentification ADC `gcloud auth application-default login` + `--vertex-project <projet>` ; il n'utilise pas `GEMINI_API_KEY`).

### 3. Exemple de cycle minimal (sans écraser le XML)

```bash
# 0. Auditer d'abord les XML existants (lecture seule)
python audit_index.py /chemin/vers/corpus audit_initial.csv

# 1. Résolution purement heuristique (sans appel LLM, rapide)
python resolve.py --xml MON_CARTULAIRE.xml --csv-out MON_CARTULAIRE_INDEX_RESOLVED_v8.csv

#    (ou avec scoring LLM sur les cas ambigus via ILaaS)
python resolve.py --xml MON_CARTULAIRE.xml --llm --backend ilaas --model <id_modele>

# 2. Évaluation LLM sur un échantillon de 50 lignes SANS modifier le CSV (--report-only)
python assess.py --xml MON_CARTULAIRE.xml --csv MON_CARTULAIRE_INDEX_RESOLVED_v8.csv \
  --n 50 --backend ilaas --model <id_modele> --report-only

# 3. Diagnostic des collisions multi-occurrences et des anchor-mismatches (à blanc)
python fix_multi_occ_csv.py --xml MON_CARTULAIRE.xml --csv MON_CARTULAIRE_INDEX_RESOLVED_v8.csv --dry-run
python repair_anchor_mismatch_matches.py --pair MON_CARTULAIRE_INDEX_RESOLVED_v8.csv MON_CARTULAIRE.xml --dry-run
```

Pour le détail complet des options, des colonnes CSV et des précautions de réinjection XML, consultez [FONCTIONNEMENT.md](FONCTIONNEMENT.md) et [LIMITES_ET_BUGS_CONNUS.md](LIMITES_ET_BUGS_CONNUS.md).
