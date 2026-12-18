# Limites et bugs connus (passation technique)

Ce document recense de manière honnête les **bugs complexes, effets de bord et limites structurelles** qui subsistent dans la chaîne `resolve.py` / `assess.py` et ses scripts compagnons. Plusieurs de ces problèmes touchent à la fois l'architecture du pipeline et la réalité philologique/OCR des éditions TEI : ils ne se règlent pas par un simple correctif cosmétique.

---

## 1. Multi-occurrences d'une même vedette dans un même acte

**Gravité : élevée — problème architectural non résolu à la source**  
**Analyse complète :** [docs/explication_bug_multi_occ.md](docs/explication_bug_multi_occ.md)

### Le symptôme
Dans un index de cartulaire, une même entrée peut légitimement contenir deux renvois distincts qui pointent vers le **même acte** (par exemple un acte long à cheval sur deux pages `42` et `43`, ou un personnage mentionné deux fois dans un même acte, ou dans le texte puis dans une note).

### Pourquoi ça casse
1. **`resolve.py` (`find_occurrence`, l. 2493) est sans mémoire** : il cherche toujours la *meilleure* (ou première) occurrence du nom dans l'acte, sans savoir qu'une autre ligne du CSV a déjà « consommé » cette occurrence. Deux lignes légitimes reçoivent donc exactement la **même `citation_preuve`**.
2. **Les gardes d'`assess.py` peuvent court-circuiter la détection** :
   - `_same_act_group_split` (l. 2582) ne regroupe pas toujours ensemble des renvois portant des pages différentes ;
   - `dedup_same_citation_same_mot` (l. 3325) peut laisser passer la duplication dès lors que le texte contient au moins autant de mentions que de lignes (`text_mentions >= total_on_act`), sans pour autant demander au LLM « la deuxième occurrence » ni attribuer une preuve distincte à chaque ligne.
3. À l'inverse, lorsqu'un premier passage a éliminé à tort une deuxième ligne en `DUPE_RESOLVE`, la retrouver proprement suppose de recompter les occurrences distinctes dans le texte TEI.

### Contournement actuel et ses limites
- Exécuter `fix_multi_occ_csv.py` après `resolve.py` / `assess.py` (et/ou `assess.py --preflag-only` avant évaluation LLM) pour redistribuer les citations distinctes et restaurer les slots libres.
- **Limite** : cette réparation repose sur `collect_all_distinct_evidence` (matching de formes textuelles). Quand le nom apparaît dans l'acte sous une forme latine très éloignée de la vedette française, le comptage déterministe ne voit pas toutes les occurrences.
- **Ce qu'il faudrait pour un vrai correctif** : rendre l'affectation dans `resolve.py` consciente des **occurrences individuelles** (ou au minimum des couples `(acte, page)` / `(acte, span_offset)`), et non des seuls identifiants d'actes.

---

## 2. Sauts de page `<pb>` mal placés dans les TEI et contexte LLM tronqué

**Gravité : élevée — source majeure de faux `1/5` / `NO_MATCH`**

### Le symptôme
Sur certains cartulaires (constaté massivement sur `CGPA-RE`, où plus de 1 700 liens notés `1/5` par `assess.py` contenaient en réalité bien la vedette dans l'acte complet), le LLM rejette à tort des liens parfaitement valides.

### Cause technique
Dans `assess.py` (l. 188–189) :
```python
def _context_for_page(act: dict, page: str) -> str:
    return act.get("page_texts", {}).get(page) or act["text"]
```
Dès qu'un acte contient une tranche de texte associée au numéro de page demandé, **`assess.py` n'envoie au LLM que cette tranche entre deux `<pb>`**, et non l'acte complet. Or, dans les XML TEI issus d'éditions du XIXe siècle :
- des `<pb>` sont mal positionnés (notamment dans les listes de témoins/souscriptions imprimées sur plusieurs colonnes) ;
- les appels de notes renvoyant à « p. N, n. » se trouvent souvent juste avant le `<pb n="N"/>` (donc rattachés à la page `N-1`) ;
- des éditions découpent un acte sur deux pages avec un décalage de `±1` page par rapport à l'index.

Le LLM ne voit tout simplement pas la mention du personnage dans le fragment qu'on lui envoie et conclut à un faux lien (`1/5`, `NO_MATCH`).

### Précaution
- Ne jamais appliquer automatiquement une suppression massive de liens sur la foi des notes `1/5` d'`assess.py` sans vérifier d'abord si la vedette figure dans l'acte complet (ou sur la page `N±1`) et sans examiner le taux de `PAGE_ACTE_PLUS_MOINS_1` dans `audit_index.py`.
- Utiliser `--review-pages` ou un contrôle sur le texte complet de l'acte avant d'écarter des liens.

---

## 3. Faux positifs du prétraitement `FALSE_MULTIREF` / `MULTIREF_NO_MENTION`

**Gravité : élevée — risque d'effacement de liens valides lors d'une réécriture CSV**

### Cause technique
Dans `assess.py`, `flag_false_multirefs` (l. 3469) et `dedup_best_act_collisions` / `dedup_same_citation_same_mot` s'appuient sur `_count_label_mentions_in_act` (l. 3004), un comptage heuristique de chaînes dans le texte de l'acte.

Ce comptage échoue régulièrement face à la langue médiévale et à l'OCR :
- formes latines fléchies ou abrégées (`Guillelmus` / `Willelmi` / `G.`, `Radulfus` / `Raoul`, `Aegidius` / `Gilles`) ;
- vedettes d'index en français moderne face à des actes en latin ;
- variantes graphiques médiévales et coquilles OCR (ex. `Apo` vs `Ado`).

Quand le compteur trouve `0` ou `1` mention alors que l'acte en contient réellement davantage (sous d'autres formes), le script peut marquer des lignes `FALSE_MULTIREF` et **vider `matched_act`** lors de la fusion `merge_results_into_source_csv` (l. 4192).

### Précautions
- Toujours lancer `assess.py` avec `--report-only` en premier passage pour inspecter ce qui serait modifié.
- Conserver systématiquement une copie intacte du CSV source avant toute exécution d'`assess.py` sans `--report-only`.
- Surveiller le taux de lignes basculées en `FALSE_MULTIREF` / `UNRESOLVED` après chaque passe et contrôler les vedettes françaises ou latines courtes.

---

## 4. Appariements sur mots secondaires (« anchor mismatch »)

**Gravité : moyenne — partiellement atténuée par des garde-fous**

### Le symptôme
Pour une vedette comme `Anselme, évêque de Beauvais` ou `Pierre, fils d'Étienne`, l'heuristique ou le LLM peut valider un acte uniquement parce que le mot secondaire (`episcopus`, `filius`, `abbas`, `ecclesia`, `miles`, un toponyme en `-ensis`, etc.) y apparaît, alors que le nom principal (`Anselme`, `Pierre`) en est totalement absent.

### État actuel et limites
- `assess.py` intègre `_evidence_anchor_status` (l. 905) et deux scripts de post-traitement dédiés existent (`repair_anchor_mismatch_matches.py` et `apply_anchor_mismatch_fixes.py`).
- **Limite** : en `--mode all` ou `--allow-global`, ces scripts peuvent produire respectivement des faux nettoyages (si l'ancre existe sous une forme latine imprévue) ou des réaffectations hasardeuses (sur les prénoms très courants comme `Adam`, `Petrus`, `Guillelmus`). En pratique, seul `--mode safe` (pour nettoyer) ou la réparation **dans l'acte courant** (par défaut dans `repair_anchor_mismatch_matches.py`) sont sûrs sans relecture humaine.

---

## 5. Bug de `resolve.py --extract-only`

**Gravité : moyenne — piège ergonomique et extraction imparfaite**

1. **`--csv-out` ignoré** : dans `resolve.py` (l. 4375–4380), lorsque `--extract-only` est activé, le script écrit toujours `<dossier_du_xml>/<xml_stem>_INDEX_EXTRACTED_v8.csv` et retourne immédiatement sans tenir compte de `--csv-out`.
2. **Troncatures occasionnelles de vedettes** : l'extraction intégrée de `resolve.py` peut rogner le début de certaines vedettes selon la ponctuation/structure des `<item>` (ex. `pater` → `ater`). Vérifier toujours un échantillon de `item_label` dans le CSV extrait, ou utiliser `extract_python.py` puis fournir le CSV nettoyé via `--csv-in`.

---

## 6. Limites de `apply_ref_targets_from_csv.py`

**Gravité : moyenne — à adapter avant usage sur d'autres cartulaires**

1. **Paires XML/CSV codées en dur** : dans `main()` (l. 352–365), le script ne traite que les quatre paires locales `HDPAR-index.xml`, `SMAG-01.xml` et `SMPO-AB.xml` (normal + géographique). Pour tout autre cartulaire, il faut soit importer `process_pair(...)`, soit paramétrer `main()`.
2. **Regex `ACT_ID_RE` trop restrictive** : à la ligne 29 :
   ```python
   ACT_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9-]*_\d+[A-Za-z]?$")
   ```
   Elle n'autorise qu'**une seule lettre** après le numéro d'acte. Les identifiants de type `*_0155bis` ou `*_0156ter` sont donc silencieusement considérés comme invalides (`desired_target` renvoie `""`) et leurs `@target` ne sont pas injectés (ou sont effacés !). Il faut étendre la regex (ex. `(?:[A-Za-z]|bis|ter|quater)?`) si le corpus contient ce type d'`xml:id`.
3. **Fragilité du mode `sequential`** : l'alignement par ordre d'apparition des `<ref>` numériques suppose que le XML n'a subi aucun ajout/suppression de `<ref>` depuis l'extraction du CSV. Privilégier autant que possible le mode `keyed` (avec `item_xml_id` + `ref_index` + `ref_n`).

---

## 7. Hétérogénéité structurelle des index selon les cartulaires

**Gravité : structurelle — explique l'absence de solution « universelle »**

D'un cartulaire à l'autre (et parfois au sein d'un même volume), les conventions d'indexation changent radicalement :
- index renvoyant à des **numéros de page** (ex. `CGPA-RE`, `SMPO`) ;
- index renvoyant à des **numéros d'acte** (`@n` romain ou suffixe d'`xml:id`) ;
- index mixtes combinant actes et sections particulières (ex. censier `C 484` dans `HDPAR-HD`, appendices, introductions en chiffres romains) ;
- éditions où le chiffre visible dans `<ref>` correspond au numéro d'acte alors que l'attribut `@n` porte un numéro de page (ou inversement, cas rencontré sur `NDVC`) ;
- renvois multi-tomes (`t. II, p. 143`) ou renvois multiples implicites (`p. 42, n. 1`).

**Conséquence** : aucun passage aveugle de `resolve.py` ne doit être lancé sans avoir d'abord diagnostiqué l'édition avec `audit_index.py` et vérifié manuellement une dizaine d'entrées d'index face au texte TEI.

---

## 8. Asymétrie des backends LLM entre `resolve.py` et `assess.py`

**Gravité : moyenne — source classique d'erreur au premier lancement**

- Dans **`resolve.py`** (`get_client()`, l. 2403–2412), `--backend gemini` utilise **Google AI Studio** avec la variable d'environnement `GEMINI_API_KEY`.
- Dans **`assess.py`** (`_make_gemini_client()`, l. 75–122), `--backend gemini` utilise **Google Cloud Vertex AI** (`USE_VERTEX_AI = True`, `VERTEX_PROJECT = "cartulaire"`, `VERTEX_LOCATION = "global"`). Il n'existe pas d'option `--no-vertex` en CLI : sans projet GCP valide et credentials ADC (`gcloud auth application-default login`), `--backend gemini` échoue dans `assess.py`.
- Pour un fonctionnement homogène entre les deux scripts sans compte GCP, utiliser `--backend ilaas` (avec `ILAAS_API_KEY`) ou `--backend vllm`.

---

## 9. Qualité OCR des index imprimés, noms courts et coquilles d'origine

**Gravité : irréductible automatiquement**

- **Confusions OCR classiques sur les chiffres** (notamment polices elzéviriennes du XIXe siècle) : `2 ↔ 9`, `4 ↔ 7`, `3 ↔ 8`, `1 ↔ 7`. `audit_index.py` en repère une partie via `NUMERO_DECROISSANT`, mais une erreur qui préserve l'ordre croissant passe inaperçue.
- **Vedettes corrompues par l'OCR** : un nom tronqué ou déformé empêche à la fois l'heuristique et le comptage de preuves de reconnaître l'entrée.
- **Noms très courts (≤ 3 caractères)** : ex. `Ado`, `Ivo`, `Odo`, `Ugo`, `Aix`, `Eu` — génèrent beaucoup de faux positifs en recherche floue ou sous-chaîne si les frontières de mots ne sont pas strictement contrôlées.
- **Erreurs présentes dans l'édition imprimée elle-même** : certains renvois d'index papier pointent vers une page ou un acte où l'entrée ne figure tout simplement pas ; aucun algorithme ne peut « inventer » une correspondance exacte sans décision éditoriale.

---

## 10. Dictionnaire `latin_french_equiv.json` et scripts historiques exclus

### Dictionnaire `latin_french_equiv.json`
- `resolve.py` (l. 372–409) charge à l'import `latin_french_equiv.json` (~31 Mio, 467 695 entrées), inclus à la racine du dépôt.
- **Point d'attention** : ce chargement se fait **au niveau module dès l'import** (avant le parsing des arguments CLI), ce qui ajoute quelques secondes à chaque lancement de `resolve.py` (y compris `python resolve.py --help`). De plus, le dictionnaire contient de nombreuses formes historiques issues d'extractions automatiques (dont certaines bruyantes ou contextuelles) : il aide sur les paires *vedette française ↔ texte latin* mais ne remplace pas la vérification des formes fléchies rares.
- Si vous supprimez ou déplacez ce fichier, `resolve.py` continue de fonctionner en se repliant sur ses 41 équivalences codées en dur.

### Anciens scripts volontairement exclus de ce dépôt
Pour éviter qu'ils ne soient relancés par erreur, plusieurs scripts expérimentaux ou obsolètes ont été **volontairement écartés** de ce dépôt :
- **`explode_composite_items.py`** : découpait naïvement les entrées d'index sur les `;`, y compris à l'intérieur des parenthèses, produisant des milliers d'items artificiels invalides ;
- **`7.py`** : mettait brutalement en commentaire XML tous les `<ref>` non résolus ;
- **scripts d'arbitrage ponctuels** (`resout_non_resolus.py`, `cibles_inexistantes.py`) qui dépendaient d'une bibliothèque temporaire locale non versionnée.
