# Analyse des données — Inventaire des corpus TEI

*Date : 3 avril 2026*

## Vue d'ensemble

Le répertoire `Cartulaires/` contient **25 corpus** de cartulaires médiévaux encodés en TEI XML (28 fichiers XML, dont 4 sous-tomes NDP). Parmi ceux-ci, **17 possèdent une section d'index** exploitable par le pipeline et **8 n'en possèdent aucune**. Les 17 corpus avec index ont été intégralement traités (avril 2026) ; les résultats sont analysés dans [08-analyse-resultats.md](08-analyse-resultats.md).

## Inventaire complet

### Corpus avec index

| Corpus                        | Fichier XML                              | Sections | Items XML | Entrées extraites |
| ----------------------------- | ---------------------------------------- | :------: | :-------: | :---------------: |
| Cartulaire NDP (t. 4)         | `Cartulaire_NDP_4.xml` + tomes 1–3       |    25    |   7 401   |      17 962       |
| Chartes Saint-Magloire (t. 2) | `Chartes Saint-Magloire - Tome 2.xml`    |    25    |   3 187   |       9 418       |
| Chartes Saint-Magloire (t. 3) | `Chartes_Saint-Magloire_Tome3.xml`       |    24    |   3 924   |       8 528       |
| Chartres Notre-Dame           | `Chartres-N-D.xml`                       |    2     |   6 678   |       6 305       |
| Orléans Sainte-Croix          | `Orleans-S-Croix.xml`                    |    2     |   3 338   |       3 591       |
| Vaux-de-Cernay                | `Vaux-de-Cernay.xml`                     |    1     |   4 652   |       3 210       |
| Paris Saint-Merri             | `Paris-S-Merri.xml`                      |    1     |   2 287   |        728        |
| Delaforge (Saint-Antoine)     | `Cartulaire_Delaforge-Saint-Antoine.xml` |    1     |   1 694   |       3 831       |
| Saint-Leu-d'Esserent          | `S-Leu-d-Esserent.xml`                   |    1     |   1 597   |       1 703       |
| Montmartre                    | `Montmartre.xml`                         |    23    |    892    |       1 138       |
| Corbeil Saint-Spire           | `Corbeil-S-Spire.xml`                    |    3     |    919    |        792        |
| Port-Royal                    | `Port-Royal.xml`                         |    1     |    884    |        726        |
| Maintenon                     | `Maintenon.xml`                          |    2     |    765    |        226        |
| Epernon                       | `Epernon.xml`                            |    2     |    560    |        790        |
| Saint-Christophe-en-Halatte   | `S-Christophe-en-Halatte.xml`            |    1     |    554    |        430        |
| Roche                         | `Roche.xml`                              |    41    |    350    |       777 ²       |
| Saint-Gondon                  | `S-Gondon.xml`                           |    37    |    139    |        352        |

² Roche : 41 sections (lettres A–Y en deux blocs, noms + lieux). Les refs utilisent des chiffres romains (I, LXXXIV…) pointant vers des `target` d'actes ; 777 entrées extraites via le reverse-map `act_to_first_page` (v3 avril 2026). Les 18 refs manquants par rapport au fichier Maxime (795) sont des renvois internes ou des actes sans `<pb>`.

**Total : ~60 000 entrées extraites** (lignes CSV).

### Corrections d'extraction — 3 avril 2026

Trois bugs corrigés dans `extract_python.py` :

1. **Chartres-N-D — assignation des tomes** (7 314 → 6 305 lignes) : `infer_tome_from_text()` analysait le texte *avant* le `<ref>` mais pas le `ref_text` lui-même. Pour `<ref>II. 174</ref>`, le "II." restait invisible → tome par défaut t1. Fix : la détection du tome analyse d'abord le `ref_text`, puis repli sur le contexte précédent.

2. **Roche — extraction quasi-nulle** (2 → 777 lignes) : les refs utilisent des chiffres romains (`<ref target="#NDRC-AB_0002">II</ref>`) → `re.search(r"\d+")` ne trouvait rien → ligne ignorée. Fix : nouveau reverse-map `act_to_first_page` (acte → sa première page réelle), utilisé quand le `target` pointe vers un acte connu et que le `ref_text` ne contient aucun chiffre arabe.

3. **`load_acts_pages` — pad hardcodé** : les 3 appels internes à `make_page_code()` ignoraient le `--pad` CLI (pad=3 en dur). Fix : `load_acts_pages()` accepte un paramètre `pad=` propagé depuis le CLI.

Ajouts techniques :
- `parse_roman_numeral()` : parseur Roman → int complet (I..MMMCMXCIX)
- `act_to_first_page` : reverse-map et `act_prefixes` pré-calculés hors boucle (optimisation)

### Filtre des refs « numéro d'acte en gras » — 3 avril 2026

Dans les index de Saint-Magloire (tomes 2 et 3), chaque entrée contient des paires de `<ref>` :
- **`<ref>` avec `<hi rend="b">`** : numéro d'acte en gras (ex : `<ref target="#SMPA-AB-03_183" n="183"><hi rend="b">183</hi></ref>`)
- **`<ref>` normal** : numéro de page (ex : `<ref target="#SMPA-AB-03_183" n="183-419">419</ref>`)

La ref "acte en gras" est redondante : elle porte le même `@target` que la ref-page suivante, mais son texte est un numéro d'acte, pas une page. Statistiques :

| Tome | Total refs | Bold (acte) | Paired (filtrés) | Standalone (gardés) |
| ---- | ---------: | ----------: | ---------------: | ------------------: |
| T2   |     10 086 |       4 332 |            4 315 |                  17 |
| T3   |     15 918 |       6 354 |            6 351 |                   3 |

Fix dans `extract_python.py` : dans la boucle d'émission des refs, un `<ref>` contenant `<hi rend="b">` est sauté si la ref suivante a le même `@target` et n'est pas bold. Les 3+17 refs standalone (typiquement « passim ») sont conservées.

Impact : **seuls** Saint-Magloire T2 et T3 possèdent cette structure ; 0 régression sur les 11 autres corpus testés.

### Renommage Delaforge — 3 avril 2026

Fichier XML renommé :
- Avant : `Cartulaire_Delaforge-Saint-Antoine_AB_XXVIII_1010.xml`
- Après : `Cartulaire_Delaforge-Saint-Antoine.xml`

Motif : cohérence avec le nommage dans `Cartulaires-Maxime/Delaforge/`. Le script `run_all_resolutions.sh` et les chemins CSV ont été mis à jour en conséquence.

### Ajout Saint-Magloire Tome 2 — 3 avril 2026

Le corpus Saint-Magloire T2 (`Chartes Saint-Magloire - Tome 2.xml`) a été ajouté au script batch sous le nom `S-Magloire-T2`. L'extraction produit 9 418 lignes (après filtre bold). Le chemin corrigé dans le script tient compte des espaces et du tiret dans le nom de fichier.

### Corpus sans index

| Corpus                        | Fichier XML                       | Actes | Remarque                                                                                                           |
| ----------------------------- | --------------------------------- | :---: | ------------------------------------------------------------------------------------------------------------------ |
| Micy                          | `Micy.xml`                        |  372  | Pas d'index. 14 `<list>` internes aux actes (listes textuelles).                                                   |
| Morienval                     | `Morienval.xml`                   |  110  | Pas d'index. Seulement un « Tableau de répartition chronologique » (`<table>`).                                    |
| Paris Saint-Martin-des-Champs | `Paris-S-Martin-des-Champs.xml`   | 1 375 | Pas d'index. 2 `<list>` éditoriales (8 items).                                                                     |
| Pontoise Hôtel-Dieu           | `Pontoise-Hotel-Dieu.xml`         |  183  | Pas d'index. Aucun `<list>`.                                                                                       |
| Pontoise Saint-Martin         | `Pontoise-S-Martin.xml`           |  221  | Pas d'index. 3 `<list>` éditoriales (17 items).                                                                    |
| Saint-Germain-des-Prés        | `S-Germain-des-Pres_tomes1-2.xml` |  477  | Pas d'index. 1 `<list>` = mentions de licence (3 items).                                                           |
| Saint-Germain-en-Laye         | `S-Germain-en-Laye.xml`           |  26   | Pas d'index. 1 `<list>` = mentions de licence (3 items).                                                           |
| Val-Notre-Dame                | `Val-Notre-Dame.xml`              |  43   | Pas d'index. 1 `<list>` = mentions de licence (3 items). « TABLE CHRONOLOGIQUE DES CHARTES » encodée en `<table>`. |

## Méthodologie de détection

La détection des sections d'index est effectuée par `find_index_containers()` dans `extract_python.py` selon trois critères hiérarchiques :

1. **`div[@type='index']`**, **`div[@type='table']`**, **`div[@type='indexnominum']`** — détection directe par attribut TEI.
2. **`list[@type='index']`** — listes explicitement typées comme index, si pas déjà incluses dans un conteneur trouvé en (1).
3. **Fallback** : éléments `<group>` dont le `<head>` contient « INDEX » — recherche heuristique pour les encodages non standard.

Les 8 corpus sans index ne contiennent aucun de ces marqueurs. Les `<list>` présentes dans ces fichiers servent soit à la mention de licence du projet d'édition (3 items identiques dans 3 corpus), soit à des listes internes au texte des actes. Les « Tableaux de répartition chronologique » sont encodés en `<table>` TEI (non un index analytique).

## Conséquences pour le pipeline

Ces 8 corpus traversent le Stage 0 (extraction) sans erreur mais sans produire de CSV. Les Stages 1–3 sont automatiquement ignorés faute de données d'entrée. Ils pourraient être retirés de la liste des corpus dans `run_all_resolutions.sh` pour accélérer l'exécution du batch, mais leur présence ne cause aucun effet de bord.

## Comparaison Cartulaires (auto) vs Cartulaires-Maxime (référence)

*Analyse du 3 avril 2026, post-corrections extraction.*

### Tableau de synthèse

Clé de jointure = `(item_label, page_code)` quand les deux CSVs partagent le même schéma. Colonnes Δcand / Δtgt : nombre de lignes communes dont `candidates` ou `existing_target` diffèrent. M+ / A+ : lignes présentes uniquement chez Maxime / Auto.

| Corpus         | M rows | A rows | Common | Δcand | Δtgt |    M+ |    A+ | Verdict                   |
| -------------- | -----: | -----: | -----: | ----: | ---: | ----: | ----: | ------------------------- |
| Chartres-N-D   |  6 305 |  6 305 |  6 303 |     0 |    0 |     0 |     0 | ✅ Identique               |
| Maintenon      |    226 |    226 |    221 |     0 |    0 |     0 |     0 | ✅ Identique               |
| Montmartre     |  1 138 |  1 138 |  1 136 |     0 |    0 |     0 |     0 | ✅ Identique               |
| Vaux-de-Cernay |  3 210 |  3 210 |  3 201 |     0 |    0 |     0 |     0 | ✅ Identique               |
| Port-Royal     |    726 |    726 |    724 |     0 |    0 |     0 |     0 | ✅ Identique               |
| S-Christophe   |    430 |    430 |    430 |     0 |    0 |     0 |     0 | ✅ Identique               |
| Orléans        |  3 591 |  3 591 |  3 585 |     0 |    0 |     0 |     0 | ✅ Identique               |
| Corbeil        |    792 |    792 |    792 |   648 |    0 |     0 |     0 | ✅ cand. naïfs Maxime ¹    |
| S-Leu          |  1 715 |  1 703 |  1 697 | 1 650 |    0 |    12 |     0 | ✅ cand. naïfs Maxime ¹    |
| NDP4           | 18 263 | 17 962 |      — |     — |    — |     — |     — | ✅ quasi-identique ²       |
| S-Gondon       |    401 |    352 |      — |     — |    — |     — |     — | ↕ encodage incompatible ³ |
| Roche          |    795 |    777 |    184 |   184 |   60 |   603 |   526 | ↕ encodage incompatible ³ |
| Delaforge      |  2 150 |  3 831 |      — |     — |    — |     — |     — | ↕ encodage incompatible ³ |
| St-Magloire T2 |  5 643 |  9 418 |  2 626 |     0 |    1 | 2 760 | 5 129 | ↕ labels divergents ⁴     |
| St-Magloire T3 |  9 194 |  8 528 |      — |     — |    — |     — |     — | ↕ schéma diff ⁴           |
| Paris-S-Merri  |      — |    728 |      — |     — |    — |     — |     — | Auto-only                 |
| Epernon        |      — |    790 |      — |     — |    — |     — |     — | Auto-only                 |

### Catégorie 1 — Candidates seulement (Corbeil, S-Leu) → Auto supérieur ¹

Même nombre de lignes, mêmes `existing_target`, mais la colonne `candidates` diffère.

**Maxime** utilise un matching naïf **numéro de page = identifiant d'acte** :
- `page_code = t1_p058` → `candidates = SSCO-AB_0058` (suffixe = n° de page)
- Toujours 1 seul candidat (Corbeil : 752/792 ont 1 candidat ; S-Leu : 1 697/1 697)

**Auto** résout via la table `load_acts_pages()` qui mappe chaque page aux actes réellement présents :
- `page_code = t1_p058` → `candidates = SSCO-AB_0044 SSCO-AB_0045` (les vrais actes couvrant cette page)
- Fournit 1 à 3 candidats selon le chevauchement page/acte

Le candidat Maxime est incorrect par construction (c'est le numéro de page déguisé en ID d'acte). L'Auto fournit les vrais actes, ce que `resolve.py` attend en entrée.

**S-Leu** a en plus 12 entrées M-only (sous-entrées comme « Crépy, Seigneurs de : Hugues… ») — différence de découpage des labels, négligeable.

**Décision : on conserve l'Auto** pour Corbeil et S-Leu.

### Catégorie 2 — NDP4 : quasi-identique après normalisation → Auto supérieur ²

Le CSV Maxime utilise un schéma ancien (colonnes `row_index`, `confidence`, `quality`, `unresolved_mode`… — pas de `page_code`), rendant la jointure directe impossible. Analyse par label :

**Jointure case-insensitive sur `item_label`** :

| Métrique                        | Valeur |
| ------------------------------- | -----: |
| Labels communs                  |  6 646 |
| Labels M-only                   |     68 |
| Labels A-only                   |      0 |
| Labels communs, mêmes candidats |  6 471 |
| Labels communs, Δ candidats     |    175 |

**3 sources de divergence, toutes expliquées :**

1. **Casse des chiffres romains (188 labels)** — Auto : `Celestinus papa III` ; Maxime : `Celestinus papa iii`. 100% des 188 labels « A-only » (en jointure case-sensitive) se retrouvent chez Maxime en mettant les romains en minuscule. L'Auto préserve la casse du XML source (`<hi>III</hi>`).

2. **68 labels M-only, tous à candidates vides** — `candidates=''`, `match_method=EXISTING`. Ce sont des entrées d'index sans aucun `<ref>` pointant vers un acte. Maxime conservait ces lignes vides, Auto les filtre (pas de ref → pas de ligne CSV).

3. **175 labels communs avec +233 lignes chez Maxime** — Les lignes supplémentaires Maxime ont toutes `candidates=''`. Ex : `Abonnamentum talliæ` Auto=12 rows, Maxime=15 (les 3 extras ont cand vide). Même cause que le point 2 : Maxime conserve des refs sans candidat.

**Total Δ = 301 lignes** Maxime en plus, **toutes à candidats vides** (inutiles pour `resolve.py`).

**Décision : on conserve l'Auto** — pas de lignes vides inutiles, casse `III` fidèle au XML.

### Catégorie 3 — Encodage page_code incompatible (S-Gondon, Roche, Delaforge) → Auto supérieur ³

Les `<pb>` du XML n'ont pas de `xml:id`, seulement un attribut `n` entier. La divergence vient de l'encodage de ce `n` en `page_code` :

| Corpus    | Auto (`page_code`)            | Maxime (`page_code`)         | Cause                                                                   |
| --------- | ----------------------------- | ---------------------------- | ----------------------------------------------------------------------- |
| S-Gondon  | `t1_p011` (page 11)           | `t1_p1011` (page 11+1000)    | Maxime a ajouté un offset 1000 au n° de page                            |
| Roche     | `t1_p003`                     | `t1_p002`                    | Décalage off-by-one ; quelques codes 4-chiffres Maxime (`t1_p1001`)     |
| Delaforge | `t1_p076` (339 PCs, 0-padded) | `t1_p1` (40 PCs, non-padded) | Granularité radicalement différente (Auto ~11 entrées/page, Maxime ~54) |

**S-Gondon** : même après normalisation du page_code (−1000), seulement 32% des labels Maxime correspondent à un label Auto (prefix-match). Cause : Maxime tronque les qualificatifs (`Albanensis`), Auto conserve le texte complet du `<rs>` (`Albanensis, episc. Richardus legatus apostolicæ sedis`).

**Delaforge** : 0 page_code en commun. Maxime n'a que 40 codes de page distincts vs 339. L'extraction sous-jacente est fondamentalement différente.

**Roche** : 79 page_codes communs sur 82 (Auto) / 100 (Maxime). Les pages sont décalées d'une unité pour un même label.

**Conclusion** : ces 3 CSV Maxime ont été produits par une version antérieure/différente de l'extraction. La réconciliation automatique est impossible.

**Décision : on conserve l'Auto** pour ces 3 corpus — encodage correct, labels complets, table page→actes réelle.

### Catégorie 4 — Labels divergents (St-Magloire T2/T3) ⁴

**St-Magloire T2** (même schéma `page_code`) : 605 page_codes identiques entre Auto et Maxime, mais seulement 1 180 labels communs sur ~2 500 uniques de chaque côté. Auto produit presque 2× plus de lignes (9 418 vs 5 643). Le découpage des entrées d'index (granularité des `<rs>`) est interprété différemment.

**St-Magloire T3** (schéma Maxime ancien : `row_index`, `confidence`…) : 2 286 labels communs, 745 M-only, 1 430 A-only. Même divergence de découpage des labels.

### Bilan final

| Catégorie                   | Corpus                                                                                 | Décision   |
| --------------------------- | -------------------------------------------------------------------------------------- | ---------- |
| ✅ Identiques (7)            | Chartres-N-D, Maintenon, Montmartre, Vaux-de-Cernay, Port-Royal, S-Christophe, Orléans | Identiques |
| ✅ Cand. naïfs Maxime (2)    | Corbeil, S-Leu                                                                         | **Auto**   |
| ✅ Quasi-identique (1)       | NDP4                                                                                   | **Auto**   |
| ↕ Encodage incompatible (3) | S-Gondon, Roche, Delaforge                                                             | **Auto**   |
| ↕ Labels divergents (2)     | St-Magloire T2, St-Magloire T3                                                         | **Auto** ⁵ |
| — Auto-only (2)             | Paris-S-Merri, Epernon                                                                 | **Auto**   |

⁵ Pour St-Magloire T2/T3, l'Auto capture l'intégralité des `<ref>` de l'index (après filtre bold), avec les labels complets. La divergence avec Maxime provient d'un découpage différent des entrées d'index, pas d'une erreur d'extraction.

**Conclusion globale** : pour les 17 corpus avec index, l'extraction Auto est systématiquement préférable ou identique à la référence Maxime. Les CSV Maxime divergents proviennent de versions antérieures du code d'extraction avec des conventions d'encodage différentes (page_code, label tronqué, candidats naïfs). On utilise exclusivement les CSV Auto pour la suite du pipeline (Stage 1–3).
