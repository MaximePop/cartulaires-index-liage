# Bugs multi-occurrences et corrections apportées au pipeline

## Contexte général

Le projet construit un index numérique pour des cartulaires médiévaux encodés en XML (TEI). Chaque entrée d'index (par exemple *"Renaud, abbé"*) est liée à un ou plusieurs actes dans le texte via un attribut `@target` sur les balises `<ref>`. Le pipeline tient en trois scripts :

1. **`extract_python.py`** — lit le XML et extrait les entrées d'index dans un CSV (1 ligne = 1 `<ref>`).
2. **`resolve.py`** (anciennement `python8.py`) — pour chaque entrée, trouve l'acte correspondant via l'algorithme hongrois, localise le mot exact dans le texte de l'acte, et enregistre une *citation-preuve*.
3. **`assess.py`** — vérifie et corrige les attributions via un LLM (Gemini), puis injecte les `@target` dans le XML.

---

## Bug 1 — `find_occurrence` renvoyait la même citation pour deux occurrences distinctes

### La situation

Prenons un personnage — **Renaud** — qui apparaît **deux fois** dans le même acte, à deux endroits bien distincts :

```
… achat de terres par Renaud … [position 120]
… témoins : Renaud, abbé de … [position 580]
```

L'index du cartulaire contient **deux `<ref>` séparées** pour cet acte (deux pages différentes dans le cartulaire imprimé, ou deux sous-entrées dans l'index).

### Ce que `resolve.py` faisait

1. L'algorithme hongrois assigne correctement les **deux** entrées au **même acte** — c'est juste, elles y sont toutes les deux.
2. Pour chaque paire `(entrée, acte)`, il appelle `find_occurrence` pour extraire une citation-preuve.
3. **Problème** : `find_occurrence` n'a aucune mémoire des appels précédents. Elle cherche toujours la **meilleure** occurrence — et comme les deux entrées ont le même label, elle renvoie à chaque fois le **même passage** (position 120).

### Résultat dans le CSV

| Entrée d'index | Acte attribué | `citation_preuve` |
|---|---|---|
| Renaud (entrée A) | NDMA-act-042 | *"… achat de terres par **Renaud** …"* |
| Renaud (entrée B) | NDMA-act-042 | *"… achat de terres par **Renaud** …"* |

L'entrée B devrait pointer sur *"… témoins : **Renaud**, abbé …"*. Elle avait la bonne attribution d'acte, mais la mauvaise citation.

---

## Pourquoi `assess.py` n'a pas rattrapé ce bug

`assess.py` avait deux gardes contre les doublons, mais toutes les deux contournaient le problème sans le résoudre.

### Garde 1 — pages différentes (`_same_act_group_split`)

```python
# assess.py
if len(set(p for p in pages if p)) > 1:
    return set(idxs), [], None  # multi-ref légitime → on ne touche à rien
```

Quand les deux `<ref>` pointent vers des **pages différentes** du cartulaire (cas typique), la fonction les déclare *multi-ref légitimes* et ne fait rien. Les deux lignes survivent avec la même citation identique, sans aucune alarme.

### Garde 2 — re-assessment circulaire (`dedup_same_citation_same_mot`)

Quand les pages étaient identiques, `preprocess_resolve_dupes` détectait bien le doublon et vidait la ligne perdante → `UNRESOLVED`. Mais ensuite :

1. `assess.py` ré-évalue la ligne UNRESOLVED en mode global search.
2. Il retrouve le même acte (logique — l'entité y est vraiment).
3. `find_occurrence` retourne la **même** occurrence (toujours la meilleure).
4. On se retrouve de nouveau avec deux lignes, même acte, même citation.

`dedup_same_citation_same_mot` intervient alors, mais a ce garde-fou :

```python
# assess.py
text_mentions = _count_label_mentions_in_act(raw_label, act_data["text"])
if text_mentions >= total_on_act:
    continue  # "multi-ref légitime" → skip du dédoublonnement
```

Il compte 2 occurrences de "Renaud" dans l'acte, `total_on_act = 2` → `2 >= 2` → **skip**. Il conclut correctement "c'est un multi-ref légitime" — mais ne fait rien pour corriger le fait que les deux citations pointent vers le **même passage**.

### Le problème fondamental

`assess.py` peut détecter *qu'il y a* un doublon, mais il ne peut que **vider** la ligne perdante et espérer qu'une re-assignation trouve un acte différent. Il n'a aucun moyen de dire : "c'est bien le même acte, mais cherche la *deuxième* occurrence du mot dans le texte." `find_occurrence` ne reçoit jamais l'information "la position X est déjà prise".

---

## Bug 2 — faux multi-refs : `matched_act` erronément conservé

Ce bug est le cas inverse. Quand **une seule occurrence** du mot existe dans l'acte mais que deux entrées d'index revendiquaient le même acte, `assess.py` détectait bien la dupe et vidait la ligne perdante (`DUPE_RESOLVE` → `matched_act = ""`). C'est correct.

Mais dans certains cas, la logique de détection était court-circuitée par la garde des pages différentes (Garde 1 ci-dessus) : deux entrées avec des pages différentes → déclarées multi-ref légitimes → toutes les deux gardées avec le même acte → le `@target` dans le XML était injecté deux fois vers le même acte, alors qu'une seule occurrence textuelle existait.

Le correctif : `flag_multi_occ_citations.py` vérifie explicitement, **après** la résolution, si le nombre d'occurrences réelles dans l'acte justifie le nombre de claimants, indépendamment des pages. Si le mot n'apparaît qu'une seule fois, la deuxième ligne est vidée (`matched_act` effacé).

---

## Le correctif complet

### Étape 1 — `flag_multi_occ_citations.py` : détecter les deux cas

Ce script parcourt tous les CSV résolus et identifie :

**Cas A** — même `(item_label, matched_act, citation_preuve)` alors que le mot apparaît **plusieurs fois** dans l'acte (séparations ≥ 300 caractères) → bug 1 : mauvaises citations.

```
confidence = SAME_CITE_MULTI_OCC
```

**Cas B** — lignes `DUPE_RESOLVE` dont l'acte original contient **plusieurs occurrences** → elles avaient été vidées à tort par assess.

```
confidence = DUPE_RESOLVE_MULTI_OCC  (matched_act restauré)
```

**Cas implicite** — lignes où le mot n'apparaît **qu'une seule fois** dans l'acte mais deux entrées le revendiquent → la deuxième est correctement laissée vide (`matched_act = ""`).

### Étape 2 — `assess.py` sur les lignes marquées

`assess.py` est relancé uniquement sur les lignes `SAME_CITE_MULTI_OCC` et `DUPE_RESOLVE_MULTI_OCC`. Le LLM distingue les deux occurrences textuelles et attribue à chacune la bonne citation. Les corrections sont enregistrées dans :

```
multi_occ_to_reassess_assessment.txt
```

Quelques liaisons d'acte ont changé à cette étape : des entrées qui pointaient vers un acte via une mauvaise citation en sont reparties vers le bon acte (ou vers un acte différent dont la citation était réellement distincte).

### Étape 3 — `apply_multi_occ_targets_deterministic.py` : injection dans le XML

Une fois les CSV corrigés, les `@target` sont injectés dans les `<ref>` du XML. Le mot **déterministe** est central ici.

**Le problème sans précaution** : plusieurs `<ref>` dans le XML peuvent correspondre aux mêmes critères `(item_label, page)`. Sans ordre garanti, on risque d'appliquer deux fois le même target, ou de sauter une `<ref>`.

**La solution — files FIFO** : le script balaie le XML dans l'ordre du document et collecte les `<ref>` candidates dans des `deque`. Il fait de même avec les lignes CSV dans leur ordre original. Ensuite chaque `<ref>` consomme exactement une ligne CSV via `popleft()` :

```python
hit = hit_queue.popleft()         # consomme la première <ref> disponible
hit.ref.set("target", wanted)     # injecte le bon @target
```

Si deux `<ref>` partagent le même `(item_label, page)`, elles reçoivent chacune une ligne différente du CSV, dans l'ordre du document. Plus aucun doublon, plus aucun saut.

---

## Résumé des trois cas et leur traitement final

| Situation | Comportement avant | Comportement après correction |
|---|---|---|
| Même acte, pages différentes, 2 occurrences réelles dans l'acte | Pages différentes → multi-ref légitime → **deux citations identiques survivent** ❌ | `flag_multi_occ_citations.py` marque `SAME_CITE_MULTI_OCC` → LLM attribue deux citations distinctes ✅ |
| Même acte, pages identiques, 2 occurrences réelles dans l'acte | DUPE_RESOLVE → re-assign → guard `text_mentions >= n` → **deux citations identiques survivent** ❌ | Même correction ✅ |
| Même acte, 1 seule occurrence dans l'acte | `DUPE_RESOLVE` → perdante vidée → UNRESOLVED | Inchangé ✅ |

---

## Flux complet

```
INDEX XML (2 <ref> "Renaud")
         │
         ▼
   extract_python.py
   → CSV : 2 lignes (entrée A, entrée B)
         │
         ▼
   resolve.py
   → Algorithme hongrois : les deux lignes → même acte (correct)
   → find_occurrence : les deux lignes → MÊME citation ❌
         │
         ▼
   assess.py (premier passage)
   → Garde "pages différentes" → multi-ref supposé légitime → rien ❌
   OU
   → DUPE_RESOLVE → re-assign → guard text_mentions → rien ❌
         │
         ▼
   flag_multi_occ_citations.py
   → Détecte : citations identiques + ≥2 occurrences réelles dans l'acte
   → Marque SAME_CITE_MULTI_OCC / restaure DUPE_RESOLVE_MULTI_OCC
   → Vide les matched_act où 1 seule occurrence réelle (faux multi-ref)
         │
         ▼
   assess.py (sur lignes marquées uniquement)
   → LLM attribue la bonne citation à chaque occurrence
   → Quelques liages d'acte corrigés
   → Résultats : multi_occ_to_reassess_assessment.txt ✅
         │
         ▼
   apply_multi_occ_targets_deterministic.py
   → Files FIFO : chaque <ref> XML consomme exactement 1 ligne CSV
   → @target injectés correctement dans le XML ✅
```
