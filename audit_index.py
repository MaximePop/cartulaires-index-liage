"""Audit des liens index -> actes dans les TEI des cartulaires (lecture seule).

Chaque index renvoie soit à des pages (CGPA-RE), soit à des numéros d'acte (la plupart).
L'unité est déduite par fichier : celle que les @target existants respectent le plus souvent.
Contrôles par renvoi numérique d'une <list type="index"> :
  CIBLE_INEXISTANTE      @target vers un xml:id absent (du fichier et du corpus)
  CIBLE_AUTRE_FICHIER    @target vers un xml:id d'un autre fichier (index communs)
  CIBLE_DANS_INDEX       @target vers un élément de l'index lui-même
  NUMERO_ACTE_DIFFERENT  (unité numéro) le numéro du renvoi n'est pas celui de l'acte ciblé
  PAGE_HORS_ACTE         (unité page) la page n'est pas dans les pages de l'acte ciblé (au-delà de ±1)
  PAGE_ACTE_PLUS_MOINS_1 (unité page) écart d'une page (saut de page mal placé, note)
  RENVOI_SANS_ACTE       (unité numéro) renvoi non lié et aucun acte ne porte ce numéro
  SANS_TARGET            renvoi non lié
  NUMERO_DECROISSANT     numéro plus petit que le précédent dans une même suite (OCR probable)
  VEDETTE_ABSENTE        4 premières lettres de la vedette absentes du texte de l'acte (indicatif)
usage : audit_index.py <racine data> <sortie.csv> [fichier relatif ...]
"""
import csv
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from lxml import etree as ET

T = "{http://www.tei-c.org/ns/1.0}"
XID = "{http://www.w3.org/XML/1998/namespace}id"
STOP = set("de del du la le les et vel in ad pro cum sancti sancte sanctus sancta beate beata "
           "vide cf lege idem item etiam alias seu sive ejus eius saint sainte".split())
ROM = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
PARSER = ET.XMLParser(recover=True, huge_tree=True)


def fold(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    for a, b in (("æ", "e"), ("œ", "e"), ("ȩ", "e"), ("ae", "e"), ("oe", "e"), ("j", "i"), ("v", "u"),
                 ("y", "i"), ("w", "u"), ("th", "t"), ("ph", "f"), ("h", "")):
        s = s.replace(a, b)
    return s


def pnum(n):
    m = re.search(r"(\d+)\s*$", n or "")
    return int(m.group(1)) if m else None


def roman(n):
    v = 0
    for a, b in zip(n, n[1:] + " "):
        v += -ROM[a] if b != " " and ROM.get(b, 0) > ROM[a] else ROM[a]
    return v


def act_number(el, xid):
    n = (el.get("n") or "").strip().lower().rstrip(".")
    if re.fullmatch(r"\d+", n):
        return int(n)
    if n and re.fullmatch(r"[ivxlcdm]+", n):
        return roman(n)
    m = re.search(r"_(\d+)$", xid or "")
    return int(m.group(1)) if m else None


def head_word(item):
    sc = item.find(f".//{T}hi[@rend='sc']")
    txt = "".join(sc.itertext()) if sc is not None else "".join(item.itertext())
    for w in re.findall(r"[^\W\d_]{3,}", txt):
        f = fold(w)
        if f not in STOP:
            return w, f
    return "", ""


def own_refs_with_gaps(item):
    """renvois propres à l'item (pas ceux d'un sous-item) et texte qui précède chacun"""
    out, gap = [], item.text or ""

    def walk(node):
        nonlocal gap
        for ch in node:
            if not isinstance(ch.tag, str) or ch.tag == f"{T}item":
                gap += ch.tail or ""
                continue
            if ch.tag == f"{T}ref":
                out.append((ch, gap))
                gap = ch.tail or ""
                continue
            gap += ch.text or ""
            walk(ch)
            gap += ch.tail or ""
    walk(item)
    return out


def load(path):
    root = ET.parse(str(path), PARSER).getroot()
    span, cur = {}, None
    for ev, el in ET.iterwalk(root, events=("start", "end")):
        if not isinstance(el.tag, str):
            continue
        if ev == "start":
            if el.tag == f"{T}pb":
                p = pnum(el.get("n"))
                if p is not None:
                    cur = p
            i = el.get(XID)
            if i:
                span[i] = [cur, cur, el]
        else:
            i = el.get(XID)
            if i in span:
                span[i][1] = cur
    return root, span


def audit(path, rel, rows, summary, global_ids):
    root, span = load(path)
    lists = [l for l in root.iter(f"{T}list") if l.get("type") == "index"]
    if not lists:
        return
    idx_ids = {el.get(XID) for l in lists for el in l.iter() if isinstance(el.tag, str) and el.get(XID)}
    acts_by_num = Counter()
    for i, (s, e, el) in span.items():
        if el.tag == f"{T}text" and el.get("subtype") == "article":
            n = act_number(el, i)
            if n is not None:
                acts_by_num[n] += 1
    cache = {}

    def text_of(i):
        if i not in cache:
            cache[i] = fold(" ".join("".join(span[i][2].itertext()).split()))
        return cache[i]

    recs = []
    for l in lists:
        for item in l.iter(f"{T}item"):
            word, f = head_word(item)
            label = " ".join("".join(item.itertext()).split())[:140]
            prev = None
            for ref, gap in own_refs_with_gaps(item):
                shown = "".join(ref.itertext()).strip()
                m_acte = re.search(r"acte\s+(\d{1,4})", shown)
                vis = (shown if re.fullmatch(r"\d{1,4}", shown) else m_acte.group(1) if m_acte
                       else (ref.get("n") or "").strip())
                if not re.fullmatch(r"\d{1,4}", vis):
                    prev = None
                    continue
                num = int(vis)
                if re.search(r"[;—.(]|[^\W\d_]", gap) or m_acte:
                    prev = None
                iss, marks = [], []
                m_shown = re.search(r"\d+", shown)
                if re.fullmatch(r"\d{1,4}", (ref.get("n") or "")) and int(ref.get("n")) != num:
                    iss.append("REF_N_DIFFERENT_DU_TEXTE")
                if prev is not None and num < prev:
                    iss.append("NUMERO_DECROISSANT")
                prev = num
                tgt = (ref.get("target") or "").strip()
                first = ""
                if not tgt:
                    iss.append("SANS_TARGET")
                for t in tgt.split():
                    i = t.lstrip("#")
                    first = first or i
                    if t and not t.startswith("#"):
                        if re.fullmatch(r"\d+", t):
                            iss.append("CIBLE_SANS_DIESE")
                        continue
                    if i in span and i in idx_ids:
                        iss.append("CIBLE_DANS_INDEX")
                        continue
                    if i in span:
                        s, e, el = span[i]
                    elif i in global_ids:
                        s, e, el = global_ids[i]
                    else:
                        iss.append("CIBLE_INEXISTANTE")
                        continue
                    s0 = s if s is not None else 0
                    e0 = e if e is not None else 0
                    pg = "ok" if s0 <= num <= e0 else "pm1" if s0 - 1 <= num <= e0 + 1 else "ko"
                    m_id = re.search(r"_(\d+)[a-z]*$", i)
                    is_num = act_number(el, i) == num or (m_id is not None and int(m_id.group(1)) == num)
                    marks.append(("num" if is_num else "nonum", pg))
                    if i in span and f and len(f) >= 4 and f[:4] not in text_of(i):
                        iss.append("VEDETTE_ABSENTE")
                recs.append(dict(iss=iss, marks=marks, num=num,
                                 row=dict(fichier=rel, item=item.get(XID) or "", vedette=word, libelle=label,
                                          renvoi=num, cible=tgt,
                                          pages_cible=(f"{span[first][0]}-{span[first][1]}" if first in span else
                                                       f"{global_ids[first][0]}-{global_ids[first][1]}" if first in global_ids else ""))))
    allm = [m for r in recs for m in r["marks"]]
    by_num = sum(1 for m in allm if m[0] == "num")
    by_page = sum(1 for m in allm if m[1] == "ok")
    ok_any = sum(1 for m in allm if m[0] == "num" or m[1] == "ok")
    mode = "numero" if by_num >= by_page else "page"
    c = Counter()
    for r in recs:
        c["renvois"] += 1
        iss = list(r["iss"])
        for m in r["marks"]:
            # cohérent si le numéro est celui de l'acte OU une de ses pages (index mixtes : censier, géographique)
            if m[0] == "num" or m[1] == "ok":
                continue
            if m[1] == "pm1":
                iss.append("PAGE_ACTE_PLUS_MOINS_1")
            else:
                iss.append("NI_NUMERO_NI_PAGE")
        if mode == "numero" and "SANS_TARGET" in iss and acts_by_num and r["num"] not in acts_by_num:
            iss.append("RENVOI_SANS_ACTE")
        for k in set(iss):
            c[k] += 1
        if iss:
            r["row"]["problemes"] = " ".join(sorted(set(iss)))
            rows.append(r["row"])
    summary.append(dict(fichier=rel, unite=mode, coherents=f"{ok_any}/{len(allm)}", **c))


ROOT = Path(sys.argv[1])
out = Path(sys.argv[2])
files = [ROOT / f for f in sys.argv[3:]] or sorted(ROOT.rglob("*.xml"))
global_ids = {}
for p in sorted(ROOT.rglob("*.xml")):
    try:
        _, sp = load(p)
        for k, v in sp.items():
            global_ids.setdefault(k, v)
    except Exception:  # noqa: BLE001
        pass
rows, summary = [], []
for p in files:
    try:
        audit(p, str(p.relative_to(ROOT)), rows, summary, global_ids)
    except Exception as e:  # noqa: BLE001
        summary.append(dict(fichier=str(p.relative_to(ROOT)), erreur=str(e)[:100]))
cols = ["fichier", "unite", "coherents", "renvois", "SANS_TARGET", "CIBLE_INEXISTANTE", "CIBLE_SANS_DIESE",
        "CIBLE_DANS_INDEX", "NI_NUMERO_NI_PAGE", "PAGE_ACTE_PLUS_MOINS_1", "REF_N_DIFFERENT_DU_TEXTE", "RENVOI_SANS_ACTE",
        "NUMERO_DECROISSANT", "VEDETTE_ABSENTE", "erreur"]
with open(out, "w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["fichier", "item", "vedette", "libelle", "renvoi", "cible", "pages_cible", "problemes"],
                       delimiter=";")
    w.writeheader()
    w.writerows(rows)
with open(out.with_name(out.stem + "_resume.csv"), "w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, delimiter=";", extrasaction="ignore")
    w.writeheader()
    for d in summary:
        w.writerow({k: d.get(k, "" if k in ("fichier", "unite", "coherents", "erreur") else 0) for k in cols})
for d in summary:
    print(" | ".join(f"{k}={d[k]}" for k in cols if d.get(k)))
