"""Inject censier page targets into HDPAR-HD.xml.

Two operations, in one pass:

1. Anchors — every <pb> inside the censier section
   (<text xml:id="HDPAR-HD_censier">) receives xml:id="HDPAR-HD_censier_pN"
   so page-level targets have something to point to.

2. Refs — every commented censier reference inside the index items
   (<!--, C <ref n="484" type="censier">484</ref>-->) is materialized into a
   real <ref n="484" type="censier" target="#HDPAR-HD_censier_p484">484</ref>,
   preceded by its literal ", C " text.  The encoding-note comment in the
   header is untouched (it sits outside the index items).

The result is cross-checked against the resolver CSV: the set of
(item_xml_id, ref_index, ref_n) keys built from the XML must equal the CSV's.

Usage:
  python apply_censier_targets.py --dry-run
  python apply_censier_targets.py
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

from lxml import etree as ET

NS = {"tei": "http://www.tei-c.org/ns/1.0"}
XMLID = "{http://www.w3.org/XML/1998/namespace}id"
TEI = "{http://www.tei-c.org/ns/1.0}"

XML_PATH = Path("HDPAR-HD.xml")
CSV_PATH = Path("HDPAR-HD_INDEX_CENSIER_RESOLVED_v8.csv")
SECTION_ID = "HDPAR-HD_censier"

COMMENT_RE = re.compile(
    r"^(?P<prefix>.*?)<ref\b(?P<attrs>[^>]*\btype=[\"']censier[\"'][^>]*)>"
    r"(?P<inner>.*?)</ref>(?P<suffix>.*)$",
    re.S,
)


def add_page_anchors(root: ET._Element, dry_run: bool) -> dict[str, int]:
    section = root.xpath(
        ".//*[@xml:id=$sid]",
        namespaces={"xml": "http://www.w3.org/XML/1998/namespace"},
        sid=SECTION_ID,
    )
    if not section:
        sys.exit(f"Censier section '{SECTION_ID}' not found")
    section = section[0]

    stats = {"set": 0, "already": 0, "dup_skipped": 0}
    seen_pages: set[str] = set()
    for pb in section.iter(f"{TEI}pb"):
        n = (pb.get("n") or "").strip()
        if not n.isdigit():
            continue
        if n in seen_pages:
            stats["dup_skipped"] += 1
            print(f"  WARN: duplicate <pb n=\"{n}\"> in censier section — skipped")
            continue
        seen_pages.add(n)
        anchor = f"{SECTION_ID}_p{n}"
        if pb.get(XMLID) == anchor:
            stats["already"] += 1
            continue
        if not dry_run:
            pb.set(XMLID, anchor)
        stats["set"] += 1
    return stats


def materialize_censier_refs(
    root: ET._Element, dry_run: bool
) -> tuple[list[tuple[str, str, str]], int]:
    """Replace censier comments with real refs. Returns the list of
    (item_xml_id, ref_index, ref_n) keys handled and a malformed count."""
    keys: list[tuple[str, str, str]] = []
    malformed = 0

    items = root.xpath(".//tei:list[@type='index']//tei:item", namespaces=NS)
    for item in items:
        item_id = item.get(XMLID) or ""
        ref_index = 0
        for comment in list(item.xpath("./comment()")):
            text = comment.text or ""
            if "censier" not in text:
                continue
            m = COMMENT_RE.match(text)
            if not m:
                malformed += 1
                print(f"  WARN: unparsable censier comment in {item_id}: {text[:80]!r}")
                continue
            n_match = re.search(r"\bn=[\"'](\d+)[\"']", m.group("attrs"))
            if not n_match:
                malformed += 1
                print(f"  WARN: censier ref without n= in {item_id}: {text[:80]!r}")
                continue
            n_value = n_match.group(1)
            inner = re.sub(r"\s+", " ", m.group("inner")).strip()
            keys.append((item_id, str(ref_index), n_value))
            ref_index += 1

            if dry_run:
                continue

            ref = ET.Element(f"{TEI}ref")
            ref.set("n", n_value)
            ref.set("type", "censier")
            ref.set("target", f"#{SECTION_ID}_p{n_value}")
            ref.text = inner
            ref.tail = m.group("suffix") + (comment.tail or "")

            prefix = m.group("prefix")
            prev = comment.getprevious()
            if prefix:
                if prev is None:
                    item.text = (item.text or "") + prefix
                else:
                    prev.tail = (prev.tail or "") + prefix
            item.replace(comment, ref)

    return keys, malformed


def csv_keys(csv_path: Path) -> list[tuple[str, str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return [
            (row["item_xml_id"], row["ref_index"], row["ref_n"])
            for row in csv.DictReader(f, delimiter=";")
        ]


def verify(xml_path: Path) -> None:
    """Re-parse the written file and check anchors + materialized refs."""
    tree = ET.parse(str(xml_path), ET.XMLParser(recover=True, huge_tree=True))
    root = tree.getroot()

    anchors = {
        el.get(XMLID)
        for el in root.iter(f"{TEI}pb")
        if (el.get(XMLID) or "").startswith(f"{SECTION_ID}_p")
    }
    refs = root.xpath(
        ".//tei:list[@type='index']//tei:item/tei:ref[@type='censier']",
        namespaces=NS,
    )
    n_target = sum(1 for r in refs if r.get("target"))
    unresolved = sorted(
        {r.get("target", "").lstrip("#") for r in refs if r.get("target")} - anchors
    )
    leftover = sum(
        1
        for it in root.xpath(".//tei:list[@type='index']//tei:item", namespaces=NS)
        for c in it.xpath("./comment()")
        if "censier" in (c.text or "")
    )
    print(
        f"  verify: {len(anchors)} page anchors | {len(refs)} real censier refs"
        f" ({n_target} with target) | {leftover} censier comments left"
    )
    if unresolved:
        print(f"  ERROR: {len(unresolved)} targets without anchor: {unresolved[:5]}")
        sys.exit(1)
    if leftover:
        print("  ERROR: some censier comments were not materialized")
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="Report only, no write")
    args = ap.parse_args()

    parser = ET.XMLParser(recover=True, huge_tree=True, remove_blank_text=False)
    tree = ET.parse(str(XML_PATH), parser)
    root = tree.getroot()

    print(f"{XML_PATH} <- {CSV_PATH}  (dry_run={args.dry_run})")

    pb_stats = add_page_anchors(root, args.dry_run)
    print(
        f"  page anchors: set={pb_stats['set']} already={pb_stats['already']}"
        f" dup_skipped={pb_stats['dup_skipped']}"
    )

    xml_key_list, malformed = materialize_censier_refs(root, args.dry_run)
    print(f"  censier refs materialized: {len(xml_key_list)} (malformed: {malformed})")

    expected = csv_keys(CSV_PATH)
    if xml_key_list == expected:
        print(f"  CSV cross-check: OK — {len(expected)} keys match exactly (same order)")
    elif set(xml_key_list) == set(expected):
        print(f"  CSV cross-check: same {len(expected)} keys, order differs")
    else:
        only_xml = set(xml_key_list) - set(expected)
        only_csv = set(expected) - set(xml_key_list)
        print(
            f"  ERROR: key mismatch — {len(only_xml)} only in XML, "
            f"{len(only_csv)} only in CSV"
        )
        for k in list(only_xml)[:5]:
            print(f"    XML only: {k}")
        for k in list(only_csv)[:5]:
            print(f"    CSV only: {k}")
        sys.exit(1)

    if args.dry_run:
        print("  dry-run: nothing written")
        return

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = XML_PATH.with_name(f"{XML_PATH.name}.bak_censier_targets_{timestamp}")
    shutil.copy2(XML_PATH, backup)
    tree.write(
        str(XML_PATH),
        encoding="utf-8",
        xml_declaration=True,
        pretty_print=False,
    )
    print(f"  wrote {XML_PATH}; backup={backup.name}")
    verify(XML_PATH)


if __name__ == "__main__":
    main()
