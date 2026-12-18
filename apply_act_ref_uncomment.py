"""Materialize the commented act references of the HDPAR-HD.xml index.

The index items still hold commented refs like <!--, <ref n="911">911</ref>-->
dating from when the printed act numbering had no reliable mapping to the
encoded <text xml:id="HDPAR-HD_NNNN"> elements.  The mapping is now the
identity (n=911 -> HDPAR-HD_0911, verified against the 10k+ visible refs), so
each comment whose anchor exists is turned into a real
<ref n="911" target="#HDPAR-HD_0911">911</ref>, preserving the literal ", "
prefix and any suffix (e.g. " bis").  Comments whose n has no anchor are left
untouched and reported.

Usage:
  python apply_act_ref_uncomment.py --dry-run
  python apply_act_ref_uncomment.py
"""

from __future__ import annotations

import argparse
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

COMMENT_RE = re.compile(
    r"^(?P<prefix>.*?)<ref\b(?P<attrs>[^>]*)>(?P<inner>.*?)</ref>(?P<suffix>.*)$",
    re.S,
)


def collect_act_anchors(root: ET._Element) -> set[str]:
    return {
        el.get(XMLID)
        for el in root.iter()
        if re.fullmatch(r"HDPAR-HD_\d{4}[a-z]?", el.get(XMLID) or "")
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="Report only, no write")
    args = ap.parse_args()

    parser = ET.XMLParser(recover=True, huge_tree=True, remove_blank_text=False)
    tree = ET.parse(str(XML_PATH), parser)
    root = tree.getroot()

    anchors = collect_act_anchors(root)
    print(f"{XML_PATH}  (dry_run={args.dry_run})")
    print(f"  act anchors found: {len(anchors)}")

    n_set = 0
    n_no_anchor = 0
    n_multi_skipped = 0
    items = root.xpath(".//tei:list[@type='index']//tei:item", namespaces=NS)
    for item in items:
        item_id = item.get(XMLID) or ""
        for comment in list(item.xpath("./comment()")):
            text = comment.text or ""
            if "<ref" not in text:
                continue
            if "censier" in text:
                print(f"  WARN: leftover censier comment in {item_id} — skipped")
                continue
            if len(re.findall(r"<ref\b", text)) > 1:
                n_multi_skipped += 1
                print(f"  WARN: multi-ref comment in {item_id} — skipped: {text[:80]!r}")
                continue
            m = COMMENT_RE.match(text)
            if m is None:
                print(f"  WARN: unparsable comment in {item_id}: {text[:80]!r}")
                continue
            n_match = re.search(r"\bn=[\"'](\d+)[\"']", m.group("attrs"))
            if not n_match:
                print(f"  WARN: commented ref without n= in {item_id}: {text[:80]!r}")
                continue
            n_value = n_match.group(1)
            act_id = f"HDPAR-HD_{int(n_value):04d}"
            if act_id not in anchors:
                n_no_anchor += 1
                print(f"  no anchor for n={n_value} ({item_id}) — left commented")
                continue

            n_set += 1
            if args.dry_run:
                continue

            ref = ET.Element(f"{TEI}ref")
            ref.set("n", n_value)
            ref.set("target", f"#{act_id}")
            ref.text = re.sub(r"\s+", " ", m.group("inner")).strip()
            ref.tail = m.group("suffix") + (comment.tail or "")

            prefix = m.group("prefix")
            prev = comment.getprevious()
            if prefix:
                if prev is None:
                    item.text = (item.text or "") + prefix
                else:
                    prev.tail = (prev.tail or "") + prefix
            item.replace(comment, ref)

    print(
        f"  refs materialized: {n_set} | no anchor: {n_no_anchor}"
        f" | multi-ref skipped: {n_multi_skipped}"
    )

    if args.dry_run:
        print("  dry-run: nothing written")
        return

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = XML_PATH.with_name(f"{XML_PATH.name}.bak_act_uncomment_{timestamp}")
    shutil.copy2(XML_PATH, backup)
    tree.write(
        str(XML_PATH),
        encoding="utf-8",
        xml_declaration=True,
        pretty_print=False,
    )
    print(f"  wrote {XML_PATH}; backup={backup.name}")

    # ── Verify ──
    tree2 = ET.parse(str(XML_PATH), ET.XMLParser(recover=True, huge_tree=True))
    root2 = tree2.getroot()
    anchors2 = collect_act_anchors(root2)
    items2 = root2.xpath(".//tei:list[@type='index']//tei:item", namespaces=NS)
    leftover = sum(
        1
        for it in items2
        for c in it.xpath("./comment()")
        if "<ref" in (c.text or "")
    )
    refs = root2.xpath(
        ".//tei:list[@type='index']//tei:item/tei:ref[@target]", namespaces=NS
    )
    dangling = sorted(
        {
            r.get("target", "").lstrip("#")
            for r in refs
            if re.fullmatch(r"HDPAR-HD_\d{4}[a-z]?", r.get("target", "").lstrip("#"))
        }
        - anchors2
    )
    print(
        f"  verify: {len(refs)} index refs with target | leftover ref comments:"
        f" {leftover} | dangling act targets: {len(dangling)}"
    )
    if dangling:
        print(f"  ERROR: dangling targets: {dangling[:5]}")
        sys.exit(1)


if __name__ == "__main__":
    main()
