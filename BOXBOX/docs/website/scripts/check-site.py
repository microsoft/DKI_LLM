#!/usr/bin/env python3
"""Check portable static links and the integrity of exported paper figures."""

import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


class SiteLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.references = []
        self.errors = []
        self.images = 0

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if "id" in attrs:
            if attrs["id"] in self.ids:
                self.errors.append(f"Duplicate ID: {attrs['id']}")
            self.ids.add(attrs["id"])
        for attribute in ("src", "href"):
            if attribute in attrs:
                self.references.append(attrs[attribute])
        if tag == "img":
            self.images += 1
            if not attrs.get("alt", "").strip():
                self.errors.append("A research figure is missing alternative text.")


def main():
    page = SiteLinks()
    page.feed((ROOT / "index.html").read_text(encoding="utf-8"))
    stylesheet = (ROOT / "styles.css").read_text(encoding="utf-8")
    page.references.extend(
        value.strip("\"'") for value in re.findall(r"url\(\s*([^)]*?)\s*\)", stylesheet)
    )
    checked_files = set()
    for reference in page.references:
        url = urlsplit(reference)
        if url.scheme or url.netloc:
            continue
        if url.path.startswith("/"):
            page.errors.append(f"Root-relative URL will break project Pages: {reference}")
            continue
        if not url.path and url.fragment:
            if unquote(url.fragment) not in page.ids:
                page.errors.append(f"Missing anchor target: {reference}")
            continue
        target = (ROOT / unquote(url.path)).resolve()
        if not target.is_relative_to(ROOT) or not target.is_file():
            page.errors.append(f"Missing or out-of-site file: {reference}")
        checked_files.add(target)

    manifest = json.loads((ROOT / "figure-sources.json").read_text())
    for figure in manifest["figures"].values():
        asset = ROOT / figure["asset"]
        if not asset.is_file():
            page.errors.append(f"Missing exported figure: {figure['asset']}")
        elif hashlib.sha256(asset.read_bytes()).hexdigest() != figure["assetSha256"]:
            page.errors.append(f"Figure differs from its provenance record: {figure['asset']}")

    if page.errors:
        raise SystemExit("\n".join(page.errors))
    print(f"OK: {len(page.ids)} anchors, {len(checked_files)} local assets, "
          f"{page.images} accessible figures; all figure hashes match.")


if __name__ == "__main__":
    main()
