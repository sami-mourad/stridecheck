"""Check local links in tracked Markdown, notebook Markdown cells and HTML, offline.

Understands this repository's inline Markdown links, reference definitions, ATX
headings and HTML anchors. Export web addresses for a separate network review.
"""

import argparse
import json
import re
import subprocess
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

# A destination may be bracketed, include a parenthesized term or have a title.
DEST = re.compile(r"(?:\]\(\s*|^ {0,3}\[[^]]+\]:\s*)(?:<([^>]+)>|((?:[^\s()]+|\([^()]*\))+))")
FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.anchors = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if value and key in ("href", "src"):
                self.links.append((self.getpos()[0], value))
            if key == "id" or (tag == "a" and key == "name"):
                self.anchors.add(value)

    def markdown(self, text, prefix=""):
        fence = ""
        for number, line in enumerate(text.splitlines(), 1):
            if fence:
                marker = line.strip()
                if marker.startswith(fence) and not marker.strip(fence[0]):
                    fence = ""
                continue
            if match := FENCE.match(line):
                fence = match[1]
                continue
            if line.startswith(("    ", "\t")):
                continue
            if match := re.match(r" {0,3}#{1,6}\s+(.+)", line):
                title = re.sub(r"\s+#+\s*$", "", match[1])
                title = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", title)
                slug = re.sub(r"[^\w -]", "", unescape(title).lower()).strip().replace(" ", "-")
                anchor, suffix = slug, 0
                while anchor in self.anchors:
                    suffix += 1
                    anchor = f"{slug}-{suffix}"
                self.anchors.add(anchor)
            line = re.sub(r"(`+).*?\1", "", line)
            self.feed(line + "\n")
            for match in DEST.finditer(line):
                self.links.append((f"{prefix}{number}", unescape(match[1] or match[2])))
            for address in re.findall(r"(?<!\S)<?(https?://[^\s<>]+)", line):
                self.links.append((f"{prefix}{number}", address.rstrip(".,;)")))


def read_page(path):
    page = Page()
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".ipynb":
        for i, cell in enumerate(json.loads(text)["cells"], 1):
            if cell["cell_type"] == "markdown":
                page.markdown("".join(cell["source"]), f"cell {i}:")
    elif path.suffix == ".md":
        page.markdown(text)
    else:
        page.feed(text)
    page.close()
    return page


def check_target(root, targets, pages, source, path, anchor):
    target = (source.parent / path).resolve() if path else source
    if not target.is_relative_to(root) or "\\" in path or path.startswith("/"):
        return "path leaves checkout or is not relative"
    if target not in targets or not target.exists():
        return "missing or untracked target"
    if not anchor:
        return
    if target.is_dir():
        target = target / "README.md"
    if target in pages:
        if anchor not in pages[target].anchors:
            return "missing heading or HTML anchor"
    elif match := re.fullmatch(r"L(\d+)(?:-L(\d+))?", anchor):
        if target not in targets or not target.is_file():
            return "missing target for line range"
        count = len(target.read_bytes().splitlines())
        if not 1 <= int(match[1]) <= int(match[2] or match[1]) <= count:
            return "invalid line range"
    else:
        return "unsupported local fragment"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--external-file", type=Path, help="Save unique web URLs without fetching")
    args = parser.parse_args()
    root = args.root.resolve()
    listing = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode()
    files = {root / p for p in listing.split("\0") if p}
    targets = files | {parent for f in files for parent in f.parents if parent.is_relative_to(root)}
    pages = {}
    for p in sorted(files):
        if p.suffix in (".md", ".ipynb", ".html", ".htm"):
            if not p.resolve().is_relative_to(root):
                raise SystemExit(f"Page outside checkout: {p}")
            pages[p] = read_page(p)
    external, errors = set(), []
    local = fragments = 0
    for source, page in pages.items():
        for number, url in page.links:
            parts = urlsplit(url)
            if parts.scheme in ("https", "http") or url.startswith("//"):
                external.add(url)
                continue
            if parts.scheme in ("mailto", "data"):
                continue
            local += 1
            fragments += bool(parts.fragment)
            issue = (
                "unexpected URL scheme"
                if parts.scheme
                else check_target(
                    root, targets, pages, source, unquote(parts.path), unquote(parts.fragment)
                )
            )
            if issue:
                errors.append(f"{source.relative_to(root)}:{number}: {issue}: {url}")
    if args.external_file:
        args.external_file.write_text("".join(u + "\n" for u in sorted(external)), encoding="utf-8")
    print(
        f"{len(pages)} pages, {local} local links ({fragments} fragments), "
        f"{len(external)} unique web URLs (not fetched)"
    )
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
