#!/usr/bin/env python3
"""Verify that links on https://www.together.ai/cookbooks still resolve in this repo.

Crawls all paginated pages of the Together AI cookbooks index (Webflow CMS),
extracts every link pointing at ``togethercomputer/together-cookbook``, and
checks each target against the repository's git tree (case-sensitive, matching
GitHub's URL behavior).

Modes:
- Full check (default, used on ``schedule`` and ``workflow_dispatch``):
  Fails if any cookbook link on the website is broken.
- PR regression check (``--base-ref <git-ref>``, used on ``pull_request``):
  Reports pre-existing broken links as informational notes and only fails if
  the PR newly breaks a link that resolved in ``<git-ref>``.

Usage:
    python .ci/check_cookbook_links.py
    python .ci/check_cookbook_links.py --base-ref origin/main --allow-fetch-error
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COOKBOOKS_URL = "https://www.together.ai/cookbooks"
USER_AGENT = "together-cookbook-link-checker/1.0"
MAX_PAGES = 50
HTTP_TIMEOUT = 15

REPO_LINK_RE = re.compile(
    r"^https?://github\.com/togethercomputer/together-cookbook/"
    r"(?P<kind>blob|tree)/(?P<ref>[^/]+)/(?P<path>.+)$"
)
PAGE_QUERY_RE = re.compile(r"[?&][^=&]*page=\d+")


@dataclasses.dataclass(frozen=True)
class RepoLink:
    url: str
    kind: str  # "blob" | "tree"
    ref: str
    path: str  # URL-decoded, repo-relative POSIX path


class _CookbooksPageParser(HTMLParser):
    """Extract cookbook links and Webflow pagination next-page URL from HTML."""

    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []
        self.next_href: str | None = None
        self._in_a = False
        self._cur_href = ""
        self._cur_attrs: dict[str, str] = {}
        self._cur_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        href = attr_map.get("href", "").strip()
        if not href:
            return
        self._in_a = True
        self._cur_href = href
        self._cur_attrs = attr_map
        self._cur_text = []
        self.hrefs.append(href)

    def handle_data(self, data: str) -> None:
        if self._in_a:
            self._cur_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or not self._in_a:
            return
        classes = set(self._cur_attrs.get("class", "").split())
        aria_label = self._cur_attrs.get("aria-label", "").strip().lower()
        text = "".join(self._cur_text).strip().lower()
        is_next = (
            "w-pagination-next" in classes
            or aria_label == "next page"
            or (text == "next" and bool(PAGE_QUERY_RE.search(self._cur_href)))
        )
        if is_next and self.next_href is None:
            self.next_href = self._cur_href
        self._in_a = False
        self._cur_href = ""
        self._cur_attrs = {}
        self._cur_text = []


def fetch_html(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        return resp.read().decode("utf-8", errors="replace")


def crawl_cookbook_links(start_url: str) -> tuple[list[RepoLink], int]:
    """Return all deduplicated together-cookbook links across paginated pages."""
    visited: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    links: list[RepoLink] = []
    current_url: str | None = start_url

    while current_url and current_url not in visited and len(visited) < MAX_PAGES:
        visited.add(current_url)
        html = fetch_html(current_url)
        parser = _CookbooksPageParser()
        parser.feed(html)

        for raw_href in parser.hrefs:
            # Strip URL fragments and query strings before matching the repo path.
            clean_url = raw_href.split("#", 1)[0].split("?", 1)[0]
            match = REPO_LINK_RE.match(clean_url)
            if not match:
                continue
            kind = match.group("kind")
            ref = urllib.parse.unquote(match.group("ref"))
            path = urllib.parse.unquote(match.group("path")).rstrip("/")
            key = (kind, ref, path)
            if key not in seen_keys:
                seen_keys.add(key)
                links.append(RepoLink(url=clean_url, kind=kind, ref=ref, path=path))

        current_url = (
            urllib.parse.urljoin(current_url, parser.next_href)
            if parser.next_href
            else None
        )

    return links, len(visited)


def load_git_tree(git_ref: str) -> tuple[set[str], set[str], dict[str, list[str]]]:
    """Return (file_paths, dir_paths, by_basename) at ``git_ref`` (case-sensitive)."""
    proc = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "-z", git_ref],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    files: set[str] = set()
    dirs: set[str] = set()
    by_basename: dict[str, list[str]] = {}

    for raw in proc.stdout.split(b"\x00"):
        if not raw:
            continue
        rel = raw.decode("utf-8", errors="surrogateescape")
        files.add(rel)
        basename = rel.rsplit("/", 1)[-1]
        by_basename.setdefault(basename, []).append(rel)
        parts = rel.split("/")
        for i in range(1, len(parts)):
            dirs.add("/".join(parts[:i]))

    return files, dirs, by_basename


def check_remote_url(url: str) -> tuple[bool, str]:
    for method in ("HEAD", "GET"):
        req = urllib.request.Request(
            url, method=method, headers={"User-Agent": USER_AGENT}
        )
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
                return True, f"HTTP {resp.status}"
        except urllib.error.HTTPError as exc:
            if method == "HEAD" and exc.code == 405:
                continue
            return False, f"HTTP {exc.code}"
        except urllib.error.URLError as exc:
            return False, f"request error: {exc.reason}"
    return False, "HTTP check failed"


def check_link(
    link: RepoLink,
    files: set[str],
    dirs: set[str],
    by_basename: dict[str, list[str]],
) -> tuple[bool, str]:
    """Check whether ``link`` resolves in the given git tree (or remotely for non-main refs)."""
    if link.ref not in ("main", "HEAD"):
        return check_remote_url(link.url)

    if link.kind == "blob" and link.path in files:
        return True, "ok"
    if link.kind == "tree" and link.path in dirs:
        return True, "ok"
    # GitHub redirects /blob/main/<dir> to /tree/main/<dir>, so check both.
    if link.path in files or link.path in dirs:
        return True, "ok"

    basename = link.path.rsplit("/", 1)[-1]
    candidates = by_basename.get(basename, [])
    if candidates:
        archived = [c for c in candidates if c.startswith("archived/")]
        if archived and len(archived) == len(candidates):
            return False, f"archived at {', '.join(archived)}"
        return False, f"moved to {', '.join(candidates)}"
    return False, "not found in repo"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check together.ai/cookbooks links against this repository."
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_COOKBOOKS_URL,
        help=f"Cookbooks index URL (default: {DEFAULT_COOKBOOKS_URL})",
    )
    parser.add_argument(
        "--ref",
        default="HEAD",
        help="Git ref to validate links against (default: HEAD)",
    )
    parser.add_argument(
        "--base-ref",
        default="",
        help=(
            "Optional base git ref (e.g. PR base SHA). When set, only links that "
            "resolved in --base-ref and are broken in --ref cause a failure."
        ),
    )
    parser.add_argument(
        "--allow-fetch-error",
        action="store_true",
        help="Warn and exit 0 if fetching the cookbooks website fails.",
    )
    args = parser.parse_args()

    try:
        links, page_count = crawl_cookbook_links(args.url)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        msg = f"Failed to fetch {args.url}: {exc}"
        if args.allow_fetch_error:
            print(f"::warning::{msg}")
            return 0
        print(f"ERROR: {msg}", file=sys.stderr)
        return 2

    if not links:
        msg = f"No together-cookbook links found on {args.url} ({page_count} page(s) crawled)."
        if args.allow_fetch_error:
            print(f"::warning::{msg}")
            return 0
        print(f"ERROR: {msg}", file=sys.stderr)
        return 2

    print(f"Crawled {page_count} page(s) from {args.url}; found {len(links)} cookbook link(s).")

    head_files, head_dirs, head_by_basename = load_git_tree(args.ref)
    base_tree = load_git_tree(args.base_ref) if args.base_ref else None

    ok_links: list[RepoLink] = []
    failed_links: list[tuple[RepoLink, str]] = []
    preexisting_links: list[tuple[RepoLink, str]] = []

    for link in links:
        head_ok, reason = check_link(link, head_files, head_dirs, head_by_basename)
        if head_ok:
            ok_links.append(link)
            continue

        if base_tree is not None:
            base_ok, _ = check_link(link, *base_tree)
            if not base_ok:
                preexisting_links.append((link, reason))
                continue

        failed_links.append((link, reason))

    if args.base_ref:
        print(
            f"\nChecked: {len(links)} | OK: {len(ok_links)} | "
            f"Newly broken: {len(failed_links)} | Pre-existing broken: {len(preexisting_links)}"
        )
    else:
        print(
            f"\nChecked: {len(links)} | OK: {len(ok_links)} | Broken: {len(failed_links)}"
        )

    for link, reason in failed_links:
        print(f"  [FAIL] {link.path} ({reason})")
    for link, reason in preexisting_links:
        print(f"  [PRE-EXISTING] {link.path} ({reason})")

    return 1 if failed_links else 0


if __name__ == "__main__":
    sys.exit(main())
