"""Kannada Wikipedia pages-articles dump (MediaWiki XML, CC BY-SA)."""
from .common import RAW, RemoteFile, session

URL = "https://dumps.wikimedia.org/knwiki/latest/knwiki-latest-pages-articles.xml.bz2"
LICENCE = "CC BY-SA 4.0"


def plan(max_files=None, max_bytes=None) -> list[RemoteFile]:
    size = None
    try:
        r = session().head(URL, allow_redirects=True, timeout=30)
        r.raise_for_status()
        size = int(r.headers["content-length"])
    except Exception as e:  # a dry run should still list the file offline
        print(f"  (wiki: could not read size: {e})")
    return [RemoteFile("wiki", URL, RAW / "wiki" / URL.rsplit("/", 1)[1], LICENCE, size)]
