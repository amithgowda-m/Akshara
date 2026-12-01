"""Polite HTML scraper for the article URLs listed in resources/news_urls.txt.

1 request per second, honours robots.txt, generic User-Agent. Each page is saved
as data/raw/news/<sha1(url)[:16]>.html; its URL is kept in manifest.csv.
Check each site's terms before adding its URLs.
"""
import hashlib
import time
import urllib.robotparser
from urllib.parse import urlsplit

from .common import RAW, ROOT, USER_AGENT, RemoteFile, session

URL_LIST = ROOT / "resources" / "news_urls.txt"
LICENCE = "see site terms (academic use)"
DELAY_S = 1.0


def read_urls(path=URL_LIST) -> list[str]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip() and not l.lstrip().startswith("#")]


def plan(max_files=None, max_bytes=None) -> list[RemoteFile]:
    urls = read_urls()
    urls = urls[:max_files] if max_files else urls
    return [RemoteFile("news", u, RAW / "news" / (hashlib.sha1(u.encode()).hexdigest()[:16] + ".html"), LICENCE)
            for u in urls]


_robots: dict[str, urllib.robotparser.RobotFileParser] = {}


def allowed(url: str) -> bool:
    parts = urlsplit(url)
    base = f"{parts.scheme}://{parts.netloc}"
    if base not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            r = session().get(base + "/robots.txt", timeout=30)
            rp.parse(r.text.splitlines() if r.ok else [])
        except Exception:
            rp.parse([])
        _robots[base] = rp
    return _robots[base].can_fetch(USER_AGENT, url)


def fetch(rf: RemoteFile, sess=None, log=print) -> bool:
    """Download one page if robots.txt allows it. Returns True if a file was written."""
    if rf.dest.exists():
        log(f"  skip (complete) {rf.rel}")
        return False
    if not allowed(rf.url):
        log(f"  robots.txt disallows {rf.url}")
        return False
    sess = sess or session()
    time.sleep(DELAY_S)
    r = sess.get(rf.url, timeout=30)
    r.raise_for_status()
    rf.dest.parent.mkdir(parents=True, exist_ok=True)
    rf.dest.write_bytes(r.content)   # raw bytes as served; extraction decodes
    log(f"  done {rf.rel} ({len(r.content):,} bytes)")
    return True
