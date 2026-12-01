"""Tests for src/download helpers (no network)."""
from src.download import common
from src.download.all import parse_size


def test_parse_size():
    assert parse_size("1.5G") == int(1.5 * (1 << 30))
    assert parse_size("200M") == 200 << 20
    assert parse_size("1000") == 1000


def test_trim_to_document_break(tmp_path):
    p = tmp_path / "x.part"
    p.write_bytes("ದಾಖಲೆ ಒಂದು.\nಸಾಲು.\n\nದಾಖಲೆ ಎರಡು.\nಅರ್ಧ ಕತ್ತರಿ".encode("utf-8"))
    common.trim_to_document_break(p)
    assert p.read_bytes() == "ದಾಖಲೆ ಒಂದು.\nಸಾಲು.\n".encode("utf-8")   # ends at the last complete document


def test_manifest_one_row_per_file(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "ROOT", tmp_path)
    f = tmp_path / "data" / "raw" / "wiki" / "a.xml.bz2"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"abc")
    rf = common.RemoteFile("wiki", "https://example.org/a.xml.bz2", f, "CC BY-SA 4.0")
    man = tmp_path / "manifest.csv"
    common.record(rf, man)
    common.record(rf, man)                      # re-run: replaced, not duplicated
    lines = man.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "source,file,url,downloaded_on,licence,bytes,sha256"
    assert len(lines) == 2
    assert lines[1].startswith("wiki,data/raw/wiki/a.xml.bz2,https://example.org/a.xml.bz2,")
    assert lines[1].endswith(",3,ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    assert common.in_manifest(rf, man)


def test_download_skips_complete_file(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "ROOT", tmp_path)
    f = tmp_path / "data" / "raw" / "wiki" / "done.bin"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x")
    rf = common.RemoteFile("wiki", "https://invalid.example/never-fetched", f, "x")
    assert common.download(rf, log=lambda *_: None) is False
