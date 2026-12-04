"""Tests for local-first repository and HTTP file resolution."""

from __future__ import annotations

import hashlib
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from readdata import Repo, repo_file


class _CountingHandler(SimpleHTTPRequestHandler):
    requests: list[str]

    def do_GET(self):
        self.requests.append(self.path)
        super().do_GET()

    def log_message(self, format, *args):
        return


@pytest.fixture
def file_server(tmp_path):
    root = tmp_path / "remote_root"
    (root / "data").mkdir(parents=True)
    (root / "data" / "walk.trc").write_bytes(b"frame,x,y\n1,2,3\n")
    (root / "data" / "space name.txt").write_bytes(b"hello world")

    requests: list[str] = []

    class Handler(_CountingHandler):
        pass

    Handler.requests = requests
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(root)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}/", root, requests
    finally:
        server.shutdown()
        server.server_close()


def test_repo_file_prefers_local_parent_directory(tmp_path, file_server):
    base_url, _, requests = file_server
    checkout = tmp_path / "checkout"
    nested = checkout / "notebooks" / "gait"
    nested.mkdir(parents=True)
    local_asset = checkout / "data" / "walk.trc"
    local_asset.parent.mkdir(parents=True)
    local_asset.write_bytes(b"local copy")

    resolved = repo_file("data/walk.trc", base_url=base_url, start_dir=nested, cache_dir=tmp_path / "cache")
    assert resolved == local_asset.resolve()
    assert resolved.read_bytes() == b"local copy"
    assert requests == []


def test_repo_file_uses_marimo_notebook_dir_when_available(tmp_path, file_server, monkeypatch):
    base_url, _, requests = file_server
    checkout = tmp_path / "bmc"
    nb_dir = checkout / "notebooks"
    nb_dir.mkdir(parents=True)
    asset = checkout / "data" / "walk.trc"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"from marimo dir")

    fake_marimo = SimpleNamespace(notebook_dir=lambda: nb_dir)
    monkeypatch.setitem(sys.modules, "marimo", fake_marimo)

    resolved = repo_file("data/walk.trc", base_url=base_url, cache_dir=tmp_path / "cache")
    assert resolved == asset.resolve()
    assert requests == []


def test_repo_file_downloads_and_caches_when_missing_locally(tmp_path, file_server):
    base_url, _, requests = file_server
    empty_dir = tmp_path / "isolated"
    empty_dir.mkdir()
    cache = tmp_path / "cache"

    first = repo_file("data/space name.txt", base_url=base_url, start_dir=empty_dir, cache_dir=cache)
    second = repo_file("data/space name.txt", base_url=base_url, start_dir=empty_dir, cache_dir=cache)

    assert first == second
    assert first.read_bytes() == b"hello world"
    assert requests == ["/data/space%20name.txt"]


def test_repo_file_local_false_skips_local_copy(tmp_path, file_server):
    base_url, _, requests = file_server
    checkout = tmp_path / "checkout"
    local_asset = checkout / "data" / "walk.trc"
    local_asset.parent.mkdir(parents=True)
    local_asset.write_bytes(b"stale local")

    fetched = repo_file(
        "data/walk.trc",
        base_url=base_url,
        start_dir=checkout,
        local=False,
        cache_dir=tmp_path / "cache",
    )
    assert fetched != local_asset
    assert fetched.read_bytes() == b"frame,x,y\n1,2,3\n"
    assert requests == ["/data/walk.trc"]


def test_repo_file_sha256_validation_and_stale_cache_refresh(tmp_path, file_server):
    base_url, _, requests = file_server
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    cache = tmp_path / "cache"

    payload = b"frame,x,y\n1,2,3\n"
    digest = hashlib.sha256(payload).hexdigest()

    # First fetch with prefixed uppercase digest succeeds.
    cached = repo_file(
        "data/walk.trc",
        base_url=base_url,
        start_dir=empty_dir,
        cache_dir=cache,
        sha256=f"SHA256:{digest.upper()}",
    )
    assert cached.read_bytes() == payload
    assert len(requests) == 1

    # Corrupt cache -> re-fetches and repairs automatically.
    cached.write_bytes(b"corrupted")
    repaired = repo_file(
        "data/walk.trc",
        base_url=base_url,
        start_dir=empty_dir,
        cache_dir=cache,
        sha256=digest,
    )
    assert repaired.read_bytes() == payload
    assert len(requests) == 2

    # Wrong expected digest raises ValueError without overwriting good data.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        repo_file(
            "data/walk.trc",
            base_url=base_url,
            start_dir=empty_dir,
            cache_dir=cache,
            sha256="0" * 64,
        )


def test_repo_file_local_sha256_mismatch_raises(tmp_path, file_server):
    base_url, _, _ = file_server
    local_asset = tmp_path / "data" / "walk.trc"
    local_asset.parent.mkdir(parents=True)
    local_asset.write_bytes(b"wrong bytes")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        repo_file("data/walk.trc", base_url=base_url, start_dir=tmp_path, sha256="f" * 64)


def test_repo_file_missing_remote_raises_oserror(tmp_path, file_server):
    base_url, _, _ = file_server
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(OSError, match="HTTP 404"):
        repo_file("data/missing.csv", base_url=base_url, start_dir=empty_dir, cache_dir=tmp_path / "cache")


@pytest.mark.parametrize(
    "bad_path",
    ["../secret", "/etc/passwd", r"data\walk.trc", "https://example.org/a", ""],
)
def test_repo_file_rejects_unsafe_paths(bad_path):
    with pytest.raises(ValueError, match="repository-relative"):
        repo_file(bad_path, base_url="https://example.org/repo/")


def test_repo_github_helper_and_file(tmp_path, file_server):
    bmc = Repo.github("BMClab/BMC", ref="master")
    assert bmc.base_url == "https://raw.githubusercontent.com/BMClab/BMC/master/"
    assert bmc.url("data/walk 1.trc") == "https://raw.githubusercontent.com/BMClab/BMC/master/data/walk%201.trc"

    base_url, _, _ = file_server
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    repo = Repo(base_url, start_dir=empty_dir, cache_dir=tmp_path / "cache")
    assert repo.file("data/walk.trc").read_bytes() == b"frame,x,y\n1,2,3\n"

    with pytest.raises(ValueError, match="owner/name"):
        Repo.github("just-one-part")
    with pytest.raises(ValueError, match="git ref"):
        Repo.github("BMClab/BMC", ref="  ")


def test_failed_cache_write_removes_partial_download(tmp_path, monkeypatch):
    import errno
    import tempfile

    import urllib3

    monkeypatch.setattr(urllib3, "request", lambda *a, **kw: SimpleNamespace(status=200, data=b"content"))
    create_temp = tempfile.NamedTemporaryFile

    def interrupted_temp(*args, **kwargs):
        stream = create_temp(*args, **kwargs)
        write = stream.write

        def interrupted_write(data):
            write(data[:1])
            raise OSError(errno.ENOSPC, "No space left on device")

        stream.write = interrupted_write
        return stream

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", interrupted_temp)
    with pytest.raises(OSError) as error:
        repo_file("sample.csv", base_url="https://example.org/", local=False, cache_dir=tmp_path)
    assert error.value.errno == errno.ENOSPC
    assert not any(path.is_file() for path in tmp_path.rglob("*"))
