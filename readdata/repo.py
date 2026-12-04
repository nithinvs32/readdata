"""Local-first repository and HTTP file resolution with atomic temp caching."""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit

from ._paths import relative_posix_path

DEFAULT_CACHE_DIR_NAME = "readdata-cache"


def _normalize_base_url(base_url: str) -> str:
    url = urlsplit(base_url)
    if url.scheme not in ("http", "https") or not url.netloc or url.query or url.fragment:
        raise ValueError(f"Expected an HTTP(S) base directory URL, got {base_url!r}")
    return base_url.rstrip("/") + "/"


def _normalize_sha256(digest: str) -> str:
    normalized = digest.strip().lower()
    if normalized.startswith("sha256:"):
        normalized = normalized[len("sha256:"):]
    if len(normalized) != 64 or any(c not in "0123456789abcdef" for c in normalized):
        raise ValueError(f"Expected a 64-character hexadecimal SHA-256 digest, got {digest!r}")
    return normalized


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _default_start_dir() -> Path | None:
    try:
        import marimo as mo
    except ImportError:
        mo = None
    if mo is not None:
        location = mo.notebook_dir()
        if location is not None:
            return Path(location).resolve()
    try:
        return Path.cwd().resolve()
    except OSError:
        return None


def _find_local_file(relative: PurePosixPath, start_dir: Path | str | None) -> Path | None:
    directory = Path(start_dir).expanduser().resolve() if start_dir is not None else _default_start_dir()
    if directory is None:
        return None
    if directory.is_file():
        directory = directory.parent
    for base in (directory, *directory.parents):
        candidate = base.joinpath(*relative.parts)
        if candidate.is_file():
            return candidate
    return None


def repo_file(
    path: str | PurePosixPath,
    *,
    base_url: str,
    start_dir: Path | str | None = None,
    local: bool = True,
    cache_dir: Path | str | None = None,
    sha256: str | None = None,
    timeout: float = 30.0,
    retries: int = 2,
) -> Path:
    """Resolve a repository-relative file locally, or fetch and cache a copy over HTTP(S).

    When ``local=True`` (the default), local files found by walking up from ``start_dir``
    (or ``marimo.notebook_dir()`` / current working directory) take precedence over remote
    downloads. Set ``local=False`` to always fetch from ``base_url``. When fetching
    remotely, ``urllib3`` automatically selects its browser transport in Pyodide.
    """
    relative = relative_posix_path(path, label="repository-relative")
    normalized_base = _normalize_base_url(base_url)
    expected_sha256 = _normalize_sha256(sha256) if sha256 is not None else None

    if local:
        found = _find_local_file(relative, start_dir)
        if found is not None:
            if expected_sha256 is not None:
                actual = _file_sha256(found)
                if actual != expected_sha256:
                    raise ValueError(
                        f"SHA-256 mismatch for local file {found}: expected {expected_sha256}, got {actual}"
                    )
            return found

    cache_root = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else Path(tempfile.gettempdir()) / DEFAULT_CACHE_DIR_NAME
    )
    key = hashlib.sha256(normalized_base.rstrip("/").encode()).hexdigest()[:16]
    cached = (cache_root / key).joinpath(*relative.parts)

    if cached.is_file():
        if expected_sha256 is None or _file_sha256(cached) == expected_sha256:
            return cached

    import urllib3

    url = normalized_base + quote(relative.as_posix(), safe="/")
    response = urllib3.request("GET", url, timeout=timeout, retries=retries)
    if response.status != 200:
        raise OSError(f"Cannot load {relative.as_posix()}: HTTP {response.status} from {url}")
    if expected_sha256 is not None:
        actual = hashlib.sha256(response.data).hexdigest()
        if actual != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}"
            )

    cached.parent.mkdir(parents=True, exist_ok=True)
    download = tempfile.NamedTemporaryFile(dir=cached.parent, delete=False)
    temporary = Path(download.name)
    try:
        with download:
            download.write(response.data)
        temporary.replace(cached)
    finally:
        temporary.unlink(missing_ok=True)
    return cached


@dataclass(frozen=True)
class Repo:
    """A repository or HTTP directory resolved locally first, then cached over HTTP(S).

    Example:
        >>> bmc = Repo.github("BMClab/BMC", ref="master")
        >>> path = bmc.file("data/walk.trc")
    """

    base_url: str
    start_dir: Path | None = None
    local: bool = True
    cache_dir: Path | None = None
    timeout: float = 30.0
    retries: int = 2

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", _normalize_base_url(self.base_url))
        if self.start_dir is not None:
            object.__setattr__(self, "start_dir", Path(self.start_dir).expanduser().resolve())
        if self.cache_dir is not None:
            object.__setattr__(self, "cache_dir", Path(self.cache_dir).expanduser().resolve())

    @classmethod
    def github(
        cls,
        repo: str,
        *,
        ref: str = "main",
        start_dir: Path | str | None = None,
        local: bool = True,
        cache_dir: Path | str | None = None,
        timeout: float = 30.0,
        retries: int = 2,
    ) -> Repo:
        """Create a Repo backed by ``raw.githubusercontent.com`` for ``owner/name`` at ``ref``."""
        parts = [part for part in repo.strip("/").split("/") if part]
        if len(parts) != 2 or any(".." in part or "\\" in part for part in parts):
            raise ValueError(f"Expected GitHub repository as 'owner/name', got {repo!r}")
        ref_clean = str(ref).strip().strip("/")
        if not ref_clean or ".." in ref_clean.split("/") or "\\" in ref_clean:
            raise ValueError(f"Expected a valid git ref (branch, tag, or commit SHA), got {ref!r}")
        owner, name = parts
        base = (
            f"https://raw.githubusercontent.com/"
            f"{quote(owner, safe='')}/{quote(name, safe='')}/{quote(ref_clean, safe='/')}/"
        )
        return cls(
            base,
            start_dir=Path(start_dir) if start_dir is not None else None,
            local=local,
            cache_dir=Path(cache_dir) if cache_dir is not None else None,
            timeout=timeout,
            retries=retries,
        )

    def url(self, path: str | PurePosixPath) -> str:
        """Return the remote HTTP(S) URL for a repository-relative POSIX path."""
        relative = relative_posix_path(path, label="repository-relative")
        return self.base_url + quote(relative.as_posix(), safe="/")

    def file(
        self,
        path: str | PurePosixPath,
        *,
        sha256: str | None = None,
        start_dir: Path | str | None = None,
        local: bool | None = None,
    ) -> Path:
        """Resolve a repository-relative file locally, or fetch and cache a copy."""
        return repo_file(
            path,
            base_url=self.base_url,
            start_dir=self.start_dir if start_dir is None else start_dir,
            local=self.local if local is None else local,
            cache_dir=self.cache_dir,
            sha256=sha256,
            timeout=self.timeout,
            retries=self.retries,
        )
