"""Shared HTTPS-only, credential-stripping, size-bounded HTTP helpers for web scripts."""

from __future__ import annotations

import gzip
import urllib.error
import urllib.parse
import urllib.request
import zlib

MAX_HTTP_RESPONSE_BYTES = 64 * 1024 * 1024
MAX_GZIP_DECOMPRESSED_BYTES = 64 * 1024 * 1024
MAX_GZIP_MEMBERS = 64
MAX_REDIRECT_BODY_BYTES = 64 * 1024
_READ_CHUNK = 65536
_DEFAULT_PORTS = {"https": 443, "http": 80}


def _parse_port(parts: urllib.parse.SplitResult, url: str) -> int | None:
    """Return explicit port (1..65535) or None when omitted; raise URLError on invalid."""
    try:
        port = parts.port
    except ValueError as exc:
        raise urllib.error.URLError(f"invalid port in URL {url}: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise urllib.error.URLError(f"invalid port {port} in URL {url}")
    return port


def _origin(url: str) -> tuple[str, str | None, int | None]:
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    port = _parse_port(parts, url)
    effective_port = _DEFAULT_PORTS.get(scheme) if port is None else port
    return (scheme, parts.hostname, effective_port)


def require_https_url(url: str) -> str:
    """Validate that url uses https:// with a valid host and port; raise URLError otherwise."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme.lower() != "https" or not parts.hostname:
        raise urllib.error.URLError(f"refusing non-HTTPS URL: {url}")
    _parse_port(parts, url)
    return url


class _BoundedRedirectFP:
    """File-like wrapper capping redirect response body reads in stdlib HTTPRedirectHandler."""

    def __init__(self, inner, max_bytes: int = MAX_REDIRECT_BODY_BYTES):
        self._inner = inner
        self._max_bytes = max_bytes

    def read(self, n: int = -1) -> bytes:
        return read_bounded(self._inner, max_bytes=self._max_bytes)

    def close(self):
        return self._inner.close()

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


class HTTPSRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse non-HTTPS redirects, mutating authenticated redirects, and protect credentials.

    - Any redirect leaving HTTPS (or using an invalid port) raises URLError.
    - Authenticated or non-cross-origin mutating methods (POST, PATCH, PUT,
      DELETE) refuse redirects completely so a 301/302/303 cannot silently turn
      a write into a bodyless GET carrying Authorization.
    - When ``allow_cross_origin`` is False, cross-origin redirects raise URLError.
    - Redirect bodies are bounded and ``fp`` is always closed on refused/failed
      redirects so sockets cannot leak and oversized 30x bodies cannot OOM.
    """

    def __init__(self, *, allow_cross_origin: bool = True):
        super().__init__()
        self.allow_cross_origin = allow_cross_origin

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require_https_url(newurl)
        method = req.get_method().upper()
        has_auth = req.has_header("Authorization") or req.has_header("X-api-key")
        if method not in ("GET", "HEAD") and (not self.allow_cross_origin or has_auth):
            raise urllib.error.URLError(
                f"refusing redirect for authenticated {method} request from "
                f"{req.full_url} to {newurl}"
            )
        old_origin = _origin(req.full_url)
        dest_origin = _origin(newurl)
        if old_origin != dest_origin and not self.allow_cross_origin:
            raise urllib.error.URLError(
                f"refusing cross-origin redirect from {req.full_url} to {newurl}"
            )
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            require_https_url(new.full_url)
            if old_origin != _origin(new.full_url):
                if not self.allow_cross_origin:
                    raise urllib.error.URLError(
                        f"refusing cross-origin redirect from {req.full_url} to {new.full_url}"
                    )
                new.remove_header("Authorization")
                new.remove_header("X-api-key")
        return new

    def http_error_302(self, req, fp, code, msg, headers):
        bounded_fp = _BoundedRedirectFP(fp) if fp is not None else None
        try:
            return super().http_error_302(req, bounded_fp, code, msg, headers)
        except Exception:
            if fp is not None:
                try:
                    fp.close()
                except Exception:
                    pass
            raise

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def read_bounded(resp, max_bytes: int = MAX_HTTP_RESPONSE_BYTES) -> bytes:
    """Read an HTTP response up to max_bytes, raising ValueError when exceeded."""
    chunks = []
    total = 0
    while True:
        try:
            chunk = resp.read(_READ_CHUNK)
        except TypeError:
            data = resp.read()
            if len(data) > max_bytes:
                raise ValueError(f"HTTP response exceeded {max_bytes} bytes")
            return data
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"HTTP response exceeded {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def decompress_gzip_bounded(
    data: bytes,
    max_bytes: int = MAX_GZIP_DECOMPRESSED_BYTES,
    max_members: int = MAX_GZIP_MEMBERS,
) -> bytes:
    """Decompress gzip bytes in O(N) with ceilings on expanded size and member count.

    Raises gzip.BadGzipFile (an OSError) on corrupt or truncated streams and
    ValueError when expanded size or member count exceeds the limit.
    """
    out = bytearray()
    view = memoryview(data)
    pos = 0
    total_len = len(view)
    members = 0
    while pos < total_len:
        members += 1
        if members > max_members:
            raise ValueError(f"gzip stream exceeded {max_members} members")
        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
        while not decomp.eof:
            if pos >= total_len:
                raise gzip.BadGzipFile(
                    "Compressed file ended before the end-of-stream marker"
                )
            end = min(pos + _READ_CHUNK, total_len)
            chunk = view[pos:end]
            budget = max_bytes - len(out) + 1
            try:
                piece = decomp.decompress(chunk, budget)
            except zlib.error as exc:
                raise gzip.BadGzipFile(str(exc)) from exc
            out.extend(piece)
            if len(out) > max_bytes or decomp.unconsumed_tail:
                raise ValueError(
                    f"decompressed HTTP response exceeded {max_bytes} bytes"
                )
            if decomp.eof:
                pos = end - len(decomp.unused_data)
            else:
                pos = end
    return bytes(out)


def open_https(
    req: urllib.request.Request,
    *,
    timeout: int = 30,
    allow_cross_origin: bool = True,
    max_bytes: int = MAX_HTTP_RESPONSE_BYTES,
    max_gzip_bytes: int = MAX_GZIP_DECOMPRESSED_BYTES,
) -> tuple[bytes, dict]:
    """Perform an HTTPS-only bounded request; returns (body_bytes, response_headers)."""
    require_https_url(req.full_url)
    opener = urllib.request.build_opener(
        HTTPSRedirectHandler(allow_cross_origin=allow_cross_origin)
    )
    with opener.open(req, timeout=timeout) as resp:
        if hasattr(resp, "geturl"):
            final_url = resp.geturl()
            require_https_url(final_url)
            if not allow_cross_origin and _origin(req.full_url) != _origin(final_url):
                raise urllib.error.URLError(
                    f"refusing cross-origin final URL {final_url} for {req.full_url}"
                )
        data = read_bounded(resp, max_bytes=max_bytes)
        headers = dict(resp.headers.items()) if getattr(resp, "headers", None) else {}
    if data[:2] == b"\x1f\x8b":
        data = decompress_gzip_bounded(data, max_bytes=max_gzip_bytes)
    return data, headers
