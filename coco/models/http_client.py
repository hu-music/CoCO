"""Small HTTP transport; paid POST requests are never automatically retried."""

import json
import os
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request


class ServiceError(RuntimeError):
    pass


def load_environment(path):
    """Read local settings without executing shell statements or replacing env vars."""
    path = Path(path)
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or not key.replace("_", "").isalnum():
            raise ValueError("Invalid local .env entry")
        os.environ.setdefault(key, value.strip().strip("\"'"))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward a service credential to a redirect target.
        return None


class HttpClient:
    def __init__(self, base_url, api_key, timeout=120, direct=False):
        if not api_key or api_key.lower().startswith(("replace", "your-", "placeholder")):
            raise ValueError("Set a real API key in the local environment, not the public example")
        parts = urllib.parse.urlsplit(base_url)
        if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in {"localhost", "127.0.0.1"}):
            raise ValueError("API base URL must use HTTPS (localhost HTTP is allowed for tests)")
        self.base_url, self.key, self.timeout = base_url.rstrip("/"), api_key, timeout
        handlers = [NoRedirect()]
        if direct:
            handlers.append(urllib.request.ProxyHandler({}))
        self.opener = urllib.request.build_opener(*handlers)
        self.public_opener = urllib.request.build_opener(*([urllib.request.ProxyHandler({})] if direct else []))

    def request(self, method, route, payload=None, body=None, content_type=None):
        if not route.startswith("/") or route.startswith("//"):
            raise ValueError("API route must be relative to the configured service")
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            content_type = "application/json"
        headers = {"Authorization": "Bearer " + self.key, "Accept": "application/json"}
        if content_type:
            headers["Content-Type"] = content_type
        request = urllib.request.Request(self.base_url + route, data=body, headers=headers, method=method)
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                data = response.read(8 * 1024 * 1024 + 1)
            if len(data) > 8 * 1024 * 1024:
                raise ServiceError("Service response exceeds the size limit")
            result = json.loads(data)
            if not isinstance(result, dict):
                raise ServiceError("Service returned a non-object response")
            return result
        except urllib.error.HTTPError as error:
            # Do not echo service bodies: they can contain credentials or private input.
            raise ServiceError(f"Service returned HTTP {error.code}; check credentials, balance and request settings") from None
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise ServiceError(f"Service connection failed ({type(error).__name__}); POST was not retried") from None
        except (UnicodeError, json.JSONDecodeError):
            raise ServiceError("Service did not return valid JSON") from None

    def download(self, url, destination, limit=128 * 1024 * 1024):
        if urllib.parse.urlsplit(url).scheme not in {"http", "https"}:
            raise ServiceError("Download URL must use HTTP(S)")
        destination = Path(destination)
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            with self.public_opener.open(url, timeout=self.timeout) as response, temporary.open("wb") as output:
                total = 0
                while block := response.read(65536):
                    total += len(block)
                    if total > limit:
                        raise ServiceError("Download exceeds the size limit")
                    output.write(block)
            if not total:
                raise ServiceError("Downloaded empty audio")
            temporary.replace(destination)
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise ServiceError(f"Audio download failed ({type(error).__name__}); the remote task is preserved") from None
        finally:
            temporary.unlink(missing_ok=True)
