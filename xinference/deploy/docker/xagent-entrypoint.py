"""Start the bundled Xagent service with deployment-local persistent secrets."""

import os
import secrets
import tempfile
from base64 import urlsafe_b64encode
from pathlib import Path


def persistent_secret(name: str, value: str) -> str:
    path = Path("/data") / name
    if path.exists():
        return path.read_text().strip()
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / name
        temporary.write_text(value + "\n")
        temporary.chmod(0o600)
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
    return path.read_text().strip()


if __name__ == "__main__":
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        os.environ.pop(name, None)
    if not os.environ.get("XAGENT_JWT_SECRET"):
        os.environ["XAGENT_JWT_SECRET"] = persistent_secret(
            "jwt-secret", secrets.token_urlsafe(48)
        )
    if not os.environ.get("ENCRYPTION_KEY"):
        os.environ["ENCRYPTION_KEY"] = persistent_secret(
            "encryption-key", urlsafe_b64encode(secrets.token_bytes(32)).decode()
        )
    executable = "/opt/xagent/bin/xagent"
    os.execv(executable, [executable, "--host", "0.0.0.0", "--port", "8000"])
