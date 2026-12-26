"""Optional user authentication service (bcrypt when installed, PBKDF2-HMAC stdlib fallback)."""

from __future__ import annotations

import hashlib
import hmac
import os

try:
    import bcrypt  # type: ignore
except ImportError:  # pragma: no cover
    bcrypt = None

from cardynex_core.storage.repository import HealthRepository

_PBKDF2_PREFIX = b"pbkdf2_sha256$"
_PBKDF2_ITERATIONS = 200_000


def _hash_password(password: str) -> bytes:
    encoded = password.encode("utf-8")
    if bcrypt is not None:
        return bcrypt.hashpw(encoded, bcrypt.gensalt())
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", encoded, salt, _PBKDF2_ITERATIONS)
    return _PBKDF2_PREFIX + salt.hex().encode("ascii") + b"$" + digest.hex().encode("ascii")


def _verify_password(password: str, stored_hash: bytes) -> bool:
    encoded = password.encode("utf-8")
    if stored_hash.startswith(_PBKDF2_PREFIX):
        parts = stored_hash.decode("ascii").split("$")
        if len(parts) != 3:
            return False
        salt = bytes.fromhex(parts[1])
        expected = bytes.fromhex(parts[2])
        actual = hashlib.pbkdf2_hmac("sha256", encoded, salt, _PBKDF2_ITERATIONS)
        return hmac.compare_digest(actual, expected)
    if bcrypt is not None:
        return bool(bcrypt.checkpw(encoded, stored_hash))
    raise RuntimeError(
        "Stored password uses bcrypt format, but the `bcrypt` package is not installed."
    )


class UserAuthService:
    """User registration and credential verification backed by HealthRepository."""

    def __init__(self, repository: HealthRepository) -> None:
        self.repository = repository

    def register_user(
        self,
        username: str,
        name: str,
        email: str,
        password: str,
    ) -> bool:
        if not username or not password:
            raise ValueError("username and password must be non-empty.")
        hashed = _hash_password(password)
        return self.repository.insert_user(username, name, email, hashed)

    def authenticate_user(self, username: str, password: str) -> bool:
        stored_hash = self.repository.get_user_password_hash(username)
        if not stored_hash:
            return False
        return _verify_password(password, stored_hash)
