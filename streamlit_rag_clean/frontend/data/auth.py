"""Role switch rules that do not depend on Streamlit.

DEMO ONLY. This is a local role switch, not authentication. The backend has no
login, tokens or API keys, so anyone who can reach the API can read every
complaint without going through this screen. Real authentication must be added
to the backend before any production use.
"""

import hmac

ROLE_USER = "user"
ROLE_MANAGER = "manager"

MANAGER_USERNAME = "admin"
MANAGER_PASSWORD = "admin123"
MANAGER_DISPLAY_NAME = "Manager"


def validate_user_name(full_name: str | None) -> list[str]:
    """Return a list of error messages. An empty list means the name is valid."""
    if not (full_name or "").strip():
        return ["Please enter a full name."]
    return []


def check_manager_credentials(username: str | None, password: str | None) -> bool:
    """Compare against the demo manager account in constant time."""
    username_ok = hmac.compare_digest((username or "").strip().encode(), MANAGER_USERNAME.encode())
    password_ok = hmac.compare_digest((password or "").encode(), MANAGER_PASSWORD.encode())
    return username_ok and password_ok
