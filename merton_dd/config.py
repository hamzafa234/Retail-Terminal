"""Central configuration. All values come from environment variables (.env).

Everything has a working default except SEC_USER_AGENT, which SEC requires to
be your own name and email. See .env.example.
"""
import os

from dotenv import load_dotenv
load_dotenv()  # reads .env into os.environ

# --- Database ---
# The defaults match docker-compose.yml's db service, reached from your machine
# on port 5433. Inside Docker, compose overrides DB_HOST/DB_PORT to db:5432.
DB_NAME = os.environ.get("DB_NAME", "fin_data")
DB_USER = os.environ.get("DB_USER", "postgres")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "postgres")
DB_HOST = os.environ.get("DB_HOST", "localhost")
DB_PORT = os.environ.get("DB_PORT", "5433")

# --- SEC EDGAR ---
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "").strip()
SEC_HEADERS = {"User-Agent": SEC_USER_AGENT}


class ConfigError(Exception):
    pass


def check() -> None:
    """Called once at startup, so a missing setting gets a clear message instead of a crash later."""
    if not SEC_USER_AGENT:
        raise ConfigError(
            "SEC_USER_AGENT is not set. Copy .env.example to .env and put your name and "
            "email in it, e.g. SEC_USER_AGENT=\"Jane Doe jane@example.com\" "
            "(SEC requires this to identify who is downloading filings)."
        )
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Note: ANTHROPIC_API_KEY is not set, so the debt-structure step will be skipped "
              "and Monte Carlo will use a flat barrier.\n")
