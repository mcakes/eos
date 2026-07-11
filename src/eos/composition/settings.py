"""Configuration. Read from the environment or a `.env` file."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Profile(StrEnum):
    HOME = "home"
    """Free sources. Intraday is synthetic. Nothing is point-in-time."""
    WORK = "work"
    """Vendor feed. Real intraday, real point-in-time reference data."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EOS_", env_file=".env", extra="ignore")

    profile: Profile = Profile.HOME
    cache_dir: Path = Field(default=Path(".cache/market_data"))
    cache_refresh: bool = False
    synthetic_seed: int = 0
