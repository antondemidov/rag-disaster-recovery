"""Configuration management using Pydantic Settings v2."""

from typing import Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # AWS settings
    # Use BEDROCK_REGION to avoid clashing with the shell's AWS_REGION env var,
    # which is set by aws-vault and reflects the caller's region, not the target.
    bedrock_region: str = "us-east-1"
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    aws_session_token: Optional[str] = None

    @property
    def aws_region(self) -> str:
        return self.bedrock_region

    # Bedrock model settings
    bedrock_embedding_model: str = "amazon.titan-embed-text-v2:0"
    bedrock_llm_model: str = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"

    # Database settings
    database_host: str = "localhost"
    database_port: int = 5432
    database_name: str = "disaster_recovery"
    database_user: str = "postgres"
    database_password: str = "postgres"

    # API settings
    # Stored as a plain comma-separated string in .env; parsed into list by validator.
    api_keys: str = "dev_key_1,dev_key_2"
    log_level: str = "INFO"

    # RAG settings
    top_k_results: int = 5
    max_context_length: int = 6000

    # ---------------------------------------------------------------------------
    # Multi-region settings
    # ---------------------------------------------------------------------------
    # Comma-separated list of regions in priority order, e.g. "us-east-1,eu-west-1"
    # The first entry is the primary region; the rest are DR candidates.
    aws_regions: str = "us-east-1"

    # Comma-separated DATABASE_HOST values matching the aws_regions order.
    # If only one value is given it is reused for all regions.
    # e.g. "primary-db.us-east-1.rds.amazonaws.com,dr-db.eu-west-1.rds.amazonaws.com"
    database_hosts: str = ""

    # How often (seconds) the health-check poller re-evaluates the primary region.
    region_health_check_interval: int = 30

    # Minimum consecutive failures before a region is considered unhealthy.
    region_failure_threshold: int = 2

    @property
    def api_key_list(self) -> list[str]:
        """Return api_keys as a parsed list."""
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    @property
    def region_list(self) -> list[str]:
        """Ordered list of AWS regions: primary first, then DR candidates."""
        return [r.strip() for r in self.aws_regions.split(",") if r.strip()]

    @property
    def primary_region(self) -> str:
        return self.region_list[0]

    @property
    def dr_regions(self) -> list[str]:
        return self.region_list[1:]

    @property
    def database_host_map(self) -> dict[str, str]:
        """Map each region to its database host.

        If database_hosts is not set, falls back to database_host for all regions.
        """
        hosts_raw = self.database_hosts or self.database_host
        hosts = [h.strip() for h in hosts_raw.split(",") if h.strip()]
        regions = self.region_list
        if len(hosts) == 1:
            return {r: hosts[0] for r in regions}
        return dict(zip(regions, hosts))

    @property
    def database_url(self) -> str:
        """Build psycopg connection string for the primary region."""
        host = self.database_host_map.get(self.primary_region, self.database_host)
        return (
            f"postgresql+psycopg://{self.database_user}:{self.database_password}"
            f"@{host}:{self.database_port}/{self.database_name}"
        )

    def database_url_for_region(self, region: str) -> str:
        """Build psycopg connection string for a specific region."""
        host = self.database_host_map.get(region, self.database_host)
        return (
            f"postgresql+psycopg://{self.database_user}:{self.database_password}"
            f"@{host}:{self.database_port}/{self.database_name}"
        )

    def get_boto3_kwargs(self) -> dict:
        """Return kwargs dict for boto3.client() creation.

        If explicit credentials are provided, includes them.
        Otherwise relies on boto3's default credential chain
        (IAM role, aws-vault, AWS CLI profile, environment vars).
        """
        kwargs: dict = {"region_name": self.aws_region}
        if self.aws_access_key_id and self.aws_secret_access_key:
            kwargs["aws_access_key_id"] = self.aws_access_key_id
            kwargs["aws_secret_access_key"] = self.aws_secret_access_key
            if self.aws_session_token:
                kwargs["aws_session_token"] = self.aws_session_token
        return kwargs


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Return cached Settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
