"""Disaster recovery scenario generator using Claude via AWS Bedrock."""

import logging
import re

from src.generation.llm_client import BedrockLLMClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Scenario registry
# Each entry is (scenario_name, severity, tags)
# ---------------------------------------------------------------------------

SCENARIOS: dict[str, list[tuple[str, str, list[str]]]] = {
    "database": [
        (
            "replication_lag",
            "critical",
            ["replication", "postgresql", "lag", "read-replica", "streaming-replication"],
        ),
        (
            "connection_pool_exhaustion",
            "critical",
            ["connection-pool", "pgbouncer", "postgresql", "connections", "max-connections"],
        ),
        (
            "disk_full",
            "critical",
            ["disk", "storage", "postgresql", "wal", "table-bloat", "vacuum"],
        ),
        (
            "deadlock_storm",
            "high",
            ["deadlock", "postgresql", "transactions", "locking", "concurrency"],
        ),
        (
            "slow_queries_spike",
            "high",
            ["slow-queries", "postgresql", "performance", "indexes", "explain-analyze"],
        ),
        (
            "point_in_time_recovery",
            "critical",
            ["pitr", "backup", "restore", "postgresql", "wal-archive", "recovery"],
        ),
        (
            "rds_failover",
            "critical",
            ["rds", "aws", "failover", "multi-az", "postgresql", "aurora", "primary"],
        ),
        (
            "aurora_replica_promotion",
            "critical",
            ["aurora", "rds", "replica", "promotion", "failover", "mysql", "postgresql"],
        ),
        (
            "table_bloat_vacuum",
            "high",
            ["postgresql", "table-bloat", "vacuum", "autovacuum", "dead-tuples", "pg_stat"],
        ),
        (
            "max_connections_reached",
            "critical",
            ["postgresql", "max-connections", "pgbouncer", "connection-limit", "FATAL"],
        ),
        (
            "data_corruption_recovery",
            "critical",
            ["data-corruption", "postgresql", "recovery", "pg_dump", "restore", "integrity"],
        ),
        (
            "long_running_transaction",
            "high",
            ["long-transaction", "postgresql", "lock", "bloat", "autovacuum", "age"],
        ),
    ],
    "load_balancer": [
        (
            "4xx_spike",
            "high",
            ["4xx", "http-errors", "alb", "nginx", "client-errors", "load-balancer"],
        ),
        (
            "5xx_spike",
            "critical",
            ["5xx", "http-errors", "alb", "nginx", "server-errors", "load-balancer"],
        ),
        (
            "ssl_cert_expiry",
            "critical",
            ["ssl", "tls", "certificate", "expiry", "https", "alb", "acm"],
        ),
        (
            "all_targets_unhealthy",
            "critical",
            ["health-check", "alb", "target-group", "unhealthy", "load-balancer"],
        ),
        (
            "connection_timeout_spike",
            "high",
            ["timeout", "connection", "alb", "load-balancer", "keep-alive", "upstream"],
        ),
        (
            "alb_502_bad_gateway",
            "critical",
            ["502", "bad-gateway", "alb", "nginx", "upstream", "ecs", "target-group"],
        ),
        (
            "ddos_traffic_spike",
            "critical",
            ["ddos", "traffic-spike", "waf", "rate-limiting", "shield", "alb", "cloudfront"],
        ),
        (
            "sticky_session_failure",
            "high",
            ["sticky-session", "session-affinity", "alb", "cookie", "load-balancer"],
        ),
    ],
    "application": [
        (
            "memory_leak",
            "high",
            ["memory", "leak", "oom", "heap", "java", "python", "jvm", "gc"],
        ),
        (
            "oom_kill",
            "critical",
            ["oom", "out-of-memory", "kill", "linux", "cgroup", "kubernetes", "container"],
        ),
        (
            "cpu_spike",
            "high",
            ["cpu", "load", "performance", "profiling", "hotspot", "throttling"],
        ),
        (
            "failed_deployment_rollback",
            "critical",
            ["deployment", "rollback", "kubernetes", "ecs", "blue-green", "canary", "helm"],
        ),
        (
            "thread_pool_exhaustion",
            "critical",
            ["thread-pool", "java", "python", "concurrency", "blocking", "deadlock", "workers"],
        ),
        (
            "container_crash_loop",
            "critical",
            ["crash-loop", "container", "kubernetes", "ecs", "restart", "exit-code", "docker"],
        ),
        (
            "config_secret_missing",
            "critical",
            ["config", "secret", "env-var", "startup-failure", "secrets-manager", "vault"],
        ),
        (
            "api_rate_limit_breach",
            "high",
            ["rate-limit", "429", "throttle", "api", "quota", "backoff", "retry"],
        ),
        (
            "cascading_service_failure",
            "critical",
            ["cascade", "circuit-breaker", "dependency", "timeout", "bulkhead", "resilience"],
        ),
        (
            "graceful_shutdown_timeout",
            "high",
            ["graceful-shutdown", "sigterm", "kubernetes", "ecs", "drain", "in-flight"],
        ),
    ],
    "infrastructure": [
        (
            "disk_full_server",
            "critical",
            ["disk", "storage", "linux", "df", "du", "inode", "log-rotation"],
        ),
        (
            "network_partition",
            "critical",
            ["network", "partition", "split-brain", "connectivity", "vpc", "routing"],
        ),
        (
            "dns_failure",
            "critical",
            ["dns", "route53", "resolution", "nameserver", "propagation", "bind"],
        ),
        (
            "aws_region_outage",
            "critical",
            ["aws", "region-outage", "multi-region", "failover", "route53", "global-accelerator"],
        ),
        (
            "vpc_nat_gateway_failure",
            "critical",
            ["nat-gateway", "vpc", "aws", "outbound", "private-subnet", "internet"],
        ),
        (
            "iam_permission_lockout",
            "critical",
            ["iam", "permissions", "access-denied", "lockout", "aws", "policy", "role"],
        ),
        (
            "terraform_state_lock",
            "high",
            ["terraform", "state-lock", "dynamodb", "s3", "iac", "stuck", "force-unlock"],
        ),
        (
            "ssh_bastion_unreachable",
            "critical",
            ["ssh", "bastion", "jumphost", "connectivity", "security-group", "key-pair"],
        ),
        (
            "aws_service_quota_exceeded",
            "high",
            ["quota", "limit", "aws", "service-quota", "ec2", "vpc", "eni", "increase"],
        ),
        (
            "certificate_manager_renewal_failure",
            "critical",
            ["acm", "certificate", "renewal", "dns-validation", "route53", "https", "expiry"],
        ),
    ],
    "cache": [
        (
            "redis_down",
            "critical",
            ["redis", "cache", "down", "unavailable", "sentinel", "cluster", "failover"],
        ),
        (
            "cache_stampede",
            "high",
            ["cache", "stampede", "thundering-herd", "redis", "cold-start", "warming"],
        ),
        (
            "redis_memory_full",
            "critical",
            ["redis", "memory", "maxmemory", "eviction", "oom", "policy", "used_memory"],
        ),
        (
            "redis_replication_broken",
            "high",
            ["redis", "replication", "replica", "sync", "master", "sentinel", "cluster"],
        ),
        (
            "elasticache_failover",
            "critical",
            ["elasticache", "redis", "aws", "failover", "primary", "replica", "cluster-mode"],
        ),
    ],
    "queue": [
        (
            "consumer_lag_spike",
            "high",
            ["queue", "consumer-lag", "sqs", "kafka", "rabbitmq", "dead-letter", "backlog"],
        ),
        (
            "dead_letter_queue_overflow",
            "high",
            ["dlq", "dead-letter", "sqs", "kafka", "poison-message", "retry", "alert"],
        ),
        (
            "kafka_broker_down",
            "critical",
            ["kafka", "broker", "down", "partition", "leader", "isr", "replication-factor"],
        ),
        (
            "sqs_queue_stuck",
            "high",
            ["sqs", "queue", "stuck", "visibility-timeout", "inflight", "message-retention"],
        ),
        (
            "rabbitmq_memory_alarm",
            "critical",
            ["rabbitmq", "memory-alarm", "flow-control", "blocked", "connection", "producer"],
        ),
    ],
    "kubernetes": [
        (
            "node_not_ready",
            "critical",
            ["kubernetes", "node", "not-ready", "kubelet", "eks", "disk-pressure", "spot"],
        ),
        (
            "pod_eviction_cascade",
            "critical",
            ["kubernetes", "eviction", "pod", "resource-pressure", "node", "limits", "requests"],
        ),
        (
            "persistent_volume_stuck",
            "high",
            ["kubernetes", "pvc", "pv", "stuck", "terminating", "ebs", "efs", "storage-class"],
        ),
        (
            "ingress_controller_failure",
            "critical",
            ["kubernetes", "ingress", "nginx-ingress", "alb-ingress", "controller", "cert-manager"],
        ),
        (
            "horizontal_pod_autoscaler_failure",
            "high",
            ["hpa", "autoscaler", "kubernetes", "metrics-server", "scaling", "cpu", "memory"],
        ),
        (
            "etcd_disk_pressure",
            "critical",
            ["etcd", "kubernetes", "disk", "compaction", "defragmentation", "leader", "quorum"],
        ),
        (
            "image_pull_backoff",
            "high",
            ["imagepullbackoff", "kubernetes", "ecr", "docker", "registry", "credentials", "pull"],
        ),
    ],
    "security": [
        (
            "credentials_leaked",
            "critical",
            ["credentials", "leaked", "aws-keys", "secret", "rotation", "iam", "github"],
        ),
        (
            "ransomware_s3_bucket",
            "critical",
            ["ransomware", "s3", "encryption", "backup", "versioning", "object-lock", "recovery"],
        ),
        (
            "ddos_application_layer",
            "critical",
            ["ddos", "layer7", "waf", "cloudfront", "rate-limiting", "bot", "shield-advanced"],
        ),
        (
            "sql_injection_incident",
            "critical",
            ["sql-injection", "waf", "parameterized-query", "db-audit", "incident-response"],
        ),
    ],
    "monitoring": [
        (
            "alertmanager_silence_expired",
            "medium",
            ["alertmanager", "prometheus", "silence", "alert-fatigue", "pagerduty", "oncall"],
        ),
        (
            "metrics_ingestion_stopped",
            "high",
            ["prometheus", "metrics", "scraping", "tsdb", "grafana", "no-data", "cloudwatch"],
        ),
        (
            "log_pipeline_broken",
            "high",
            ["logs", "fluentd", "logstash", "cloudwatch-logs", "kinesis", "elasticsearch", "opensearch"],
        ),
        (
            "on_call_escalation_failure",
            "critical",
            ["oncall", "pagerduty", "escalation", "alert", "notification", "runbook", "rotation"],
        ),
    ],
    "multi_region": [
        (
            "active_region_full_outage",
            "critical",
            ["region-outage", "failover", "dr-region", "route53", "global-accelerator", "rto", "rpo"],
        ),
        (
            "cross_region_replication_lag",
            "critical",
            ["replication", "cross-region", "rds", "aurora", "dynamodb-global", "lag", "rpo"],
        ),
        (
            "dr_region_activation",
            "critical",
            ["dr-activation", "warm-standby", "pilot-light", "promotion", "dns-cutover", "runbook"],
        ),
        (
            "split_brain_multi_region",
            "critical",
            ["split-brain", "multi-region", "conflict", "aurora-global", "dynamodb", "consistency"],
        ),
        (
            "global_accelerator_health_check_failure",
            "critical",
            ["global-accelerator", "health-check", "endpoint-group", "traffic-dial", "failover"],
        ),
        (
            "route53_failover_dns_cutover",
            "critical",
            ["route53", "dns-failover", "health-check", "ttl", "latency-routing", "weighted"],
        ),
        (
            "cross_region_vpc_peering_failure",
            "high",
            ["vpc-peering", "cross-region", "transit-gateway", "routing", "connectivity"],
        ),
        (
            "rds_global_database_detach",
            "critical",
            ["rds", "aurora-global", "global-database", "detach", "promote", "secondary-region"],
        ),
        (
            "active_active_conflict_resolution",
            "high",
            ["active-active", "conflict", "dynamodb", "crdt", "eventual-consistency", "merge"],
        ),
        (
            "partial_region_degradation",
            "high",
            ["partial-outage", "az-failure", "degraded-region", "traffic-shift", "canary"],
        ),
    ],
}


def _build_generation_prompt(
    category: str, scenario_name: str, severity: str
) -> str:
    """Build the prompt used to ask Claude to generate a DR runbook."""
    human_name = scenario_name.replace("_", " ").title()
    return f"""Generate a comprehensive disaster recovery runbook for the following incident scenario:
Category: {category}
Scenario: {human_name}
Severity: {severity}

Create detailed documentation covering:
1. **Overview**: Brief description of this incident type and its impact
2. **Symptoms & Indicators**: What metrics spike, what log patterns appear, what alerts fire
3. **Immediate Mitigation** (first 5 minutes): Steps to stop the bleeding and reduce impact
4. **Investigation Steps**: How to diagnose root cause, useful commands, queries, and checks
5. **Recovery Procedure**: Step-by-step recovery process
6. **Verification**: How to confirm the system is back to normal
7. **Prevention**: Long-term fixes and improvements to prevent recurrence
8. **Relevant Commands**: Key commands, SQL queries, or API calls useful during this incident

Write as a practical runbook for an on-call engineer. Be specific, include real commands, queries, \
and configuration examples where applicable. Format the output in clean Markdown."""


class DisasterRecoveryScenarioGenerator:
    """Generates realistic DR incident knowledge documents using Claude via Bedrock."""

    SCENARIOS = SCENARIOS

    def __init__(self, llm_client: BedrockLLMClient) -> None:
        self.llm = llm_client

    def generate_scenario(
        self, category: str, scenario_name: str
    ) -> dict:
        """Generate a comprehensive DR runbook document for a single scenario.

        Args:
            category: Scenario category (e.g. "database", "load_balancer").
            scenario_name: Identifier for the scenario (e.g. "replication_lag").

        Returns:
            Dict with keys: doc_id, doc_title, content, category, severity, tags.
        """
        # Look up severity + tags from the registry, falling back to sensible defaults
        severity = "high"
        tags: list[str] = [category, scenario_name]

        for name, sev, scenario_tags in self.SCENARIOS.get(category, []):
            if name == scenario_name:
                severity = sev
                tags = scenario_tags
                break

        human_name = scenario_name.replace("_", " ").title()
        doc_id = f"{category}_{scenario_name}"
        doc_title = f"{category.replace('_', ' ').title()}: {human_name}"

        prompt = _build_generation_prompt(category, scenario_name, severity)
        logger.info("Generating scenario: %s / %s (severity=%s)", category, scenario_name, severity)

        content = self.llm.generate(prompt, max_tokens=4096, temperature=0.4)

        return {
            "doc_id": doc_id,
            "doc_title": doc_title,
            "content": content,
            "category": category,
            "severity": severity,
            "tags": tags,
        }

    def generate_all_scenarios(
        self, category_filter: str | None = None
    ) -> list[dict]:
        """Generate runbooks for all predefined scenarios.

        Args:
            category_filter: If provided, only generate scenarios in this category.

        Returns:
            List of scenario dicts (same structure as generate_scenario()).
        """
        results: list[dict] = []
        for cat, scenarios in self.SCENARIOS.items():
            if category_filter and cat != category_filter:
                continue
            for scenario_name, _severity, _tags in scenarios:
                try:
                    doc = self.generate_scenario(cat, scenario_name)
                    results.append(doc)
                    logger.info(
                        "Generated scenario %s/%s (%d chars)",
                        cat,
                        scenario_name,
                        len(doc["content"]),
                    )
                except Exception as exc:
                    logger.error(
                        "Failed to generate scenario %s/%s: %s",
                        cat,
                        scenario_name,
                        exc,
                    )
        return results


# ---------------------------------------------------------------------------
# Text chunking helpers (used by the CLI seeder)
# ---------------------------------------------------------------------------

def chunk_document(
    content: str,
    chunk_size: int = 1000,
    overlap_chars: int = 200,
) -> list[str]:
    """Split a document into overlapping chunks.

    Strategy:
    1. Split on double newlines (paragraph / section boundaries).
    2. Accumulate paragraphs until the chunk reaches ~chunk_size characters.
    3. Start the next chunk with the last paragraph of the previous chunk
       to create overlap.

    Args:
        content: Full document text.
        chunk_size: Target maximum characters per chunk.
        overlap_chars: Approximate overlap between consecutive chunks.

    Returns:
        List of text chunks.
    """
    # Normalise line endings and split on blank lines
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", content) if p.strip()]

    if not paragraphs:
        return [content] if content.strip() else []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    overlap_part: str = ""

    for para in paragraphs:
        para_len = len(para)

        # Start a new chunk when adding this paragraph would exceed the target size
        # (always include at least one paragraph even if it's longer than chunk_size)
        if current_len + para_len > chunk_size and current_parts:
            chunk_text = "\n\n".join(current_parts)
            chunks.append(chunk_text)

            # Determine overlap: include the last paragraph(s) up to overlap_chars
            overlap_parts: list[str] = []
            overlap_len = 0
            for part in reversed(current_parts):
                if overlap_len + len(part) <= overlap_chars:
                    overlap_parts.insert(0, part)
                    overlap_len += len(part)
                else:
                    break
            overlap_part = "\n\n".join(overlap_parts)

            # Start new chunk with the overlap
            current_parts = list(overlap_parts) if overlap_parts else []
            current_len = overlap_len

        current_parts.append(para)
        current_len += para_len

    # Flush the last chunk
    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks
