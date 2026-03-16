# Disaster Recovery Chatbot

A RAG-powered chatbot that provides actionable, step-by-step guidance during infrastructure incidents. Ask it things like:

- *"Replication lag is increasing on the main DB, what do I do?"*
- *"4xx errors are spiking on the load balancer"*
- *"Redis is down and the cache stampede has started"*

The system uses **AWS Bedrock** (Amazon Titan Embeddings + Claude) and **PostgreSQL/pgvector** to retrieve relevant runbooks and synthesize incident-specific guidance.

---

## How It Works

```
Seed phase
──────────
SCENARIOS registry ──► Claude generates runbook ──► chunk ──► Titan Embeddings ──► pgvector

Query phase
───────────
User question ──► Titan Embeddings ──► pgvector cosine search ──► top-K chunks ──► Claude ──► answer + sources
```

The knowledge base ships with **75 built-in DR scenarios across 10 categories** (DB replication lag, LB 4xx/5xx spikes, Redis down, EKS OOM kills, DNS failures, …). You can also add your own — see [Custom Scenarios](#custom-scenarios).

---

## Local Development

### Prerequisites

| Tool | Version |
|---|---|
| Python | 3.12 |
| Docker + Docker Compose | any recent version |
| AWS credentials | with `bedrock:InvokeModel` permission |

### 1. Clone and install

```bash
git clone <repo-url>
cd rag_chat_disaster_recovery

python3.12 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and fill in your AWS credentials and region:

```dotenv
# Use BEDROCK_REGION (not AWS_REGION) to avoid collision with the shell variable
# set by aws-vault. The us.anthropic.* cross-region inference profile only works
# from us-east-1 — changing this will break the LLM model ID.
BEDROCK_REGION=us-east-1

AWS_ACCESS_KEY_ID=AKIA...
AWS_SECRET_ACCESS_KEY=...
# If using aws-vault or STS, also set:
# AWS_SESSION_TOKEN=...

BEDROCK_EMBEDDING_MODEL=amazon.titan-embed-text-v2:0
BEDROCK_LLM_MODEL=us.anthropic.claude-sonnet-4-5-20250929-v1:0

DATABASE_HOST=localhost
DATABASE_PORT=5432
DATABASE_NAME=disaster_recovery
DATABASE_USER=postgres
DATABASE_PASSWORD=postgres

API_KEYS=dev_key_1,dev_key_2
```

> **AWS credentials alternatives:**
> - **aws-vault (recommended):** `aws-vault exec <profile> -- python -m src.cli.seed`
>   aws-vault injects `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_SESSION_TOKEN`
>   automatically — all three are picked up by the app. Do **not** set `AWS_REGION` in `.env`
>   when using aws-vault; use `BEDROCK_REGION` instead (already set above).
> - Use an IAM role attached to your EC2/ECS task (no keys needed in production)

### 3. Start the database

```bash
docker-compose up -d
# PostgreSQL 15 with pgvector starts on localhost:5432
```

### 4. Seed the knowledge base

This calls Claude once per scenario to generate a structured runbook, then chunks and embeds each one into pgvector.

```bash
# Seed all 75 built-in scenarios (~60–70 min, ~1 200 chunks stored)
python -m src.cli.seed

# With aws-vault (recommended — handles STS session token automatically)
aws-vault exec <profile> -- python -m src.cli.seed

# Seed a specific category only (~5–12 min)
python -m src.cli.seed --category database

# Preview what would be generated, without writing to DB
python -m src.cli.seed --dry-run

# Re-generate scenarios that already exist
python -m src.cli.seed --force

# List all available built-in scenarios
python -m src.cli.seed --list
```

Each scenario takes ~45–55 seconds (Claude generation + chunking + embedding). Full seeding produces ~1 200 chunks (~5 MB) in PostgreSQL.

### 5. Start the API server

```bash
python -m uvicorn src.api.main:app --reload --port 8000
```

### 6. Query the chatbot

```bash
# Basic query
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev_key_1" \
  -d '{"query": "Replication lag is increasing on the main DB"}' | python3 -m json.tool

# Category-filtered query (faster, more precise)
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev_key_1" \
  -d '{"query": "4xx errors spiking", "category": "load_balancer"}' | python3 -m json.tool

# Health check (no auth required)
curl http://localhost:8000/health
```

The API returns a JSON response:

```json
{
  "answer": "## Immediate Actions (first 5 minutes)\n\n1. Check ALB access logs...",
  "sources": [
    {
      "doc_id": "load_balancer_4xx_spike",
      "doc_title": "Load Balancer: 4Xx Spike",
      "category": "load_balancer",
      "severity": "high",
      "similarity": 0.923
    }
  ],
  "chunks_found": 5,
  "category_filter": "load_balancer"
}
```

**Interactive API docs:** http://localhost:8000/docs

---

## Custom Scenarios

You can add your own runbooks in three ways.

### Option A — YAML file (recommended for multiple scenarios)

Create a YAML file in `scenarios/`:

```yaml
# scenarios/my_runbooks.yaml
scenarios:

  # Provide your own runbook content directly
  - category: database
    name: aurora_read_replica_lag
    severity: critical
    title: "Aurora: Read Replica Falling Behind"
    tags: [aurora, rds, replication, lag]
    content: |
      ## Aurora Read Replica Lag

      ### Immediate Mitigation
      1. Route traffic to writer endpoint...
      ...

  # Let Claude generate the runbook for you
  - category: infrastructure
    name: eks_node_not_ready
    severity: high
    tags: [kubernetes, eks, node, not-ready]
    generate: true
    description: >
      We run EKS 1.29 on m5.xlarge spot instances. Include AWS CLI
      and kubectl commands.
```

```bash
python -m src.cli.add --file scenarios/my_runbooks.yaml

# Preview without writing to DB
python -m src.cli.add --file scenarios/my_runbooks.yaml --dry-run

# Overwrite if already seeded
python -m src.cli.add --file scenarios/my_runbooks.yaml --force
```

See `scenarios/custom_example.yaml` for a fully annotated example.

### Option B — Single Markdown / text file

If you have a runbook written as a Markdown file:

```bash
python -m src.cli.add \
  --content-file runbooks/redis_oom.md \
  --category cache \
  --name redis_oom \
  --severity critical \
  --tags "redis,oom,memory,eviction"
```

### Option C — Generate a one-off scenario via Claude

```bash
python -m src.cli.add \
  --generate \
  --category database \
  --name aurora_failover \
  --severity critical \
  --tags "aurora,failover,rds,postgresql" \
  --description "We use Aurora MySQL 8.0 with a multi-AZ setup. Include RDS-specific CLI commands."
```

### Available categories

| Category | Scenarios | Examples |
|---|---|---|
| `database` | 12 | replication lag, connection pool exhaustion, deadlocks, PITR |
| `application` | 10 | memory leak, OOM kill, CPU spike, failed deployment |
| `infrastructure` | 10 | disk full, network partition, DNS failure |
| `multi_region` | 10 | regional failover, cross-region replication lag |
| `load_balancer` | 8 | 4xx/5xx spikes, SSL cert expiry, unhealthy targets |
| `kubernetes` | 7 | pod crash loops, node pressure, eviction |
| `cache` | 3 | Redis down, cache stampede |
| `queue` | 3 | consumer lag, dead letter queue |
| `security` | 6 | credential rotation, IAM policy lockout |
| `monitoring` | 6 | alert storm, metrics gap, log pipeline failure |

You can use any category string — it's a free-form label.

---

## AWS Deployment

The recommended production setup deploys the API as an **ECS Fargate** service behind an **Application Load Balancer**, with **RDS PostgreSQL** (pgvector) for the vector store.

### Architecture

```
Internet ──► ALB ──► ECS Fargate (API) ──► RDS PostgreSQL (pgvector)
                                       ──► AWS Bedrock (Titan + Claude)

ECR ──► ECS task definition
```

### Step 1 — Enable Bedrock model access

1. Open the [AWS Bedrock console](https://console.aws.amazon.com/bedrock/home)
2. Go to **Model access** → **Manage model access**
3. Enable:
   - `Amazon Titan Embeddings V2 - Text`
   - `Claude Sonnet` (under Anthropic — choose the model matching `BEDROCK_LLM_MODEL` in your `.env`)
4. Wait for access to be granted (usually immediate for Titan, a few minutes for Claude)

> Models must be enabled in the **same AWS region** you deploy to.

### Step 2 — Set up RDS PostgreSQL with pgvector

```bash
# Create a PostgreSQL 15 instance (db.t3.medium or larger)
aws rds create-db-instance \
  --db-instance-identifier dr-chatbot-db \
  --db-instance-class db.t3.medium \
  --engine postgres \
  --engine-version 15 \
  --master-username postgres \
  --master-user-password <your-password> \
  --allocated-storage 20 \
  --db-name disaster_recovery \
  --vpc-security-group-ids <sg-id> \
  --no-publicly-accessible

# Once the instance is available, connect and enable pgvector
psql -h <rds-endpoint> -U postgres -d disaster_recovery \
  -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

Or use the AWS console: RDS → Create database → PostgreSQL 15, then connect and run the extension command.

### Step 3 — Build and push the Docker image

```bash
# Create ECR repository
aws ecr create-repository --repository-name dr-chatbot --region us-east-1

# Authenticate Docker to ECR
aws ecr get-login-password --region us-east-1 \
  | docker login --username AWS --password-stdin \
    <account-id>.dkr.ecr.us-east-1.amazonaws.com

# Build and push
docker build -t dr-chatbot .
docker tag dr-chatbot:latest \
  <account-id>.dkr.ecr.us-east-1.amazonaws.com/dr-chatbot:latest
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/dr-chatbot:latest
```

### Step 4 — Store secrets in AWS Secrets Manager

```bash
aws secretsmanager create-secret \
  --name dr-chatbot/env \
  --secret-string '{
    "DATABASE_HOST": "<rds-endpoint>",
    "DATABASE_PASSWORD": "<your-password>",
    "API_KEYS": "<your-prod-api-key>"
  }'
```

### Step 5 — Create an IAM role for ECS

The ECS task needs permission to call Bedrock and read Secrets Manager.

```bash
# Create task execution role
aws iam create-role \
  --role-name dr-chatbot-task-role \
  --assume-role-policy-document '{
    "Version": "2012-10-17",
    "Statement": [{
      "Effect": "Allow",
      "Principal": {"Service": "ecs-tasks.amazonaws.com"},
      "Action": "sts:AssumeRole"
    }]
  }'

# Attach Bedrock permissions
aws iam put-role-policy \
  --role-name dr-chatbot-task-role \
  --policy-name BedrockInvokeModel \
  --policy-document '{
    "Version": "2012-10-17",
    "Statement": [{
      "Effect": "Allow",
      "Action": ["bedrock:InvokeModel"],
      "Resource": "*"
    }]
  }'

# Attach Secrets Manager read permission
aws iam attach-role-policy \
  --role-name dr-chatbot-task-role \
  --policy-arn arn:aws:iam::aws:policy/SecretsManagerReadWrite
```

Also attach `AmazonECSTaskExecutionRolePolicy` to the **execution role** (separate from the task role):

```bash
aws iam attach-role-policy \
  --role-name ecsTaskExecutionRole \
  --policy-arn arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy
```

### Step 6 — Create ECS cluster and task definition

```bash
# Create cluster
aws ecs create-cluster --cluster-name dr-chatbot

# Register task definition (adjust CPU/memory as needed)
aws ecs register-task-definition --cli-input-json '{
  "family": "dr-chatbot",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "512",
  "memory": "1024",
  "executionRoleArn": "arn:aws:iam::<account-id>:role/ecsTaskExecutionRole",
  "taskRoleArn": "arn:aws:iam::<account-id>:role/dr-chatbot-task-role",
  "containerDefinitions": [{
    "name": "dr-chatbot",
    "image": "<account-id>.dkr.ecr.us-east-1.amazonaws.com/dr-chatbot:latest",
    "portMappings": [{"containerPort": 8000, "protocol": "tcp"}],
    "environment": [
      {"name": "BEDROCK_REGION",        "value": "us-east-1"},
      {"name": "DATABASE_PORT",         "value": "5432"},
      {"name": "DATABASE_NAME",         "value": "disaster_recovery"},
      {"name": "DATABASE_USER",         "value": "postgres"},
      {"name": "BEDROCK_EMBEDDING_MODEL","value": "amazon.titan-embed-text-v2:0"},
      {"name": "BEDROCK_LLM_MODEL",     "value": "us.anthropic.claude-sonnet-4-5-20250929-v1:0"},
      {"name": "LOG_LEVEL",             "value": "INFO"}
    ],
    "secrets": [
      {"name": "DATABASE_HOST",     "valueFrom": "arn:aws:secretsmanager:us-east-1:<account-id>:secret:dr-chatbot/env:DATABASE_HOST::"},
      {"name": "DATABASE_PASSWORD", "valueFrom": "arn:aws:secretsmanager:us-east-1:<account-id>:secret:dr-chatbot/env:DATABASE_PASSWORD::"},
      {"name": "API_KEYS",          "valueFrom": "arn:aws:secretsmanager:us-east-1:<account-id>:secret:dr-chatbot/env:API_KEYS::"}
    ],
    "logConfiguration": {
      "logDriver": "awslogs",
      "options": {
        "awslogs-group": "/ecs/dr-chatbot",
        "awslogs-region": "us-east-1",
        "awslogs-stream-prefix": "ecs"
      }
    }
  }]
}'
```

### Step 7 — Create ALB and ECS service

```bash
# Create CloudWatch log group
aws logs create-log-group --log-group-name /ecs/dr-chatbot

# Create ALB target group
aws elbv2 create-target-group \
  --name dr-chatbot-tg \
  --protocol HTTP \
  --port 8000 \
  --vpc-id <vpc-id> \
  --target-type ip \
  --health-check-path /health

# Create ALB
aws elbv2 create-load-balancer \
  --name dr-chatbot-alb \
  --subnets <public-subnet-1> <public-subnet-2> \
  --security-groups <alb-sg-id>

# Create listener
aws elbv2 create-listener \
  --load-balancer-arn <alb-arn> \
  --protocol HTTP \
  --port 80 \
  --default-actions Type=forward,TargetGroupArn=<tg-arn>

# Create ECS service
aws ecs create-service \
  --cluster dr-chatbot \
  --service-name dr-chatbot-api \
  --task-definition dr-chatbot \
  --desired-count 1 \
  --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={
    subnets=[<private-subnet-1>,<private-subnet-2>],
    securityGroups=[<ecs-sg-id>],
    assignPublicIp=DISABLED
  }" \
  --load-balancers "targetGroupArn=<tg-arn>,containerName=dr-chatbot,containerPort=8000"
```

### Step 8 — Run the seeder on ECS (one-time task)

The seeder needs to run once to populate the database. Run it as a one-off ECS task using the same task definition but overriding the command:

```bash
aws ecs run-task \
  --cluster dr-chatbot \
  --task-definition dr-chatbot \
  --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={
    subnets=[<private-subnet-1>],
    securityGroups=[<ecs-sg-id>],
    assignPublicIp=DISABLED
  }" \
  --overrides '{
    "containerOverrides": [{
      "name": "dr-chatbot",
      "command": ["python", "-m", "src.cli.seed"]
    }]
  }'
```

Monitor the task logs in CloudWatch under `/ecs/dr-chatbot`.

### Step 9 — Verify deployment

```bash
# Get the ALB DNS name
aws elbv2 describe-load-balancers --names dr-chatbot-alb \
  --query 'LoadBalancers[0].DNSName' --output text

# Health check
curl http://<alb-dns>/health

# Query the chatbot
curl -X POST http://<alb-dns>/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <your-prod-api-key>" \
  -d '{"query": "DB replication lag is spiking"}'
```

### Updating the deployment

```bash
# Push new image
docker build -t dr-chatbot .
docker tag dr-chatbot:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/dr-chatbot:latest
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/dr-chatbot:latest

# Force a new ECS deployment
aws ecs update-service \
  --cluster dr-chatbot \
  --service dr-chatbot-api \
  --force-new-deployment
```

---

## Dockerfile

The project needs a `Dockerfile` to build the API image. Create one in the project root:

```dockerfile
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY .env.example .env.example

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## Running Tests

```bash
source venv/bin/activate
pytest tests/unit/ -v
pytest tests/ --cov=src --cov-report=html
```

---

## Project Structure

```
.
├── src/
│   ├── api/                  # FastAPI app (main.py, models.py, auth.py)
│   ├── cli/
│   │   ├── seed.py           # Seed built-in scenarios
│   │   └── add.py            # Add custom scenarios (YAML, file, or generate)
│   ├── database/             # SQLAlchemy models + connection manager
│   ├── embeddings/           # Bedrock Titan embeddings client
│   ├── generation/
│   │   ├── llm_client.py     # Bedrock Claude client
│   │   └── scenario_generator.py  # 75 built-in scenarios + chunking
│   ├── retrieval/            # pgvector semantic search
│   ├── rag/                  # Full RAG query pipeline
│   └── utils/                # Config (Pydantic Settings), logging
├── scenarios/
│   └── custom_example.yaml   # Annotated example for custom scenarios
├── tests/
│   └── unit/
├── docker-compose.yml        # Local PostgreSQL with pgvector
├── requirements.txt
└── .env.example
```

---

## Estimated AWS Costs

| Service | Spec | $/month (approx) |
|---|---|---|
| RDS PostgreSQL | db.t3.medium, 20 GB | ~$60 |
| ECS Fargate | 0.5 vCPU / 1 GB, 1 task | ~$15 |
| ALB | 1 LCU | ~$20 |
| ECR | 1 GB storage | ~$0.10 |
| Bedrock Titan Embeddings | Seeding: ~100K tokens | ~$0.10 (one-time) |
| Bedrock Claude Sonnet | ~1000 queries/month | ~$5–15 |
| CloudWatch Logs | Basic logging | ~$2 |

Total: **~$100–115/month** for a low-traffic deployment. Scale RDS down to `db.t3.micro` (~$15/month) for dev/test environments.
