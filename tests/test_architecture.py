"""Check explicit imports. Runtime authorization is tested separately."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("src/venfit_agent")
# Keep these exceptions narrow. Adding a new client needs an explicit review.
BOUNDARIES = {
    # Global bans take precedence over broader module exceptions.
    "": (
        "openai",
        "langchain_openai",
        "langchain_community.chat_models.ChatOpenAI",
        "langchain_community.chat_models.openai",
        "smtplib",
        "imaplib",
        "neo4j",
        "elasticsearch",
        "sqlalchemy",
        "asyncpg",
    ),
    "harness/model.py": (
        "anthropic",
        "boto3",
        "botocore",
        "langchain_aws",
        "langchain_anthropic",
        "langchain.chat_models",
        "langchain_community.chat_models",
    ),
    "clients/backend.py": ("httpx", "requests", "aiohttp", "urllib.request", "http.client"),
    # PyJWT downloads public keys, so it is also an outbound path.
    "service.py": ("jwt",),
    "persistence/checkpoint.py": (
        "langgraph.checkpoint.postgres",
        "psycopg",
        "psycopg2",
        "psycopg_pool",
    ),
    "persistence/cache.py": ("redis", "valkey"),
}


def restricted_imports(path: Path, source: str) -> list[str]:
    errors = []
    for node in ast.walk(ast.parse(source, filename=str(path))):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            modules = [f"{node.module}.{alias.name}" for alias in node.names]
        else:
            continue
        for module in modules:
            for owner, prefixes in BOUNDARIES.items():
                if owner and path == PACKAGE / owner:
                    continue
                if any(module == name or module.startswith(name + ".") for name in prefixes):
                    target = owner or "백엔드 도구 API 또는 허용된 모델 경로"
                    errors.append(f"{path}:{node.lineno} {module} 직접 사용 금지 → {target}")
                    break
    return errors


@pytest.mark.parametrize(
    ("file", "source", "blocked"),
    [
        ("orchestrators/buyer.py", "import httpx as client", True),
        ("orchestrators/buyer.py", "from langchain.chat_models import init_chat_model", True),
        ("orchestrators/buyer.py", "from langchain_community.chat_models import ChatOpenAI", True),
        ("orchestrators/buyer.py", "from langchain_community import chat_models", True),
        ("orchestrators/buyer.py", "import langchain_openai", True),
        ("orchestrators/buyer.py", "import psycopg2", True),
        ("orchestrators/buyer.py", "import redis.asyncio as redis", True),
        ("orchestrators/buyer.py", "from valkey import Valkey", True),
        ("orchestrators/buyer.py", "import langchain.agents.middleware", False),
        ("agents/quote.py", "from langchain_aws import ChatBedrock", True),
        ("agents/vendor.py", "from neo4j import GraphDatabase", True),
        ("harness/model.py", "import boto3", False),
        ("harness/model.py", "from langchain.chat_models import init_chat_model", False),
        ("harness/model.py", "from langchain_community import chat_models", False),
        ("harness/model.py", "from langchain_openai import ChatOpenAI", True),
        ("harness/model.py", "from langchain_community.chat_models import ChatOpenAI", True),
        ("harness/model.py", "from langchain_community.chat_models.openai import ChatOpenAI", True),
        ("harness/model.py", "import smtplib", True),
        ("clients/backend.py", "import httpx", False),
        ("service.py", "import jwt", False),
        ("chat.py", "from jwt import PyJWKClient", True),
        ("clients/backend.py", "from psycopg import connect", True),
        ("persistence/checkpoint.py", "from langgraph.checkpoint import postgres", False),
        ("persistence/checkpoint.py", "from psycopg2 import connect", False),
        ("persistence/cache.py", "import redis.asyncio", False),
        ("persistence/cache.py", "from valkey import Valkey", False),
        ("persistence/cache.py", "import psycopg2", True),
        ("orchestrators/buyer.py", "from langgraph.checkpoint import postgres", True),
    ],
)
def test_import_rule(file, source, blocked):
    assert len(restricted_imports(PACKAGE / file, source)) == (1 if blocked else 0)


def test_product_imports():
    files = [
        path
        for path in sorted((ROOT / "src").rglob("*.py"))
        if "ground_truth" not in path.parts and not path.is_symlink()
    ]
    if not files:
        pytest.skip("src에 제품 코드가 생기면 실제 모듈에도 적용합니다.")
    errors = []
    for path in files:
        errors.extend(restricted_imports(path.relative_to(ROOT), path.read_text(encoding="utf-8")))
    assert not errors, "\n".join(errors)
