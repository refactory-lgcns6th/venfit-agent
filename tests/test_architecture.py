"""Check explicit imports. Runtime authorization is tested separately."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("src/venfit_agent")
# Keep these exceptions narrow. Adding a new client needs an explicit review.
BOUNDARIES = {
    "harness/model.py": ("anthropic", "boto3", "botocore", "langchain_aws", "langchain_anthropic"),
    "clients/backend.py": ("httpx", "requests", "aiohttp", "urllib.request", "http.client"),
    "persistence/checkpoint.py": ("langgraph.checkpoint.postgres", "psycopg", "psycopg_pool"),
    "": ("openai", "smtplib", "imaplib", "neo4j", "elasticsearch", "sqlalchemy", "asyncpg"),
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
    return errors


@pytest.mark.parametrize(
    ("file", "source", "blocked"),
    [
        ("orchestrators/buyer.py", "import httpx as client", True),
        ("agents/quote.py", "from langchain_aws import ChatBedrock", True),
        ("agents/vendor.py", "from neo4j import GraphDatabase", True),
        ("harness/model.py", "import boto3", False),
        ("harness/model.py", "import smtplib", True),
        ("clients/backend.py", "import httpx", False),
        ("clients/backend.py", "from psycopg import connect", True),
        ("persistence/checkpoint.py", "from langgraph.checkpoint import postgres", False),
        ("orchestrators/buyer.py", "from langgraph.checkpoint import postgres", True),
    ],
)
def test_import_rule(file, source, blocked):
    assert bool(restricted_imports(PACKAGE / file, source)) is blocked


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
