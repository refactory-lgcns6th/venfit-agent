"""Check repository files without opening private data or following external links."""

import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]


def git_files(*args):
    files = subprocess.check_output(["git", "ls-files", "-z", *args], cwd=ROOT)
    return {Path(name) for name in files.decode("utf-8").split("\0") if name}


def private_path(path: Path) -> bool:
    return (
        "ground_truth" in path.parts
        or path.parts[:2] == ("evals", "reports")
        or (path.name.startswith(".env") and path.name != ".env.example")
        or path.suffix in {".pem", ".key", ".db", ".log"}
        or ".sqlite" in path.name
    )


def test_no_private_files_in_git():
    assert not {p for p in git_files("--cached") if private_path(p)}


@pytest.mark.parametrize("name", [".env", ".env.local", "evals/ground_truth/key.json", "dev.key"])
def test_private_files_are_ignored(name):
    assert private_path(Path(name))
    subprocess.run(["git", "check-ignore", "--no-index", "-q", name], cwd=ROOT, check=True)


def test_documentation():
    files = {
        p
        for p in git_files("--cached", "--others", "--exclude-standard")
        if not private_path(p) and (ROOT / p).is_file() and not (ROOT / p).is_symlink()
    }
    docs = {p for p in files if p.suffix.lower() == ".md"}
    assert Path("README.md") in docs
    instructions = {
        p.name for p in docs if p.parent == Path(".") and p.stem.lower() in {"agent", "agents"}
    }
    assert instructions == {"AGENTS.md"}
    errors = []
    for doc in sorted(docs):
        content = (ROOT / doc).read_text(encoding="utf-8")
        # shortcut: inline file links only. Add a Markdown parser if reference links are needed.
        for link in re.findall(r"\]\(([^)\s]+)\)", content):
            url = urlsplit(link)
            if url.scheme in {"http", "https", "mailto"} or not url.path:
                continue
            target = (ROOT / doc.parent / unquote(url.path)).resolve()
            if not target.is_relative_to(ROOT) or target.relative_to(ROOT) not in files:
                errors.append(f"{doc} → {link}")
    assert not errors, "\n".join(errors)
