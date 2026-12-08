"""Build the course's submission folder from this repo.

Run from the repo root (on Nuvolos, with the base Python):

    python -m scripts.make_submission "/files/Project Submission 2"
    python -m scripts.make_submission "/files/Final Project Submission"    # Stage 5

The course runs `main.py` from that folder and expects our other code in
`additional_files/` (see the README there). This copies `main.py` and
`requirements.txt` into the folder and the runtime packages into
`additional_files/`, replacing what a previous run put there. The folder's
README.md, report.pdf and presentation.pdf are never touched.

`main.py` is copied as it is, so on Nuvolos (where the clone's `main.py`
holds the bot credentials, kept out of git with skip-worktree) the folder is
ready to run. The script says whether the credentials are set, never what
they are, and finally imports `main` from the folder as the grader would.
"""

import os
import re
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOP_FILES = ("main.py", "requirements.txt")
PACKAGES = ("bot", "config", "guardrails", "kg", "llm", "nlq", "rag", "recsys", "router")
ADDITIONAL = "additional_files"
_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".cache", ".env", "*.log")
_CREDENTIAL_RE = re.compile(r'^(BOT_USERNAME|BOT_PASSWORD)\s*=\s*"(.*)"', re.MULTILINE)
# Imported in the target folder: every package must come from additional_files/.
_SMOKE = (
    "import main, bot, config, guardrails, kg, llm, nlq, rag, recsys, router\n"
    "packages = (bot, config, guardrails, kg, llm, nlq, rag, recsys, router)\n"
    "bad = [m.__name__ for m in packages if 'additional_files' not in m.__file__]\n"
    "assert not bad, f'imported from outside additional_files: {bad}'\n"
)


def build(target: str) -> list[str]:
    """Copy the runtime files into `target`; returns the copied paths (relative)."""
    target = os.path.abspath(target)
    if not os.path.isdir(target):
        raise ValueError(f"{target} does not exist; create the course's folder first")
    # Only a course submission folder ("Project Submission 3", "Final Project Submission"), so that
    # replacing additional_files/ can never hit another folder.
    if "Project Submission" not in os.path.basename(target):
        raise ValueError(f"{target} is not a '... Project Submission ...' folder")

    for name in TOP_FILES:
        shutil.copy2(os.path.join(REPO, name), os.path.join(target, name))
    extra = os.path.join(target, ADDITIONAL)
    if os.path.isdir(extra):
        shutil.rmtree(extra)  # so a deleted module doesn't linger
    for package in PACKAGES:
        shutil.copytree(os.path.join(REPO, package), os.path.join(extra, package), ignore=_IGNORE)

    copied = list(TOP_FILES)
    for root, _, files in os.walk(extra):
        copied += [os.path.relpath(os.path.join(root, f), target) for f in files]
    return sorted(p.replace(os.sep, "/") for p in copied)


def credentials_set(main_path: str) -> bool:
    """True if `main.py` has a non-empty BOT_USERNAME and BOT_PASSWORD."""
    with open(main_path, encoding="utf-8") as f:
        values = dict(_CREDENTIAL_RE.findall(f.read()))
    return bool(values.get("BOT_USERNAME")) and bool(values.get("BOT_PASSWORD"))


def smoke_import(target: str) -> subprocess.CompletedProcess:
    """Import `main` in `target` with this Python, as the grader runs it."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")  # leave no __pycache__ behind
    return subprocess.run(
        [sys.executable, "-c", _SMOKE], cwd=target, env=env, capture_output=True, text=True
    )


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit('usage: python -m scripts.make_submission "<Project Submission folder>"')
    target = sys.argv[1]
    try:
        copied = build(target)
    except ValueError as error:
        sys.exit(f"Not built: {error}")

    print(f"Built {os.path.abspath(target)}:")
    print(f"  {', '.join(TOP_FILES)}")
    for package in PACKAGES:
        files = [p for p in copied if p.startswith(f"{ADDITIONAL}/{package}/")]
        print(f"  {ADDITIONAL}/{package}/ ({len(files)} files)")
    for name in ("report.pdf", "presentation.pdf"):
        if not os.path.exists(os.path.join(target, name)):
            print(f"Missing: {name} (add it by hand)")

    has_credentials = credentials_set(os.path.join(target, "main.py"))
    print("Credentials in main.py:", "set" if has_credentials else "EMPTY (fill them in before submitting)")

    result = smoke_import(target)
    if result.returncode != 0:
        sys.exit(f"Import check FAILED:\n{result.stderr}")
    print(f"Import check passed ({sys.executable}).")


if __name__ == "__main__":
    main()
