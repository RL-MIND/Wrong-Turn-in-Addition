import argparse
import json
import os
import shutil
from pathlib import Path, PurePosixPath
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from wrong_turn.public_data import (
        POOL_PATH,
        POOL_SHA256,
        checksum,
        install_verified,
        relocate_catalog,
    )
    from wrong_turn.datasets import read_questions

    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-source", required=True, type=Path)
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    install_verified(args.pool_source, ROOT / POOL_PATH, POOL_SHA256)
    rows = read_questions(ROOT / POOL_PATH, 10, 11, 91113)
    relocate_catalog(ROOT / POOL_PATH)
    manifest = json.loads((ROOT / "RELEASE_FILES.json").read_text(encoding="utf-8"))
    if manifest.get(POOL_PATH) != POOL_SHA256:
        raise ValueError("Release manifest must explicitly include the public pool")
    for name, expected in manifest.items():
        relative = PurePosixPath(name)
        path = ROOT / name
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or ".git" in relative.parts
            or path.is_symlink()
            or not path.resolve().is_relative_to(ROOT)
        ):
            raise ValueError("Unsafe release file: " + name)
        if not path.is_file() or checksum(path) != expected:
            raise ValueError("Release file changed or missing: " + name)
    names = sorted(set(manifest) | {"RELEASE_FILES.json"})
    if args.stage or args.publish:
        if os.name != "posix":
            raise ValueError("Git staging is supported only on the Linux server")

        def git(*command):
            return subprocess.run(
                ["git", "-C", str(ROOT), *command], check=True, capture_output=True, text=True
            ).stdout

        if Path(git("rev-parse", "--show-toplevel").strip()).resolve() != ROOT:
            raise ValueError("Expected a standalone candidate Git repository")
        tracked = set(filter(None, git("ls-files", "-z").split("\0")))
        if tracked - set(names):
            raise ValueError(
                "Unexpected tracked files; review before publication: "
                + str(sorted(tracked - set(names)))
            )
        git("add", "--", *names)
        print(git("diff", "--cached", "--stat"), flush=True)
    if args.publish:
        subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-q"],
            env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
            check=True,
        )
        remote = "https://github.com/THA-NJU/Wrong-Turn-in-Addition.git"
        available = subprocess.run(["git", "ls-remote", remote], capture_output=True, text=True)
        if available.returncode:
            if shutil.which("gh") is None:
                raise RuntimeError(
                    "GitHub repository is not accessible. Create THA-NJU/Wrong-Turn-in-Addition on GitHub and configure server Git authentication, then rerun; GitHub CLI is unavailable for automatic creation."
                )
            subprocess.run(
                ["gh", "repo", "create", "THA-NJU/Wrong-Turn-in-Addition", "--public"], check=True
            )
        current = subprocess.run(
            ["git", "-C", str(ROOT), "config", "--get", "remote.origin.url"],
            capture_output=True,
            text=True,
        )
        if current.returncode == 1:
            git("remote", "add", "origin", remote)
        elif current.returncode == 0:
            git("remote", "set-url", "origin", remote)
        else:
            raise RuntimeError("Cannot inspect candidate remote")
        git("config", "--replace-all", "remote.origin.pushurl", remote)
        changed = subprocess.run(["git", "-C", str(ROOT), "diff", "--cached", "--quiet"])
        if changed.returncode == 1:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(ROOT),
                    "commit",
                    "-m",
                    "Publish paper implementation and verified arithmetic question pool",
                ],
                check=True,
            )
        elif changed.returncode != 0:
            raise RuntimeError("Cannot inspect staged changes")
        subprocess.run(["git", "-C", str(ROOT), "push", "-u", "origin", "HEAD:main"], check=True)
        local = git("rev-parse", "HEAD").strip()
        published = git("ls-remote", "origin", "refs/heads/main").split()
        if not published or published[0] != local:
            raise RuntimeError("Remote commit verification failed")
        print(
            json.dumps(
                {
                    "status": "published",
                    "repository": remote,
                    "commit": local,
                    "public_pool": POOL_PATH,
                    "question_count": len(rows),
                },
                indent=2,
            ),
            flush=True,
        )
        return
    print(
        json.dumps(
            {
                "status": "verified_and_staged" if args.stage else "verified",
                "question_count": len(rows),
                "public_pool": str(ROOT / POOL_PATH),
                "pool_sha256": POOL_SHA256,
                "release_files": len(names),
                "committed": False,
                "pushed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
