"""Stamp the runner checkout only. The release job needs full first-parent history."""

import json
import os
import re
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def version_tuple(version: str) -> tuple[int, int, int]:
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError(f"Expected a stable major.minor.patch version, got {version!r}")
    major, minor, patch = version.split(".")
    return int(major), int(minor), int(patch)


def release_version(base: str) -> str:
    # The same commit always gets the same version, even on a retry or a late CI finish.
    major, minor, patch = version_tuple(base)
    anchor = git(
        "log", "--first-parent", "-1", "--format=%H", f'-Sversion = "{base}"', "--", "pyproject.toml"
    )
    if not anchor or git("rev-parse", "--is-shallow-repository") != "false":
        raise RuntimeError("Full history and a matching pyproject.toml version are required")
    distance = int(git("rev-list", "--first-parent", "--count", f"{anchor}..HEAD"))
    return f"{major}.{minor}.{patch + distance}"


def main() -> None:
    manifest = Path("npm/package.json")
    package = json.loads(manifest.read_text(encoding="utf-8"))
    base = package["version"]
    version = release_version(base)
    if os.environ["GITHUB_REF_TYPE"] == "tag" and os.environ["GITHUB_REF_NAME"] != f"v{version}":
        raise ValueError(f"This commit expects tag v{version}")

    for path, field in (
        (manifest, '"version": '),
        (Path("pyproject.toml"), "version = "),
        (Path("src/pl_agent/__init__.py"), "__version__ = "),
    ):
        source = path.read_text(encoding="utf-8")
        old = f'{field}"{base}"'
        if source.count(old) != 1:
            raise ValueError(f"{path} must declare version {base} exactly once")
        path.write_text(source.replace(old, f'{field}"{version}"'), encoding="utf-8")

    name = package["name"]
    request = Request(f"https://registry.npmjs.org/{name}", headers={"Cache-Control": "no-cache"})
    with urlopen(request, timeout=30) as response:
        registry = json.load(response)
    existing = registry["versions"].get(version)
    if existing is not None:
        if existing.get("gitHead") != git("rev-parse", "HEAD"):
            raise RuntimeError(f"{name}@{version} was already published from another commit")
        print(f"{name}@{version} is already published from this commit")
        return

    # If an older push finishes late, publish it without rolling back npm's latest.
    latest = registry["dist-tags"]["latest"]
    dist_tag = "latest" if version_tuple(version) > version_tuple(latest) else "previous"
    print(f"Publishing {name}@{version} as {dist_tag}")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        print(f"version={version}", file=output)
        print(f"dist_tag={dist_tag}", file=output)


if __name__ == "__main__":
    main()
