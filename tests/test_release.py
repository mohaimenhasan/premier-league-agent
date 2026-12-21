"""Exercise push and retry behavior without writing to npm."""

import io
import json
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / ".github" / "scripts"


@pytest.fixture
def release(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import prepare_release

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_REF_TYPE", "branch")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    registry = {"versions": {}, "dist-tags": {"latest": "0.3.0"}}
    monkeypatch.setattr(prepare_release, "urlopen", lambda *a, **kw: io.StringIO(json.dumps(registry)))
    Path("npm").mkdir()
    Path("src/pl_agent").mkdir(parents=True)
    Path("npm/package.json").write_text('{"name": "example", "version": "0.4.0"}')
    Path("pyproject.toml").write_text('[project]\nversion = "0.4.0"\n')
    Path("src/pl_agent/__init__.py").write_text('__version__ = "0.4.0"\n')
    prepare_release.git("init", "-q")
    prepare_release.git("add", ".")
    commit()
    return prepare_release, registry


def commit():
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--no-gpg-sign",
            "-qm",
            "Test push",
            "--allow-empty",
        ],
        check=True,
    )


def test_push_versions_and_late_completion(release):
    script, registry = release
    assert script.release_version("0.4.0") == "0.4.0"
    commit()
    registry["dist-tags"]["latest"] = "0.4.2"
    script.main()
    assert Path("output").read_text().splitlines() == ["version=0.4.1", "dist_tag=previous"]
    assert json.loads(Path("npm/package.json").read_text())["version"] == "0.4.1"
    assert 'version = "0.4.1"' in Path("pyproject.toml").read_text()
    assert '__version__ = "0.4.1"' in Path("src/pl_agent/__init__.py").read_text()


def test_retry_skips_only_an_identical_commit(release):
    script, registry = release
    registry["versions"]["0.4.0"] = {"gitHead": script.git("rev-parse", "HEAD")}
    script.main()
    assert not Path("output").exists()
    registry["versions"]["0.4.0"]["gitHead"] = "another-commit"
    with pytest.raises(RuntimeError, match="another commit"):
        script.main()
