"""CD wiring: every image the stack builds is published to GHCR and used by the GHCR override.

Catches the easy mistake of adding a service (docker/<name>/Dockerfile + a compose service)
without adding it to the CD workflow, which would leave it out of the published images.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
GHCR_PREFIX = "ghcr.io/yszgit/sp500-vol-"


def _load(relative: str) -> dict:
    return yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))


def _norm(path: str) -> str:
    return Path(os.path.normpath(path)).as_posix()


@pytest.fixture(scope="module")
def matrix() -> dict[str, dict]:
    include = _load(".github/workflows/cd.yml")["jobs"]["images"]["strategy"]["matrix"]["include"]
    return {entry["name"]: entry for entry in include}


@pytest.fixture(scope="module")
def built_services() -> dict[str, dict[str, str]]:
    """Compose services built from this repo -> their build context and Dockerfile path."""
    out = {}
    for name, spec in _load("docker-compose.yml")["services"].items():
        build = spec.get("build")
        if build is None:  # pulled from a public registry (e.g. postgres)
            continue
        if isinstance(build, str):
            build = {"context": build}
        context = build.get("context", ".")
        # compose resolves `dockerfile` relative to the build context
        dockerfile = os.path.join(context, build.get("dockerfile", "Dockerfile"))
        out[name] = {"context": _norm(context), "dockerfile": _norm(dockerfile)}
    return out


def test_every_dockerfile_is_published(matrix):
    dockerfiles = {p.parent.name for p in (ROOT / "docker").glob("*/Dockerfile")}
    assert dockerfiles, "no docker/<name>/Dockerfile found"
    assert dockerfiles == set(matrix), "the CD matrix must list exactly the images in docker/"
    for name, entry in matrix.items():
        assert _norm(entry["dockerfile"]) == f"docker/{name}/Dockerfile"
        assert (ROOT / entry["context"]).is_dir()
        assert entry["smoke"].strip(), f"{name} needs a smoke-test command"


def test_cd_builds_images_the_same_way_as_compose(matrix, built_services):
    assert set(built_services) == set(matrix)
    for name, build in built_services.items():
        assert _norm(matrix[name]["context"]) == build["context"], name
        assert _norm(matrix[name]["dockerfile"]) == build["dockerfile"], name


def test_ghcr_override_runs_the_published_images(built_services):
    override = _load("docker-compose.ghcr.yml")["services"]
    assert set(override) == set(built_services)
    for name, spec in override.items():
        assert spec["image"] == f"{GHCR_PREFIX}{name}:${{IMAGE_TAG:-latest}}"
        assert spec["pull_policy"] == "always"
