"""The release command, on real repositories: a bare public one, and a clone as the source."""

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest
from checks.repository import command
from scripts.public_release import main


def git(root: Path, *arguments: str) -> str:
    return command(["git", *arguments], cwd=root).strip()


def commit_files(root: Path, files: Mapping[str, str], message: str = "change") -> str:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    git(root, "add", "--all")
    git(root, "commit", "--quiet", "--message", message)
    return git(root, "rev-parse", "HEAD")


def files_under(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(root).parts
    }


def project(version: str) -> str:
    return f'[project]\nname = "tenspec"\nversion = "{version}"\n'


@dataclass(frozen=True)
class Repositories:
    public: Path
    source: Path
    maintainer: Path
    notes: Path
    contained: str

    def push(self, files: Mapping[str, str]) -> None:
        """Commit in the source and push, so that HEAD is origin/main again."""
        commit_files(self.source, files, "private subject")
        git(self.source, "push", "--quiet", "origin", "main")

    def change_public(self, files: Mapping[str, str]) -> None:
        commit_files(self.maintainer, files, "fix: changed in public")
        git(self.maintainer, "push", "--quiet", "origin", "main")

    def release(self, tag: str = "v0.2.3") -> int:
        return main([tag, "--notes", str(self.notes)])


@pytest.fixture
def repositories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repositories:
    configuration = tmp_path / "gitconfig"
    configuration.write_text(
        "[user]\nname = Ada\nemail = ada@example.org\n[init]\ndefaultBranch = main\n"
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(configuration))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)

    public, origin = tmp_path / "public.git", tmp_path / "private.git"
    maintainer, source = tmp_path / "maintainer", tmp_path / "source"
    for bare in (public, origin):
        git(tmp_path, "init", "--quiet", "--bare", str(bare))
    git(tmp_path, "clone", "--quiet", str(public), str(maintainer))
    released = {"README.md": "Tenspec\n", "packages/tenspec/pyproject.toml": project("0.2.2")}
    contained = commit_files(maintainer, released, "chore: start")
    git(maintainer, "push", "--quiet", "origin", "main")

    git(tmp_path, "clone", "--quiet", str(origin), str(source))
    settings = (
        f'repository = "{public}"\ncontained = "{contained}"\n'
        'private-paths = ["ard.toml", "public-release.toml", "internal"]\n'
        'private-words = ["moonbase", "secret-lab"]\n'
    )
    notes = tmp_path / "notes.md"
    notes.write_text("Adds a feature.\n")
    made = Repositories(public, source, maintainer, notes, contained)
    made.push(
        released
        | {
            "packages/tenspec/pyproject.toml": project("0.2.3"),
            "src/feature.py": "answer = 42\n",
            "ard.toml": 'vault = "moonbase"\n',
            "internal/plan.md": "secret-lab\n",
            "public-release.toml": settings,
        }
    )
    monkeypatch.chdir(source)
    return made


def test_release_is_the_source_without_private_paths_when_all_conditions_hold(
    repositories: Repositories, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    source = repositories.source
    private = ("ard.toml", "public-release.toml", "internal/plan.md")
    expected = {name: data for name, data in files_under(source).items() if name not in private}
    index = git(source, "ls-files", "--stage")
    working = files_under(source)
    published = git(repositories.public, "for-each-ref")

    # Act
    status = repositories.release()

    # Assert
    assert status == 0
    archive = tmp_path / "released"
    git(tmp_path, "clone", "--quiet", "--branch", "public/v0.2.3", str(source), str(archive))
    assert files_under(archive) == expected
    assert git(source, "rev-parse", "public/v0.2.3^") == repositories.contained
    assert git(source, "log", "-1", "--format=%B", "public/v0.2.3") == (
        "release: Tenspec 0.2.3\n\nAdds a feature.\n\nSigned-off-by: Ada <ada@example.org>"
    )
    assert git(repositories.public, "for-each-ref") == published
    assert git(source, "ls-files", "--stage") == index
    assert git(source, "status", "--porcelain") == ""
    assert files_under(source) == working
    printed = capsys.readouterr().out
    assert "A\tsrc/feature.py" in printed
    assert "--squash" in printed


def test_release_is_one_commit_dated_now_when_old_dates_are_inherited(
    repositories: Repositories, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    repositories.push({"src/feature.py": "answer = 43\n"})
    repositories.push({"src/feature.py": "answer = 44\n"})
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2001-01-01T00:00:00+00:00")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2001-01-01T00:00:00+00:00")
    before = int(time.time())

    # Act
    repositories.release()

    # Assert
    after = int(time.time())
    source = repositories.source
    assert git(source, "rev-list", "--count", "refs/public/main..public/v0.2.3") == "1"
    dates = git(source, "log", "-1", "--format=%at %ct", "public/v0.2.3").split()
    assert all(before <= int(date) <= after for date in dates)


def assert_refused(
    repositories: Repositories,
    capsys: pytest.CaptureFixture[str],
    expected: tuple[str, ...],
    *,
    tag: str = "v0.2.3",
) -> None:
    # Act
    status = repositories.release(tag)

    # Assert
    message = capsys.readouterr().err
    assert status == 1
    assert [part for part in expected if part not in message] == []
    assert git(repositories.source, "branch", "--list", "public/*") == ""


def test_release_is_refused_when_the_working_tree_is_dirty(
    repositories: Repositories, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    (repositories.source / "scratch.txt").write_text("draft\n")

    # Act & Assert
    assert_refused(repositories, capsys, ("not clean", "scratch.txt"))


def test_release_is_refused_when_head_is_not_origin_main(
    repositories: Repositories, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    commit_files(repositories.source, {"src/feature.py": "answer = 0\n"})

    # Act & Assert
    assert_refused(repositories, capsys, ("HEAD is not origin/main",))


def test_release_is_refused_when_the_argument_is_another_version(
    repositories: Repositories, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange: the fixture's source has version 0.2.3.

    # Act & Assert
    assert_refused(repositories, capsys, ("has version 0.2.3", "not v0.3.0"), tag="v0.3.0")


def test_release_is_refused_when_the_public_main_moved(
    repositories: Repositories, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    repositories.change_public({"README.md": "Fixed\n"})

    # Act & Assert
    assert_refused(repositories, capsys, ("does not contain", "fix: changed in public"))


def test_release_is_refused_when_contained_left_the_public_history(
    repositories: Repositories, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    git(repositories.maintainer, "commit", "--quiet", "--amend", "--message", "chore: rewritten")
    git(repositories.maintainer, "push", "--quiet", "--force", "origin", "main")

    # Act & Assert
    assert_refused(repositories, capsys, ("is not in its history", "chore: rewritten"))


def test_release_is_refused_when_the_tag_is_public(
    repositories: Repositories, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    git(repositories.public, "tag", "v0.2.3", "main")

    # Act & Assert
    assert_refused(repositories, capsys, ("tag v0.2.3 exists",))


def test_release_is_refused_when_a_private_path_was_renamed(
    repositories: Repositories, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    git(repositories.source, "mv", "internal", "inner")
    repositories.push({})

    # Act & Assert
    assert_refused(repositories, capsys, ("'internal' matches no tracked file",))


def test_release_is_refused_when_private_words_would_go_out(
    repositories: Repositories, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    repositories.push({"src/feature.py": "a = 1\n# from MoonBase\n", "src/secret-lab.py": "\n"})
    repositories.notes.write_text("Fixes.\nAsked for by Secret-Lab.\n")
    hits = (
        "src/feature.py:2: holds 'moonbase'",
        "src/secret-lab.py: the file name holds 'secret-lab'",
        "notes:2: holds 'secret-lab'",
    )

    # Act & Assert
    assert_refused(repositories, capsys, hits)


def test_release_is_refused_when_the_public_main_has_the_content(
    repositories: Repositories, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    git(repositories.source, "rm", "--quiet", "src/feature.py")
    repositories.push({"packages/tenspec/pyproject.toml": project("0.2.2")})

    # Act & Assert
    assert_refused(repositories, capsys, ("nothing to release",), tag="v0.2.2")


def test_release_is_refused_when_its_branch_exists(
    repositories: Repositories, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    git(repositories.source, "branch", "public/v0.2.3")
    head = git(repositories.source, "rev-parse", "public/v0.2.3")

    # Act
    status = repositories.release()

    # Assert
    assert status == 1
    assert "branch public/v0.2.3 exists" in capsys.readouterr().err
    assert git(repositories.source, "rev-parse", "public/v0.2.3") == head
