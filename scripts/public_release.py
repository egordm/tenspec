"""Prepare a release of this repository for the public one. It never pushes.

A public release is always exactly one commit on the public main, dated the moment of the release.
Run it from this repository: `uv run python scripts/public_release.py v1.2.3 --notes FILE`.
"""

import argparse
import sys
import tomllib
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, ClassVar

from pydantic import BaseModel, ConfigDict, Field

# Running this file puts `scripts/` on the path. The Git runner lives in `checks`, at the root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from checks.repository import command


class ReleaseRefusedError(Exception):
    """A condition of the release does not hold. The message says what to do."""


class ReleaseSettings(BaseModel):
    """What a release may not carry, and where the public repository stands."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repository: str = Field(min_length=1, description="Git URL of the public repository")
    contained: str = Field(
        pattern=r"^[0-9a-f]{40}$",
        description="full hash of the public main commit whose content is in this repository",
    )
    private_paths: tuple[Annotated[str, Field(min_length=1)], ...] = Field(
        alias="private-paths", min_length=1, description="tracked paths that stay private"
    )
    private_words: tuple[Annotated[str, Field(min_length=1)], ...] = Field(
        alias="private-words", min_length=1, description="words no released text may hold"
    )


class Checkout:
    """The Git checkout the release is prepared in."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def git(self, *arguments: str, environment: Mapping[str, str] | None = None) -> str:
        # `environment` is added for this one process, which `env` does without reading ours.
        added = [f"{name}={value}" for name, value in (environment or {}).items()]
        prefix = ["env", *added] if added else []
        return command([*prefix, "git", *arguments], cwd=self.root).strip()


class PublicRelease:
    """One release: the content of `HEAD` less the private paths, on top of the public main."""

    public_ref: ClassVar[str] = "refs/public/main"
    version_file: ClassVar[str] = "packages/tenspec/pyproject.toml"

    def __init__(
        self, checkout: Checkout, settings: ReleaseSettings, *, tag: str, notes: str
    ) -> None:
        self.checkout = checkout
        self.settings = settings
        self.tag = tag
        self.notes = notes
        self.branch = f"public/{tag}"

    def prepare(self) -> str:
        # Returns the changed files and the commands that publish them, for a person to run.
        self.require_current_source()
        self.require_version()
        public = self.require_unchanged_public()
        self.require_new_tag()
        with TemporaryDirectory(prefix="public-release-") as directory:
            tree = self.build_tree(Path(directory))
        if tree == self.checkout.git("rev-parse", f"{public}^{{tree}}"):
            raise ReleaseRefusedError(
                "there is nothing to release: the public main already has this content"
            )
        if self.checkout.git("branch", "--list", self.branch):
            raise ReleaseRefusedError(
                f"the branch {self.branch} exists; delete it with `git branch -D {self.branch}`"
            )
        commit = self.commit(tree, parent=public)
        self.checkout.git("branch", "--no-track", self.branch, commit)
        return self.next_steps(public)

    def require_current_source(self) -> None:
        if changes := self.checkout.git("status", "--porcelain"):
            raise ReleaseRefusedError(
                "the working tree is not clean; commit or remove these, and keep the notes file "
                f"outside the repository:\n{changes}"
            )
        self.checkout.git("fetch", "--quiet", "origin", "+refs/heads/main:refs/remotes/origin/main")
        if self.checkout.git("rev-parse", "HEAD") != self.checkout.git("rev-parse", "origin/main"):
            raise ReleaseRefusedError("HEAD is not origin/main; check out the current origin/main")

    def require_version(self) -> None:
        project = tomllib.loads((self.checkout.root / self.version_file).read_text())
        version = project["project"]["version"]
        if self.tag != f"v{version}":
            raise ReleaseRefusedError(
                f"{self.version_file} has version {version}, so the argument is v{version}, "
                f"not {self.tag}; raise the version first if you meant {self.tag}"
            )

    def require_unchanged_public(self) -> str:
        repository, contained = self.settings.repository, self.settings.contained
        refspec = f"+refs/heads/main:{self.public_ref}"
        self.checkout.git("fetch", "--quiet", "--no-tags", repository, refspec)
        public = self.checkout.git("rev-parse", self.public_ref)
        if public == contained:
            return public
        if contained in self.checkout.git("rev-list", public).split():
            found = "it has commits that this repository does not contain"
            listed = self.checkout.git("log", "--oneline", f"{contained}..{public}")
        else:
            found = f"{contained} is not in its history; its latest commits are"
            listed = self.checkout.git("log", "--oneline", "--max-count=20", public)
        raise ReleaseRefusedError(
            f"the public repository changed and this release would undo it: {found}:\n{listed}\n"
            "Take those changes into this repository, then set `contained` in "
            f"public-release.toml to {public}"
        )

    def require_new_tag(self) -> None:
        if self.checkout.git("ls-remote", "--tags", self.settings.repository, self.tag):
            raise ReleaseRefusedError(
                f"the tag {self.tag} exists on the public repository; raise the version"
            )

    def build_tree(self, scratch: Path) -> str:
        # Writes the released tree through an index of its own, and searches what it holds.
        index = {"GIT_INDEX_FILE": str(scratch / "index")}
        self.checkout.git("read-tree", "HEAD", environment=index)
        for path in self.settings.private_paths:
            literal = f":(literal){path}"
            if not self.checkout.git("ls-files", "--", literal, environment=index):
                raise ReleaseRefusedError(
                    f"the private path {path!r} matches no tracked file; correct private-paths "
                    "in public-release.toml, or the renamed file would go out"
                )
            self.checkout.git("rm", "--cached", "-r", "--quiet", "--", literal, environment=index)
        files = scratch / "files"
        self.checkout.git("checkout-index", "--all", f"--prefix={files}/", environment=index)
        names = self.checkout.git("ls-files", "-z", environment=index).split("\0")
        texts = [("notes", self.notes)]
        for name in filter(None, names):
            path = files / name
            if path.is_symlink():
                texts.append((name, str(path.readlink())))
            elif path.is_file():
                texts.append((name, path.read_bytes().decode(errors="replace")))
        if hits := self.private_hits(texts):
            raise ReleaseRefusedError(
                "private words would go out; reword these, then commit:\n" + "\n".join(hits)
            )
        return self.checkout.git("write-tree", environment=index)

    def private_hits(self, texts: Iterable[tuple[str, str]]) -> list[str]:
        words = [(word, word.casefold()) for word in self.settings.private_words]
        hits = []
        for name, text in texts:
            hits += [
                f"{name}: the file name holds {word!r}"
                for word, folded in words
                if folded in name.casefold()
            ]
            hits += [
                f"{name}:{row}: holds {word!r}"
                for row, line in enumerate(text.splitlines(), 1)
                for word, folded in words
                if folded in line.casefold()
            ]
        return hits

    def commit(self, tree: str, *, parent: str) -> str:
        signer = self.checkout.git("var", "GIT_COMMITTER_IDENT").rsplit(" ", 2)[0]
        # Both dates are set, so that neither is inherited from the caller's environment.
        now = datetime.now(UTC).astimezone().isoformat(timespec="seconds")
        messages = (
            f"release: Tenspec {self.tag.removeprefix('v')}",
            self.notes,
            f"Signed-off-by: {signer}",
        )
        return self.checkout.git(
            "commit-tree",
            tree,
            "-p",
            parent,
            *(argument for message in messages for argument in ("-m", message)),
            environment={"GIT_AUTHOR_DATE": now, "GIT_COMMITTER_DATE": now},
        )

    def next_steps(self, public: str) -> str:
        changed = self.checkout.git("diff", "--name-status", public, self.branch)
        repository, tag, head = self.settings.repository, self.tag, f"release/{self.tag}"
        title = f"release: Tenspec {tag.removeprefix('v')}"
        return (
            f"Prepared {self.branch}. Nothing was pushed.\n\n"
            f"Changed against the public main:\n{changed}\n\n"
            "Next, by hand (NOTES is your notes file):\n"
            f"  git push {repository} {self.branch}:refs/heads/{head}\n"
            f"  gh pr create --repo {repository} --base main --head {head} "
            f"--title '{title}' --body-file NOTES\n"
            f"  When its checks pass: gh pr merge {head} --repo {repository} --squash\n"
            f"  gh release create {tag} --repo {repository} --target MERGED_COMMIT "
            f"--title {tag} --notes-file NOTES   (this publishes to PyPI)\n"
            "  Set `contained` in public-release.toml to MERGED_COMMIT and commit it here.\n"
        )


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="the tag of the release, such as v1.2.3")
    parser.add_argument("--notes", type=Path, required=True, help="file with the release notes")
    options = parser.parse_args(arguments)
    try:
        root = command(["git", "rev-parse", "--show-toplevel"], cwd=Path.cwd()).strip()
        checkout = Checkout(Path(root))
        settings = ReleaseSettings.model_validate(
            tomllib.loads((checkout.root / "public-release.toml").read_text())
        )
        notes = options.notes.read_text().strip()
        release = PublicRelease(checkout, settings, tag=options.tag, notes=notes)
        outcome = release.prepare()
    except (ReleaseRefusedError, RuntimeError, OSError, ValueError) as refusal:
        sys.stderr.write(f"refused: {refusal}\n")
        return 1
    sys.stdout.write(outcome)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
