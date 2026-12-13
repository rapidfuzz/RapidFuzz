from __future__ import annotations

from pathlib import Path

from git import Repo, cmd

# Intentionally not on latest since it requires C++20
SKIPPED_SUBMODULES = {"extern/taskflow"}


def lsremote(url):
    """
    only one way for
    git ls-remote -t --exit-code --refs {url} | sed -E 's/^[[:xdigit:]]+[[:space:]]+refs\\/tags\\/(.+)/\1/g'
    """
    g = cmd.Git()
    refs = g.ls_remote("-t", "--exit-code", url).split("\n")
    return refs[-1].split("\t")[-1].split("/")[-1]


def test_submodules():
    """
    find tag in current repo and check tag in remote submodule
    """
    repo_path = Path(__file__).resolve().parent.parent
    repo = Repo(repo_path)  # init class Repo
    assert not repo.bare  # checking if repo is bare

    for module in repo.submodules:
        if module.name in SKIPPED_SUBMODULES:
            continue
        sub_repo = module.module()  # init class Repo for submodule
        assert not sub_repo.bare
        remote_tag = lsremote(module.url)  # find last tag in remote module
        local_tags = {tag.name: tag for tag in sub_repo.tags}
        assert remote_tag in local_tags, (
            f"Latest remote tag {remote_tag} of '{module.name}' not found locally. Try `git fetch --tags` in the submodule."
        )

        # the submodule may be on the latest tag or on a newer commit (e.g. during development),
        # but it must contain the latest remote tag
        tag_commit = local_tags[remote_tag].commit
        head_commit = sub_repo.head.commit
        assert tag_commit == head_commit or sub_repo.is_ancestor(
            tag_commit, head_commit
        ), f"Local submodule '{module.name}' at {head_commit.hexsha[:10]} is older than latest remote tag {remote_tag}"


if __name__ == "__main__":
    test_submodules()
