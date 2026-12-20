"""Upload a LeRobot dataset or an ACT checkpoint to the team's Hugging Face org, always private.

Why one script: earlier uploads were one-off scripts (one per round). This one keeps the rules
in one place:
  - only repos under physical-ai-g3/ are accepted;
  - a new repo is created private; an existing repo that is NOT private is refused, so this
    script never adds files to a public repo (making a repo public needs the whole team's
    consent and is done by hand on the website, not here);
  - after uploading, the remote file list is compared with the local one (path and size) and
    the repo is checked to still be private.

Login: run `hf auth login` (or `huggingface-cli login`) yourself first; this script reads the
stored token and never takes one on the command line.

Usage (general environment, repository root):
  # dataset folder as written by the recorder (data/, meta/, videos/, README.md)
  .venv/bin/python scripts/flywheel/hf_upload.py dataset \\
      datasets/physical-ai-g3/cup-stacking-r1-improve3-dart physical-ai-g3/cup-stacking-r1-improve3-dart \\
      --message "D1 DART dataset, 226 episodes" --tag v3.0 --dry-run
  # checkpoint folder plus a model card (copied in as README.md)
  .venv/bin/python scripts/flywheel/hf_upload.py model \\
      outputs/train/act_r1-improve3_b32/h50_variant/pretrained_model physical-ai-g3/act-cup-stacking-r1-improve3 \\
      --card results/r1-improve3/hf_model_card.md --message "ACT r1-improve3, last checkpoint" --dry-run
Drop --dry-run to upload. --dry-run lists what would be sent and checks the remote repo state.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile

from huggingface_hub import HfApi
from huggingface_hub.utils import RepositoryNotFoundError

ORG = "physical-ai-g3"


IGNORE = [".*", "**/.*", "__pycache__/**", "**/__pycache__/**"]


def ignored(rel: str) -> bool:
    """Same rule as IGNORE (passed to upload_folder): hidden files/folders and __pycache__."""
    parts = rel.split("/")
    return any(p.startswith(".") or p == "__pycache__" for p in parts)


def local_files(folder: str) -> dict[str, int]:
    out = {}
    for root, _, files in os.walk(folder):
        for name in files:
            path = os.path.join(root, name)
            rel = os.path.relpath(path, folder).replace(os.sep, "/")
            if ignored(rel):
                continue
            out[rel] = os.path.getsize(path)
    return out


def remote_state(api: HfApi, repo_id: str, repo_type: str) -> bool | None:
    """True/False = exists and is private/public; None = does not exist yet."""
    try:
        return bool(api.repo_info(repo_id, repo_type=repo_type).private)
    except RepositoryNotFoundError:
        return None


def remote_files(api: HfApi, repo_id: str, repo_type: str) -> dict[str, int]:
    out = {}
    for item in api.list_repo_tree(repo_id, repo_type=repo_type, recursive=True):
        size = getattr(item, "size", None)
        if size is not None:  # files only; folders have no size
            out[item.path] = size
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("kind", choices=["dataset", "model"])
    p.add_argument("folder", help="local dataset folder or checkpoint folder")
    p.add_argument("repo_id", help=f"{ORG}/<name>")
    p.add_argument("--message", required=True, help="commit message on the Hub")
    p.add_argument("--tag", help="tag to add after the upload (datasets: LeRobot reads v3.0)")
    p.add_argument("--card", help="model only: Markdown file uploaded as README.md")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    if not a.repo_id.startswith(ORG + "/") or a.repo_id.count("/") != 1:
        sys.exit(f"repo_id must be {ORG}/<name>, got {a.repo_id}")
    if not os.path.isdir(a.folder):
        sys.exit(f"{a.folder}: not a folder")
    if a.kind == "dataset":
        if a.card:
            sys.exit("--card is for models; a dataset's card is its own README.md")
        if not os.path.isfile(os.path.join(a.folder, "meta", "info.json")):
            sys.exit(f"{a.folder}: no meta/info.json; not a LeRobot dataset folder")
    else:
        for name in ("config.json", "model.safetensors"):
            if not os.path.isfile(os.path.join(a.folder, name)):
                sys.exit(f"{a.folder}: no {name}; not a checkpoint folder")
        if not a.card or not os.path.isfile(a.card):
            sys.exit("model upload needs --card <existing Markdown file>")

    api = HfApi()
    who = api.whoami()
    print(f"logged in as {who.get('name')}")
    state = remote_state(api, a.repo_id, a.kind)
    if state is False:
        sys.exit(f"{a.repo_id} exists and is PUBLIC; refusing to upload (team decision needed)")
    print(f"{a.repo_id}: " + ("exists, private" if state else "does not exist yet; will be created private"))

    with tempfile.TemporaryDirectory() as tmp:
        src = a.folder
        if a.kind == "model":
            src = os.path.join(tmp, "upload")
            shutil.copytree(a.folder, src)
            shutil.copyfile(a.card, os.path.join(src, "README.md"))
        files = local_files(src)
        total = sum(files.values())
        print(f"{len(files)} files, {total / 1e9:.2f} GB from {a.folder}"
              + (f" (+ {a.card} as README.md)" if a.card else ""))
        for rel in sorted(files)[:12]:
            print(f"  {rel}  {files[rel]:,} B")
        if len(files) > 12:
            print(f"  ... {len(files) - 12} more")
        if state:  # repo exists: refuse what would leave it inconsistent
            if a.tag and a.tag in {t.name for t in api.list_repo_refs(a.repo_id, repo_type=a.kind).tags}:
                sys.exit(f"tag {a.tag} already exists on {a.repo_id}; it would stay on the old commit "
                         "(LeRobot loads datasets by tag). Delete or rename it on the Hub first.")
            extra = sorted(f for f in remote_files(api, a.repo_id, a.kind)
                           if f not in files and f != ".gitattributes")
            if extra:
                sys.exit(f"{a.repo_id} has {len(extra)} files that are not in the local folder "
                         f"(e.g. {extra[:3]}); uploading would mix two versions. Clean the repo first.")
        if a.dry_run:
            print("dry run: nothing uploaded")
            return

        api.create_repo(a.repo_id, repo_type=a.kind, private=True, exist_ok=True)
        if remote_state(api, a.repo_id, a.kind) is not True:
            sys.exit(f"{a.repo_id} is not private after create_repo; stopping before any upload")
        api.upload_folder(repo_id=a.repo_id, repo_type=a.kind, folder_path=src,
                          commit_message=a.message, ignore_patterns=IGNORE)

    remote = remote_files(api, a.repo_id, a.kind)
    extra = [f for f in remote if f not in files and f != ".gitattributes"]
    if extra:
        sys.exit(f"upload check FAILED: remote has files not in the local folder: {extra[:5]}")
    missing = [f for f in files if f not in remote]
    wrong = [f for f in files if f in remote and remote[f] != files[f]]
    if missing or wrong:
        sys.exit(f"upload check FAILED: missing {missing[:5]} wrong size {wrong[:5]}")
    if a.tag:
        api.create_tag(a.repo_id, tag=a.tag, repo_type=a.kind, exist_ok=True)
    private = remote_state(api, a.repo_id, a.kind)
    print(f"done: {len(files)} files on the Hub match path and size; private={private}"
          + (f"; tag {a.tag}" if a.tag else ""))
    if private is not True:
        sys.exit("WARNING: repo is not private")


if __name__ == "__main__":
    main()
