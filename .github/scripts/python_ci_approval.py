"""Check review eligibility for the older Python CI jobs."""

import argparse
import json
import os
import subprocess
from typing import Any

VERDICTS = {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}


def github_json(endpoint: str, *, paginate: bool = False) -> Any:
    command = ["gh", "api", endpoint]
    if paginate:
        command.extend(["--paginate", "--slurp"])
    return json.loads(subprocess.check_output(command, text=True))


def has_write_access(repository: str, reviewer: str) -> bool:
    # GitHub's legacy permission field maps maintain and custom roles to
    # their base permission. The author_association field depends on the viewer.
    permission = github_json(f"repos/{repository}/collaborators/{reviewer}/permission")[
        "permission"
    ]
    if permission not in {"admin", "write", "read", "none"}:
        raise ValueError(f"Unexpected repository permission {permission!r}")
    return permission in {"admin", "write"}


def has_effective_approval(repository: str, number: int) -> bool:
    pages = github_json(
        f"repos/{repository}/pulls/{number}/reviews?per_page=100", paginate=True
    )
    latest_verdicts: dict[str, str] = {}
    # GitHub lists reviews oldest first. Comments do not replace verdicts.
    for page in pages:
        for review in page:
            reviewer = (review.get("user") or {}).get("login")
            if reviewer and review["state"] in VERDICTS:
                latest_verdicts[reviewer] = review["state"]

    maintainer_verdicts = {
        verdict
        for reviewer, verdict in latest_verdicts.items()
        if verdict != "DISMISSED" and has_write_access(repository, reviewer)
    }
    return (
        "APPROVED" in maintainer_verdicts
        and "CHANGES_REQUESTED" not in maintainer_verdicts
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reviewer")
    mode.add_argument("--pull-request", type=int)
    args = parser.parse_args()

    try:
        if args.reviewer is not None:
            approved = has_write_access(args.repository, args.reviewer)
        else:
            approved = has_effective_approval(args.repository, args.pull_request)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError):
        print("::warning::could not verify approval for the older Python matrix")
        approved = False

    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"approved={str(approved).lower()}", file=output)


if __name__ == "__main__":
    main()
