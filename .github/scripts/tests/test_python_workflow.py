"""Check job dependencies, static matrices and path selection in Python CI."""

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".github/scripts"))
from check_test_platform_coverage import changed_paths  # noqa: E402
from check_test_platform_coverage import coverage_errors  # noqa: E402
from check_test_platform_coverage import (  # noqa: E402
    classified_test as _classified_test,
)

WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/python.yaml").read_text())
JOBS = WORKFLOW["jobs"]
PLATFORM_STEP = next(
    step for step in JOBS["changes"]["steps"] if step.get("id") == "platform"
)
GPU_STEP = next(step for step in JOBS["changes"]["steps"] if step.get("id") == "gpu")
HANDOFF_STEP = next(
    step for step in JOBS["changes"]["steps"] if step.get("id") == "kv_handoff"
)
DOCS_STEP = next(step for step in JOBS["changes"]["steps"] if step.get("id") == "docs")
INSTALL_STEP = next(
    step for step in JOBS["changes"]["steps"] if step.get("id") == "install"
)
APPROVAL_STEP = next(
    step for step in JOBS["lint"]["steps"] if step.get("id") == "approval"
)
MATRIX_STEP = next(step for step in JOBS["lint"]["steps"] if step.get("id") == "matrix")
REVIEWER_STEP = next(
    step for step in JOBS["changes"]["steps"] if step.get("id") == "reviewer"
)
APPROVAL_SCRIPT = Path(".github/scripts/python_ci_approval.py")
TEST_STEP = next(
    step
    for step in JOBS["build_test_job"]["steps"]
    if step.get("name") == "Test with pytest"
)
PLATFORM_PATHS = TEST_STEP["env"]["PLATFORM_TEST_PATHS"].split()
LINUX_PATHS = TEST_STEP["env"]["LINUX_TEST_PATHS"].split()


def classified_test(path, content):
    return _classified_test(path, content, PLATFORM_PATHS + LINUX_PATHS)


class TestPythonWorkflow(unittest.TestCase):
    def commands(
        self, platform, version="3.11", suite="platform", *, shard="", fail_call=0
    ):
        step = next(
            step
            for step in JOBS["build_test_job"]["steps"]
            if step.get("name") == "Test with pytest"
        )
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "bin").mkdir()
            fake_pytest = work / "bin/pytest"
            fake_pytest.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "with open(os.environ['TRACE'], 'a') as trace:\n"
                "    trace.write(json.dumps(sys.argv[1:]) + '\\n')\n"
                "with open(os.environ['TRACE']) as trace:\n"
                "    if len(trace.readlines()) == int(os.environ['FAIL_CALL']):\n"
                "        sys.exit(1)\n"
            )
            fake_pytest.chmod(0o755)
            trace = work / "trace"
            result = subprocess.run(
                [
                    "bash",
                    "-e",
                    "-o",
                    "pipefail",
                    "-c",
                    step["run"].replace("${{ matrix.python-version }}", version),
                ],
                cwd=work,
                env={
                    **os.environ,
                    "PATH": str(work / "bin") + os.pathsep + os.environ["PATH"],
                    "TRACE": str(trace),
                    "FAIL_CALL": str(fail_call),
                    "LINUX_SHARD": shard,
                    "MODULE": "xinference",
                    "SUITE": suite,
                    "PLATFORM_TEST_PATHS": step["env"]["PLATFORM_TEST_PATHS"],
                    "LINUX_TEST_PATHS": step["env"]["LINUX_TEST_PATHS"],
                    "TEST_PLATFORM": platform,
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1 if fail_call else 0, result.stderr)
            if shard == "remaining" and fail_call == 1:
                self.assertIn("::error::Linux supplemental tests failed", result.stdout)
            return [json.loads(line) for line in trace.read_text().splitlines()]

    def select(
        self, paths, *, event="pull_request", diff_available=True, step=PLATFORM_STEP
    ):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "changed-files.txt").write_text("\n".join(paths) + "\n")
            output = work / "outputs"
            script = (
                step["run"]
                .replace("${{ github.event_name }}", event)
                .replace(
                    "${{ steps.gpu.outputs.diff_available }}",
                    str(diff_available).lower(),
                )
            )
            subprocess.run(
                ["bash", "-e", "-o", "pipefail", "-c", script],
                cwd=work,
                env={**os.environ, "GITHUB_OUTPUT": str(output)},
                check=True,
                capture_output=True,
                text=True,
            )
            return dict(line.split("=", 1) for line in output.read_text().splitlines())

    def test_matrices_are_static_and_preserve_python_endpoints(self):
        for name in (
            "build_test_job",
            "platform_test_job",
            "full_matrix_linux_test_job",
            "full_matrix_platform_test_job",
            "metal_test_job",
        ):
            matrix = JOBS[name]["strategy"]["matrix"]
            self.assertIsInstance(matrix, dict)
            for values in matrix.values():
                self.assertIsInstance(values, list)
                self.assertTrue(all("${{" not in value for value in values))
        linux = JOBS["build_test_job"]["strategy"]["matrix"]
        self.assertEqual(linux["os"], ["ubuntu-latest"])
        self.assertEqual(linux["python-version"], ["3.14"])
        self.assertEqual(linux["shard"], ["core-deploy", "remaining"])
        self.assertIs(JOBS["build_test_job"]["strategy"]["fail-fast"], False)
        self.assertIn("${{ matrix.shard }}", JOBS["build_test_job"]["name"])
        platform = JOBS["platform_test_job"]["strategy"]["matrix"]
        self.assertEqual(platform["os"], ["macos-latest", "windows-latest"])
        self.assertEqual(platform["python-version"], ["3.14"])
        metal = JOBS["metal_test_job"]["strategy"]["matrix"]
        self.assertEqual(metal["python-version"], ["3.11"])

    HEAD = "b" * 40
    TEST_SHA = "c" * 40
    PYTHON_WORKFLOW_PATH = ".github/workflows/python.yaml"

    def run_gh_step(self, step, responses, **env):
        if "--jq" in step["run"] and not shutil.which("jq"):
            self.skipTest("the fake GitHub CLI uses jq")
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "fixtures.json").write_text(json.dumps(responses))
            script = work / APPROVAL_SCRIPT
            script.parent.mkdir(parents=True)
            shutil.copyfile(ROOT / APPROVAL_SCRIPT, script)
            fake_gh = work / "gh"
            fake_gh.write_text(
                f"#!{sys.executable}\n"
                "import json, subprocess, sys\n"
                "from pathlib import Path\n"
                "fixtures = json.loads(Path('fixtures.json').read_text())\n"
                "args = sys.argv[1:]\n"
                "endpoint = next(arg.split('inference/', 1)[1] for arg in args "
                "if arg.startswith('repos/xorbitsai/inference/'))\n"
                "if endpoint not in fixtures:\n"
                "    print('Unexpected GitHub API request:', endpoint, file=sys.stderr)\n"
                "    Path('unexpected').touch()\n"
                "    sys.exit(1)\n"
                "data = fixtures[endpoint]\n"
                "if data is None:\n"
                "    sys.exit(1)\n"
                "if endpoint.startswith('pulls/') and not {'--paginate', '--slurp'}.issubset(args):\n"
                "    Path('unexpected').touch()\n"
                "    sys.exit(1)\n"
                "if '--jq' not in args:\n"
                "    print(json.dumps(data))\n"
                "    sys.exit(0)\n"
                "sys.exit(subprocess.run(['jq', '-r', args[args.index('--jq') + 1]], "
                "input=json.dumps(data), text=True).returncode)\n"
            )
            fake_gh.chmod(0o755)
            output = work / "output"
            output.touch()
            result = subprocess.run(
                ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
                cwd=work,
                env={
                    **os.environ,
                    "PATH": str(work) + os.pathsep + os.environ["PATH"],
                    "GITHUB_OUTPUT": str(output),
                    "REPO": "xorbitsai/inference",
                    "PR_NUMBER": "1",
                    "GITHUB_RUN_ID": "7",
                    "HEAD_SHA": self.HEAD,
                    "TEST_SHA": self.TEST_SHA,
                    **env,
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse((work / "unexpected").exists(), result.stderr)
            return output.read_text().strip()

    def approval(self, event, reviews=(), permissions=None):
        responses = {}
        if event in ("pull_request", "pull_request_review"):
            pages = (
                None
                if reviews is None
                else [
                    [
                        {
                            "user": {"login": login},
                            "state": state,
                            "author_association": association,
                            "commit_id": sha,
                        }
                    ]
                    for login, state, association, sha in reviews
                ]
            )
            responses["pulls/1/reviews?per_page=100"] = pages
            for login, permission in (permissions or {}).items():
                responses[f"collaborators/{login}/permission"] = (
                    None if permission is None else {"permission": permission}
                )
        return self.run_gh_step(APPROVAL_STEP, responses, EVENT_NAME=event)

    def test_both_events_use_current_repository_permissions(self):
        approval = ("yes", "APPROVED", "CONTRIBUTOR", self.HEAD)
        retained = ("yes", "APPROVED", "CONTRIBUTOR", "a" * 40)
        veto = ("no", "CHANGES_REQUESTED", "CONTRIBUTOR", self.HEAD)
        read_only = ("outside", "APPROVED", "MEMBER", self.HEAD)
        reader_veto = ("outside", "CHANGES_REQUESTED", "COLLABORATOR", self.HEAD)
        cases = [
            ((), False),
            (None, False),
            ((read_only,), False),
            ((approval,), True),
            ((retained,), True),
            ((retained, veto), False),
            ((approval, veto), False),
            ((approval, reader_veto), True),
            ((approval, veto, ("no", "DISMISSED", "CONTRIBUTOR", self.HEAD)), True),
            ((approval, ("yes", "COMMENTED", "MEMBER", self.HEAD)), True),
            ((approval, ("yes", "DISMISSED", "MEMBER", self.HEAD)), False),
        ]
        permissions = {"yes": "admin", "no": "write", "outside": "read"}
        for event in ("pull_request", "pull_request_review"):
            for reviews, approved in cases:
                with self.subTest(event=event, reviews=reviews):
                    self.assertEqual(
                        self.approval(event, reviews, permissions),
                        f"approved={str(approved).lower()}",
                    )

    def test_unreadable_permissions_do_not_override_a_possible_veto(self):
        reviews = (
            ("yes", "APPROVED", "CONTRIBUTOR", self.HEAD),
            ("no", "CHANGES_REQUESTED", "CONTRIBUTOR", self.HEAD),
        )
        for event in ("pull_request", "pull_request_review"):
            with self.subTest(event=event):
                self.assertEqual(
                    self.approval(event, reviews, {"yes": "write", "no": None}),
                    "approved=false",
                )

    def test_submitting_reviewer_must_have_write_permission_to_start_lint(self):
        for permission, allowed in (
            ("admin", True),
            ("write", True),
            ("read", False),
            ("none", False),
            (None, False),
        ):
            response = (
                None
                if permission is None
                else {"permission": permission, "role_name": "custom"}
            )
            with self.subTest(permission=permission):
                self.assertEqual(
                    self.run_gh_step(
                        REVIEWER_STEP,
                        {"collaborators/reviewer/permission": response},
                        REVIEWER="reviewer",
                    ),
                    f"approved={str(allowed).lower()}",
                )

    def test_main_and_manual_runs_test_every_python(self):
        for event in ("push", "workflow_dispatch"):
            with self.subTest(event=event):
                self.assertEqual(self.approval(event), "approved=true")
                self.assertEqual(
                    self.run_gh_step(MATRIX_STEP, {}, HEAD_SHA=""), "available=true"
                )

    def matrix(
        self,
        *,
        app="github-actions",
        lint_status="completed",
        lint_conclusion="success",
        reserve_conclusion="success",
        run_conclusion=None,
        test_sha=TEST_SHA,
        workflow_path=PYTHON_WORKFLOW_PATH,
        run_id=8,
        api_failure=None,
    ):
        checks = {
            "check_runs": [
                {
                    "id": 1,
                    "name": "lint (ubuntu-latest, 3.11)",
                    "status": lint_status,
                    "conclusion": lint_conclusion,
                    "app": {"slug": app},
                    "details_url": "https://github.com/xorbitsai/inference"
                    f"/actions/runs/{run_id}/job/1",
                }
            ]
        }
        return self.run_gh_step(
            MATRIX_STEP,
            {
                f"commits/{self.HEAD}/check-runs?filter=all&per_page=100": (
                    None if api_failure == "checks" else checks
                ),
                "actions/jobs/1": (
                    None
                    if api_failure == "job"
                    else {
                        "steps": [
                            {
                                "name": f"Reserve older Python tests for {test_sha}",
                                "conclusion": reserve_conclusion,
                            }
                        ]
                    }
                ),
                f"actions/runs/{run_id}": (
                    None
                    if api_failure == "run"
                    else {"path": workflow_path, "conclusion": run_conclusion}
                ),
            },
        )

    def test_first_successful_lint_can_reserve_older_versions(self):
        checks = f"commits/{self.HEAD}/check-runs?filter=all&per_page=100"
        self.assertEqual(
            self.run_gh_step(MATRIX_STEP, {checks: {"check_runs": []}}),
            "available=true",
        )
        for options in (
            {"lint_conclusion": "failure"},
            {"lint_status": "queued"},
            {"reserve_conclusion": "skipped"},
            {"run_conclusion": "cancelled"},
            {"test_sha": "d" * 40},
            {"app": "codecov"},
            {"workflow_path": ".github/workflows/other.yaml"},
            {"run_id": 7},
        ):
            with self.subTest(options=options):
                self.assertEqual(self.matrix(**options), "available=true")

    def test_successful_reservation_blocks_duplicates_before_tests_are_created(self):
        for conclusion in (None, "success", "failure"):
            with self.subTest(conclusion=conclusion):
                self.assertEqual(self.matrix(run_conclusion=conclusion), "")

    def test_unreadable_reservations_skip_only_the_older_versions(self):
        for failure in ("checks", "job", "run"):
            with self.subTest(failure=failure):
                self.assertEqual(self.matrix(api_failure=failure), "")

    def test_only_approved_reviews_enter_the_repository_permission_check(self):
        self.assertEqual(
            WORKFLOW[True]["pull_request_review"], {"types": ["submitted"]}
        )
        condition = " ".join(JOBS["changes"]["if"].split())
        self.assertIn(
            "(github.event_name != 'pull_request_review' ||"
            " github.event.review.state == 'approved')",
            condition,
        )
        self.assertNotIn("author_association", condition)
        self.assertEqual(
            REVIEWER_STEP["if"], "${{ github.event_name == 'pull_request_review' }}"
        )
        self.assertEqual(
            REVIEWER_STEP["env"]["REVIEWER"],
            "${{ github.event.review.user.login || github.actor }}",
        )
        self.assertEqual(
            JOBS["changes"]["outputs"]["reviewer_can_write"],
            "${{ steps.reviewer.outputs.approved }}",
        )
        self.assertIn(
            "github.event_name == 'pull_request_review' && github.run_id",
            WORKFLOW["concurrency"]["group"],
        )
        self.assertEqual(
            WORKFLOW["concurrency"]["cancel-in-progress"],
            "${{ github.event_name != 'pull_request_review' }}",
        )
        # Approval retains the PR diff and bypasses jobs that already ran on push.
        self.assertIn(
            '|| [ "${{ github.event_name }}" = "pull_request_review" ]; then',
            GPU_STEP["run"],
        )
        for name in (
            "build_test_job",
            "platform_test_job",
            "metal_test_job",
            "install_script",
        ):
            with self.subTest(name):
                self.assertIn(
                    "github.event_name != 'pull_request_review'", JOBS[name]["if"]
                )
        self.assertIn(
            "(github.event_name == 'pull_request' || github.ref == 'refs/heads/main')",
            JOBS["gpu_test_job"]["if"],
        )

    def test_push_and_approval_serialize_successful_lint_reservations(self):
        lint = JOBS["lint"]
        concurrency = lint["concurrency"]
        self.assertIn("github.event.pull_request.head.sha", concurrency["group"])
        self.assertNotIn("github.event_name", concurrency["group"])
        self.assertIs(concurrency["cancel-in-progress"], False)
        self.assertEqual(concurrency["queue"], "max")
        self.assertEqual(
            " ".join(lint["if"].split()),
            "${{ github.event_name != 'pull_request_review' ||"
            " (needs.changes.outputs.reviewer_can_write == 'true' &&"
            " needs.changes.outputs.docs_only != 'true') }}",
        )
        self.assertEqual(
            lint["outputs"]["full_matrix"], "${{ steps.reserve.outputs.full_matrix }}"
        )
        approval, matrix, reserve = lint["steps"][-3:]
        self.assertEqual((approval, matrix), (APPROVAL_STEP, MATRIX_STEP))
        self.assertEqual(
            matrix["if"], "${{ steps.approval.outputs.approved == 'true' }}"
        )
        self.assertEqual(
            reserve["if"], "${{ steps.matrix.outputs.available == 'true' }}"
        )
        self.assertEqual(
            reserve["name"], "Reserve older Python tests for ${{ github.sha }}"
        )
        self.assertEqual(lint["permissions"]["checks"], "read")
        self.assertEqual(lint["permissions"]["actions"], "read")

    def test_full_matrix_jobs_add_the_older_pythons_to_the_same_jobs(self):
        pairs = {
            "full_matrix_linux_test_job": (
                "build_test_job",
                ["3.11", "3.12", "3.13"],
                "needs.changes.outputs.docs_only != 'true'",
            ),
            "full_matrix_platform_test_job": (
                "platform_test_job",
                ["3.11"],
                "needs.changes.outputs.platform == 'true'",
            ),
        }
        for name, (base_name, versions, scope) in pairs.items():
            with self.subTest(name):
                job, base = JOBS[name], JOBS[base_name]
                matrix = job["strategy"]["matrix"]
                self.assertEqual(matrix["python-version"], versions)
                for key in ("runs-on", "needs", "defaults", "steps"):
                    self.assertEqual(job[key], base[key], key)
                if base_name == "build_test_job":
                    self.assertNotIn("shard", matrix)
                    self.assertNotIn("LINUX_SHARD", job["env"])
                    self.assertEqual(
                        base["env"],
                        {**job["env"], "LINUX_SHARD": "${{ matrix.shard }}"},
                    )
                    self.assertEqual(
                        base["name"].replace(", ${{ matrix.shard }}", ""), job["name"]
                    )
                else:
                    self.assertEqual(job["name"], base["name"])
                    self.assertEqual(job["env"], base["env"])
                for key in ("os", "module"):
                    self.assertEqual(matrix[key], base["strategy"]["matrix"][key])
                self.assertIs(job["strategy"]["fail-fast"], False)
                self.assertEqual(
                    " ".join(job["if"].split()),
                    "${{ needs.lint.result == 'success' &&"
                    " needs.lint.outputs.full_matrix == 'true' && " + scope + " }}",
                )
                self.assertEqual(
                    base["if"],
                    "${{ github.event_name != 'pull_request_review' && "
                    + scope
                    + " }}",
                )

    def test_documentation_content_uses_lightweight_ci(self):
        paths = [
            "README.md",
            "README_zh_CN.md",
            "READMES/README_ar.md",
            "READMES/README_zh_TW.md",
            "doc/source/models/model_abilities/video.rst",
            "doc/source/locale/zh_CN/LC_MESSAGES/models/video.po",
            "doc/source/locale/models/video.pot",
            "doc/source/_static/images/new screenshot.png",
            "doc/source/_static/custom.css",
        ]
        for event in ("pull_request", "push"):
            with self.subTest(event=event):
                self.assertEqual(
                    self.select(paths, event=event, step=DOCS_STEP),
                    {"docs_only": "true"},
                )

    def test_docs_mixed_code_and_build_configuration_keep_normal_ci(self):
        for path in (
            "xinference/api/restful_api.py",
            "frontend/README.md",
            "READMES/README_update.py",
            "doc/source/conf.py",
            "doc/source/gen_docs.py",
            "doc/build_i18n.py",
            "doc/i18n_locales.py",
            "doc/Makefile",
            ".readthedocs.yaml",
            ".github/workflows/python.yaml",
            "pyproject.toml",
            "build_backend.py",
            "build_web.py",
            "unknown-file",
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    self.select(["README.md", path], step=DOCS_STEP),
                    {"docs_only": "false"},
                )

    def test_manual_unknown_and_empty_diffs_keep_normal_ci(self):
        for kwargs in (
            {"paths": []},
            {"paths": ["README.md"], "event": "workflow_dispatch"},
            {"paths": ["README.md"], "diff_available": False},
        ):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(
                    self.select(**kwargs, step=DOCS_STEP), {"docs_only": "false"}
                )

    def test_docs_skip_expensive_checks_but_preserve_lint_status(self):
        lint = JOBS["lint"]
        self.assertEqual(lint["needs"], ["changes"])
        self.assertEqual(lint["strategy"]["matrix"]["os"], ["ubuntu-latest"])
        self.assertEqual(lint["strategy"]["matrix"]["python-version"], ["3.11"])
        heavy = False
        for step in lint["steps"]:
            if step["name"] == "Install lint and workflow test dependencies":
                heavy = True
            if heavy and step.get("id") not in ("matrix", "reserve"):
                self.assertEqual(
                    step["if"], "${{ needs.changes.outputs.docs_only != 'true' }}"
                )
            elif "documentation" in step["name"]:
                self.assertEqual(
                    step["if"], "${{ needs.changes.outputs.docs_only == 'true' }}"
                )
        self.assertTrue(heavy)
        self.assertEqual(
            JOBS["build_test_job"]["if"],
            "${{ github.event_name != 'pull_request_review' && needs.changes.outputs.docs_only != 'true' }}",
        )

    def test_docs_validate_only_changed_existing_catalogs(self):
        step = next(
            step
            for step in JOBS["lint"]["steps"]
            if step["name"] == "Check documentation changes and translations"
        )
        for event in ("pull_request", "push"):
            with self.subTest(event=event), tempfile.TemporaryDirectory() as directory:
                work = Path(directory)
                catalogs = work / "doc/source/locale/zh_CN/LC_MESSAGES"
                catalogs.mkdir(parents=True)
                changed = catalogs / "changed catalog.po"
                deleted = catalogs / "deleted.po"
                unchanged = catalogs / "unchanged.po"
                for catalog in (changed, deleted, unchanged):
                    catalog.write_text("original\n")

                def git(*args):
                    return subprocess.check_output(
                        [
                            "git",
                            "-c",
                            "core.hooksPath=/dev/null",
                            "-c",
                            "commit.gpgsign=false",
                            *args,
                        ],
                        cwd=work,
                        text=True,
                        stderr=subprocess.DEVNULL,
                    ).strip()

                git("init", "-q")
                git("config", "user.name", "CI Test")
                git("config", "user.email", "ci@example.invalid")
                git("add", ".")
                git("commit", "-qm", "base")
                base = git("rev-parse", "HEAD")
                changed.write_text("updated\n")
                deleted.unlink()
                git("add", ".")
                git("commit", "-qm", "docs")
                head = git("rev-parse", "HEAD")
                (work / "bin").mkdir()
                for command in ("msgfmt", "python"):
                    fake = work / "bin" / command
                    fake.write_text(
                        f"#!{sys.executable}\n"
                        "import json, os, sys\n"
                        "with open(os.environ['TRACE'], 'a') as trace:\n"
                        "    trace.write(json.dumps(sys.argv) + '\\n')\n"
                    )
                    fake.chmod(0o755)
                trace = work / "trace"
                subprocess.run(
                    [
                        "bash",
                        "-e",
                        "-o",
                        "pipefail",
                        "-c",
                        step["run"].replace("${{ github.event_name }}", event),
                    ],
                    cwd=work,
                    env={
                        **os.environ,
                        "PATH": str(work / "bin") + os.pathsep + os.environ["PATH"],
                        "TRACE": str(trace),
                        "TEST_BASE_SHA": base,
                        "TEST_HEAD_SHA": head,
                    },
                    check=True,
                    capture_output=True,
                    text=True,
                )
                calls = [json.loads(line) for line in trace.read_text().splitlines()]
                self.assertEqual(len(calls), 2)
                self.assertEqual(
                    calls[0][1:],
                    [
                        "--check",
                        "--check-format",
                        "-o",
                        "/dev/null",
                        str(changed.relative_to(work)),
                    ],
                )
                self.assertEqual(calls[1][1:], ["doc/build_i18n.py", "--all"])

    def test_platform_versions_share_one_condition_and_test_step(self):
        platform = JOBS["platform_test_job"]
        self.assertEqual(
            platform["if"],
            "${{ github.event_name != 'pull_request_review' && needs.changes.outputs.platform == 'true' }}",
        )
        self.assertEqual(platform["steps"], JOBS["build_test_job"]["steps"])
        self.assertEqual(platform["steps"], JOBS["metal_test_job"]["steps"])
        self.assertEqual(
            platform["env"]["TEST_SUITE"], "${{ needs.changes.outputs.platform_suite }}"
        )

    def test_workflow_has_no_schedule(self):
        # PyYAML's YAML 1.1 loader treats the key `on` as a boolean.
        triggers = WORKFLOW.get("on", WORKFLOW.get(True))
        self.assertNotIn("schedule", triggers)
        self.assertIn("workflow_dispatch", triggers)

    def test_kv_handoff_only_runs_after_lint_in_the_parent_workflow(self):
        caller = JOBS["kv_handoff"]
        self.assertEqual(caller["needs"], ["lint", "changes"])
        self.assertEqual(
            " ".join(caller["if"].split()),
            "(github.event_name == 'workflow_dispatch' && inputs.kv_handoff_runner != '') || "
            "(needs.changes.outputs.kv_handoff == 'true' && "
            "(github.event_name == 'pull_request' || "
            "(github.event_name == 'push' && vars.KV_HANDOFF_GPU_RUNNER != '')))",
        )
        self.assertEqual(
            JOBS["changes"]["outputs"]["kv_handoff"],
            "${{ steps.kv_handoff.outputs.kv_handoff }}",
        )
        self.assertEqual(
            caller["with"]["runner"],
            "${{ github.event_name == 'pull_request' && 'gpu-t4' || "
            "inputs.kv_handoff_runner || vars.KV_HANDOFF_GPU_RUNNER }}",
        )
        self.assertIn(
            "kv_handoff_runner", WORKFLOW[True]["workflow_dispatch"]["inputs"]
        )
        child = yaml.safe_load((ROOT / caller["uses"]).read_text())
        self.assertEqual(set(child[True]), {"workflow_call"})
        self.assertNotIn("concurrency", child)
        self.assertEqual(child["jobs"]["handoff"]["runs-on"], "${{ inputs.runner }}")

    def test_kv_handoff_path_selection(self):
        for event in ("pull_request", "push"):
            for path in (
                ".github/workflows/kv-handoff-gpu.yaml",
                "xinference/core/tests/test_model_generation_gpu.py",
                "xinference/core/model_reload.py",
                "xinference/model/llm/sglang/gc_lifecycle.py",
                "xinference/model/llm/vllm/kv_handoff_engine.py",
                "xinference/model/llm/vllm/xavier/shard_restore.py",
                "xinference/model/llm/xavier/backends/lmcache.py",
                "xinference/model/llm/xavier/backends/torch/snapshot.py",
                "xinference/model/llm/xavier/tests/test_backends.py",
            ):
                with self.subTest(path=path, event=event):
                    self.assertEqual(
                        self.select(
                            ["README.md", path], event=event, step=HANDOFF_STEP
                        ),
                        {"kv_handoff": "true"},
                    )
            unrelated = [
                "doc/source/index.rst",
                "xinference/core/tests/test_pd_launch.py",
                "xinference/model/llm/vllm/kv_handoff/other.py",
                "xinference/model/llm/xavier/tests/test_mooncake.py",
            ]
            self.assertEqual(
                self.select(unrelated, event=event, step=HANDOFF_STEP),
                {"kv_handoff": "false"},
            )
            self.assertEqual(
                self.select([], event=event, diff_available=False, step=HANDOFF_STEP),
                {"kv_handoff": "true"},
            )

    def test_installer_only_runs_after_lint_in_the_parent_workflow(self):
        caller = JOBS["install_script"]
        self.assertEqual(caller["needs"], ["lint", "changes"])
        self.assertEqual(
            caller["if"],
            "${{ github.event_name != 'pull_request_review' && needs.changes.outputs.install == 'true' }}",
        )
        self.assertEqual(
            JOBS["changes"]["outputs"]["install"],
            "${{ steps.install.outputs.install }}",
        )
        installer = yaml.safe_load((ROOT / caller["uses"]).read_text())
        self.assertEqual(
            installer.get("on", installer.get(True)), {"workflow_call": None}
        )
        # The caller owns cancellation; a shared concurrency group in the
        # reusable workflow could cancel its own parent.
        self.assertNotIn("concurrency", installer)
        self.assertEqual(
            installer["jobs"]["install"]["strategy"]["matrix"]["os"],
            ["ubuntu-latest", "macos-latest", "windows-latest"],
        )

    def test_installer_path_selection(self):
        for path in (
            "scripts/install.sh",
            "scripts/install.ps1",
            "scripts/check_install.py",
            "scripts/manage_install.py",
            "pyproject.toml",
            "xinference/deploy/service.py",
            "xinference/deploy/cmdline.py",
            "xinference/deploy/test/test_service.py",
            "xinference/deploy/test/test_installer.py",
            ".github/workflows/install-script.yaml",
            ".github/workflows/python.yaml",
        ):
            for event in ("pull_request", "push"):
                with self.subTest(path=path, event=event):
                    self.assertEqual(
                        self.select([path], event=event, step=INSTALL_STEP),
                        {"install": "true"},
                    )
        for paths in (
            [],
            ["README.md", "doc/source/getting_started.rst"],
            ["frontend/src/app/page.tsx", "xinference/core/worker.py"],
            ["scripts/other.py", ".github/workflows/assign.yaml"],
        ):
            with self.subTest(paths=paths):
                self.assertEqual(
                    self.select(paths, step=INSTALL_STEP), {"install": "false"}
                )

    def test_installer_runs_when_diff_is_unavailable(self):
        for event in ("pull_request", "push", "workflow_dispatch"):
            with self.subTest(event=event):
                self.assertEqual(
                    self.select(
                        ["README.md"],
                        event=event,
                        diff_available=False,
                        step=INSTALL_STEP,
                    ),
                    {"install": "true"},
                )

    def test_docs_frontend_and_unrelated_changes_skip_platforms(self):
        for paths in (
            [],
            ["README.md", "doc/source/getting_started.rst"],
            ["frontend/src/app/page.tsx", "xinference/ui/web/dist/index.html"],
            [".github/workflows/assign.yaml"],
        ):
            with self.subTest(paths=paths):
                self.assertEqual(
                    self.select(paths),
                    {"platform": "false", "metal": "false", "suite": "platform"},
                )

    def test_shared_runtime_and_mlx_changes_run_platforms_and_metal(self):
        for path in (
            "xinference/core/worker.py",
            "xinference/api/restful_api.py",
            "xinference/client/restful/restful_client.py",
            "xinference/deploy/local.py",
            "xinference/conftest.py",
            "xinference/model/utils.py",
            "xinference/model/llm/mlx/core.py",
            "xinference/model/llm/llm_family.py",
            "xinference/model/llm/models/qwen.json",
            "xinference/model/llm/tool_parsers/glm4_tool_parser.py",
            "xinference/model/llm/sglang/xavier/settings.py",
            "xinference/model/llm/xavier/contract.py",
            "xinference/model/audio/whisper_mlx.py",
            "xinference/model/scheduler/core.py",
            "xinference/thirdparty/f5_tts/module.py",
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    self.select([path]),
                    {"platform": "true", "metal": "true", "suite": "platform"},
                )

    def test_other_engines_and_scripts_do_not_trigger_metal(self):
        for path in (
            "xinference/model/llm/vllm/core.py",
            "xinference/model/llm/sglang/core.py",
            "xinference/model/llm/trt_llm/core.py",
            "xinference/model/llm/transformers/core.py",
            "xinference/model/llm/llama_cpp/core.py",
            "xinference/model/embedding/core.py",
            "xinference/model/image/core.py",
            "xinference/model/video/core.py",
            "scripts/install.ps1",
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    self.select([path]),
                    {"platform": "true", "metal": "false", "suite": "platform"},
                )

    def test_ci_and_dependency_changes_keep_focused_platform_scope(self):
        for path in (
            ".github/workflows/python.yaml",
            ".github/requirements/model-ci-constraints.txt",
            ".github/scripts/tests/test_python_workflow.py",
            ".pre-commit-config.yaml",
            "pyproject.toml",
            "build_backend.py",
            "build_web.py",
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    self.select([path]),
                    {"platform": "true", "metal": "true", "suite": "platform"},
                )

    def test_manual_checks_missing_diffs_and_mixed_changes(self):
        for options in ({"event": "workflow_dispatch"}, {"diff_available": False}):
            with self.subTest(options=options):
                self.assertEqual(
                    self.select(["README.md"], **options),
                    {
                        "platform": "true",
                        "metal": "true",
                        "suite": (
                            "full"
                            if options.get("event") == "workflow_dispatch"
                            else "platform"
                        ),
                    },
                )
        paths = ["xinference/model/llm/vllm/core.py", "xinference/core/worker.py"]
        for event in ("pull_request", "push"):
            for ordered in (paths, list(reversed(paths))):
                with self.subTest(event=event, paths=ordered):
                    self.assertEqual(
                        self.select(ordered, event=event),
                        {
                            "platform": "true",
                            "metal": "true",
                            "suite": "platform",
                        },
                    )

    def test_main_pushes_use_the_same_focused_platform_scope(self):
        for path, metal in (
            ("xinference/core/worker.py", "true"),
            ("xinference/model/llm/llama_cpp/core.py", "false"),
            ("scripts/install.ps1", "false"),
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    self.select([path], event="push"),
                    {"platform": "true", "metal": metal, "suite": "platform"},
                )
        self.assertEqual(self.select(["README.md"], event="push")["platform"], "false")

    def test_renames_classify_both_source_and_destination(self):
        for source, destination in (
            ("xinference/core/worker.py", "doc/worker.py"),
            ("xinference/model/llm/mlx/core.py", "xinference/model/llm/vllm/core.py"),
        ):
            with (
                self.subTest(source=source),
                tempfile.TemporaryDirectory() as directory,
            ):
                work = Path(directory)

                def git(*args):
                    return subprocess.run(
                        [
                            "git",
                            "-c",
                            "core.hooksPath=/dev/null",
                            "-c",
                            "commit.gpgsign=false",
                            "-c",
                            "user.name=CI",
                            "-c",
                            "user.email=ci@example.invalid",
                            *args,
                        ],
                        cwd=work,
                        check=True,
                        capture_output=True,
                        text=True,
                    ).stdout.strip()

                git("init", "-q")
                old = work / source
                old.parent.mkdir(parents=True)
                old.write_text("# unchanged content\n")
                git("add", ".")
                git("commit", "-qm", "before")
                base = git("rev-parse", "HEAD")
                new = work / destination
                new.parent.mkdir(parents=True)
                old.rename(new)
                git("add", "-A")
                git("commit", "-qm", "rename")
                head = git("rev-parse", "HEAD")
                self.assertEqual(
                    git("diff", "-M", "--name-only", base, head), destination
                )
                script = (
                    GPU_STEP["run"]
                    .replace("${{ github.event_name }}", "pull_request")
                    .replace("${{ github.event.pull_request.base.sha }}", base)
                    .replace("${{ github.event.pull_request.head.sha }}", head)
                    .replace("${{ github.event.before }}", base)
                    .replace("${{ github.sha }}", head)
                )
                subprocess.run(
                    ["bash", "-e", "-o", "pipefail", "-c", script],
                    cwd=work,
                    env={**os.environ, "GITHUB_OUTPUT": str(work / "outputs")},
                    check=True,
                    capture_output=True,
                    text=True,
                )
                paths = (work / "changed-files.txt").read_text().splitlines()
                self.assertEqual(set(paths), {source, destination})
                self.assertEqual(
                    self.select(paths, step=DOCS_STEP), {"docs_only": "false"}
                )
                self.assertEqual(
                    self.select(paths),
                    {"platform": "true", "metal": "true", "suite": "platform"},
                )

    def test_engine_suites_run_only_on_supported_platforms(self):
        windows = self.commands("windows-latest", suite="full")
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0][-1], "xinference")
        for path in (
            "xinference/model/llm/mlx",
            "xinference/model/llm/vllm",
            "xinference/model/llm/sglang",
            "xinference/model/llm/trt_llm",
            "xinference/model/embedding/vllm",
            "xinference/model/rerank/vllm",
        ):
            index = windows[0].index(path)
            self.assertEqual(windows[0][index - 1], "--ignore")
        self.assertNotIn("xinference/model/llm/xavier", windows[0])
        macos = self.commands("macos-latest")
        self.assertEqual(len(macos), 2)
        self.assertEqual(macos[1][-1], "xinference/model/llm/mlx/tests")
        linux = self.commands("ubuntu-latest", suite="full")
        self.assertEqual(len(linux), 2)
        self.assertIn("benchmark/tests/test_benchmark_pd.py", linux[1])
        self.assertNotIn("xinference/model/llm/mlx/tests", linux[1])
        for name in (
            "test_anthropic_runtime.py",
            "test_context_length.py",
            "test_structured.py",
        ):
            self.assertIn(f"xinference/model/llm/mlx/tests/{name}", linux[1])

    def test_both_python_versions_use_identical_selection(self):
        for platform in ("windows-latest", "macos-latest"):
            for suite in ("platform", "full"):
                with self.subTest(platform=platform, suite=suite):
                    self.assertEqual(
                        self.commands(platform, "3.11", suite),
                        self.commands(platform, "3.14", suite),
                    )
        for command in self.commands("windows-latest", suite="full"):
            self.assertNotIn("-m", command)

    def test_linux_explicit_targets_are_passed_unchanged(self):
        for version in ("3.11", "3.12", "3.13"):
            for suite in ("platform", "full"):
                with self.subTest(version=version, suite=suite):
                    linux = self.commands("ubuntu-latest", version, suite)
                    self.assertEqual(len(linux), 2)
                    self.assertEqual("--cov=xinference" in linux[0], version == "3.11")
                    self.assertEqual(linux[1][-len(LINUX_PATHS) :], LINUX_PATHS)
        for target in LINUX_PATHS:
            self.assertTrue((ROOT / target.split("::", 1)[0]).exists(), target)

    def test_linux_shards_partition_the_full_suite_and_run_explicit_targets_first(self):
        main, extra = self.commands("ubuntu-latest", "3.13", "full")
        core = self.commands("ubuntu-latest", "3.14", "full", shard="core-deploy")
        remaining = self.commands("ubuntu-latest", "3.14", "full", shard="remaining")
        self.assertEqual(main[-1], "xinference")
        self.assertEqual(core, [[*main[:-1], "xinference/core", "xinference/deploy"]])
        self.assertEqual(
            remaining,
            [
                extra,
                [*main, "--ignore", "xinference/core", "--ignore", "xinference/deploy"],
            ],
        )

    def test_linux_shards_report_failures_without_skipping_remaining_tests(self):
        for shard, fail_call in (
            ("core-deploy", 1),
            ("remaining", 1),
            ("remaining", 2),
        ):
            with self.subTest(shard=shard, fail_call=fail_call):
                calls = self.commands(
                    "ubuntu-latest", "3.14", "full", shard=shard, fail_call=fail_call
                )
                self.assertEqual(len(calls), 1 if shard == "core-deploy" else 2)

    def test_linux_result_preserves_check_name_and_propagates_matrix_failure(self):
        job = JOBS["linux_test_result"]
        self.assertEqual(
            job["name"], "build_test_job (ubuntu-latest, 3.14, xinference)"
        )
        self.assertEqual(job["needs"], "build_test_job")
        self.assertEqual(
            job["if"], "${{ !cancelled() && needs.build_test_job.result != 'skipped' }}"
        )
        for result in ("success", "failure", "cancelled"):
            script = job["steps"][0]["run"].replace(
                "${{ needs.build_test_job.result }}", result
            )
            status = subprocess.run(["bash", "-c", script]).returncode
            self.assertEqual(status == 0, result == "success")

    def test_new_engine_test_directories_require_platform_classification(self):
        # Shared directories discover new tests automatically. A new engine
        # directory needs an explicit platform decision before CI can pass.
        shared = {
            "llm": {
                "llama_cpp",
                "strata",  # POSIX-only tests skip on Windows.
                "tests",
                "tool_parsers",
                "transformers",
                "xavier",
            },
            "embedding": {
                "flag",
                "llama_cpp",
                "sentence_transformers",
                "tests",
                "wemm_gguf",  # Mocked runner and platform checks.
            },
            "rerank": {"llama_cpp", "sentence_transformers", "tests"},
        }
        restricted = {
            "llm": {"mlx", "sglang", "trt_llm", "vllm"},
            "embedding": {"vllm"},
            "rerank": {"vllm"},
        }
        windows = self.commands("windows-latest", suite="full")[0]
        ignores = {
            value for option, value in zip(windows, windows[1:]) if option == "--ignore"
        }
        for family, shared_names in shared.items():
            root = ROOT / "xinference/model" / family
            actual = {
                path.relative_to(root).parts[0] for path in root.rglob("test_*.py")
            }
            self.assertLessEqual(
                actual,
                shared_names | restricted[family],
                f"Classify new {family} test directories and update platform selection",
            )
            for name in restricted[family]:
                self.assertIn(f"xinference/model/{family}/{name}", ignores)
            for name in shared_names:
                self.assertNotIn(f"xinference/model/{family}/{name}", ignores)

    def test_new_files_and_cases_run_without_registration(self):
        command = self.commands("windows-latest")[0]
        marker = command[command.index("-m") + 1]
        self.assertEqual(marker, "not platform_slow")
        ignores = [
            value for option, value in zip(command, command[1:]) if option == "--ignore"
        ]
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            package = work / "xinference/deploy/test"
            package.mkdir(parents=True)
            self.assertIn("xinference/deploy/test", command)
            (work / "pytest.ini").write_text(
                "[pytest]\nmarkers = platform_slow: slow model integration\n"
            )
            existing = package / "test_existing.py"
            existing.write_text(
                "import pytest\n"
                "def test_existing_unit(): pass\n"
                "@pytest.mark.platform_slow\n"
                "def test_download(): raise AssertionError('expensive integration')\n"
            )
            # A new case in an existing module and a completely new module
            # both run; even sharing a slow test's name prefix is safe.
            with existing.open("a") as output:
                output.write("def test_download_new_unit(): pass\n")
            (package / "test_new.py").write_text("def test_new_unit(): pass\n")
            args = [
                sys.executable,
                "-m",
                "pytest",
                "--noconftest",
                "-q",
                "-m",
                marker,
            ]
            for path in ignores:
                args.extend(["--ignore", path])
            result = subprocess.run(
                [*args, "xinference/deploy/test"],
                cwd=work,
                env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("3 passed, 1 deselected", result.stdout)

    def test_platform_scope_excludes_pure_model_regression_grids(self):
        for platform in ("windows-latest", "macos-latest"):
            command = self.commands(platform)[0]
            self.assertNotIn("xinference", command)
            self.assertNotIn("xinference/model/llm/tests", command)
            self.assertNotIn(
                "xinference/model/llm/tests/test_multimodal_context_length.py", command
            )
            for path in PLATFORM_PATHS:
                self.assertTrue((ROOT / path).exists(), path)
                self.assertIn(path, command)

    def test_platform_install_skips_unused_model_engine_dependencies(self):
        step = next(
            step
            for step in JOBS["build_test_job"]["steps"]
            if step.get("name") == "Install dependencies"
        )
        for platform in ("windows-latest", "macos-latest"):
            for version in ("3.11", "3.14"):
                with (
                    self.subTest(platform=platform, version=version),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    trace = Path(directory) / "pip-calls"
                    script = (
                        'pip() { printf "%s\\n" "$*" >> "$TRACE"; }\n'
                        "python() { :; }\n"
                        + step["run"].replace("${{ matrix.python-version }}", version)
                    )
                    subprocess.run(
                        ["bash", "-e", "-o", "pipefail", "-c", script],
                        cwd=ROOT,
                        env={
                            **os.environ,
                            "TRACE": str(trace),
                            "MODULE": "xinference",
                            "OS": platform,
                            "TEST_SUITE": "platform",
                        },
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    calls = trace.read_text().splitlines()
                    self.assertEqual(
                        calls, ["install -e .[dev]", "install xllamacpp>=0.2.0"]
                    )

    def test_new_test_files_need_an_explicit_coverage_decision(self):
        self.assertTrue(classified_test("xinference/deploy/test/test_new.py", ""))
        self.assertFalse(classified_test("xinference/core/tests/test_new.py", ""))
        self.assertTrue(
            classified_test("xinference/core/tests/test_new.py", "# CI: linux\n")
        )

    def test_explicit_linux_test_files_are_classified(self):
        for path in (
            "xinference/model/llm/trt_llm/tests",
            "xinference/model/llm/vllm/xavier/test/test_v1_engine.py",
            "xinference/model/llm/sglang/tests/test_runtime.py",
            "xinference/model/audio/tests/test_audio_batching.py",
            "xinference/model/audio/tests/test_audio8_tts.py",
        ):
            with self.subTest(path=path):
                self.assertIn(path, LINUX_PATHS)
                self.assertTrue(classified_test(path, ""))

    def test_uncovered_files_are_not_classified_by_linux_targets(self):
        partial_file = "xinference/model/llm/vllm/tests/test_core_chat_model.py"
        self.assertIn(partial_file + "::TestVLLMSanitizeGenerateConfig", LINUX_PATHS)
        for path in (
            "xinference/model/llm/vllm/xavier/test/test_v1_engine_extra.py",
            "xinference/model/image/tests/test_stable_diffusion.py",
            partial_file,
        ):
            with self.subTest(path=path):
                self.assertFalse(classified_test(path, ""))

    def test_changed_tests_have_explicit_platform_coverage(self):
        base = os.environ.get("TEST_BASE_SHA")
        head = os.environ.get("TEST_HEAD_SHA") or "HEAD"
        if not base or not base.strip("0"):
            self.skipTest(
                "GitHub supplies TEST_BASE_SHA for PR/main coverage classification"
            )
        changed = changed_paths(ROOT, base=base, head=head)
        self.assertEqual(coverage_errors(ROOT, changed), [])

    def test_pr_classification_excludes_main_changes_in_merge_checkout(self):
        lint_step = next(
            step
            for step in JOBS["lint"]["steps"]
            if step.get("name") == "Test CI workflow"
        )
        self.assertEqual(
            lint_step["env"]["TEST_HEAD_SHA"],
            "${{ github.event.pull_request.head.sha || github.sha }}",
        )
        pre_commit_step = next(
            step
            for step in JOBS["lint"]["steps"]
            if step.get("name") == "Run pre-commit"
        )
        self.assertEqual(pre_commit_step["env"], lint_step["env"])
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            workflow = work / ".github/workflows/python.yaml"
            workflow.parent.mkdir(parents=True)
            workflow.write_text(yaml.safe_dump(WORKFLOW))

            def git(*args):
                return subprocess.check_output(
                    [
                        "git",
                        "-c",
                        "core.hooksPath=/dev/null",
                        "-c",
                        "commit.gpgsign=false",
                        "-c",
                        "user.name=CI",
                        "-c",
                        "user.email=ci@example.invalid",
                        *args,
                    ],
                    cwd=work,
                    text=True,
                ).strip()

            git("init", "-q", "-b", "main")
            (work / "README.md").write_text("base\n")
            git("add", ".")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD")
            git("checkout", "-qb", "topic")
            selected = work / "xinference/deploy/test/test_branch.py"
            selected.parent.mkdir(parents=True)
            selected.write_text("def test_branch(): pass\n")
            git("add", ".")
            git("commit", "-qm", "PR test")
            head = git("rev-parse", "HEAD")
            git("checkout", "-q", "main")
            unrelated = "xinference/model/llm/tests/test_utils.py"
            upstream_test = work / unrelated
            upstream_test.parent.mkdir(parents=True)
            upstream_test.write_text("def test_upstream(): pass\n")
            git("add", ".")
            git("commit", "-qm", "unrelated main test")
            git("merge", "-q", "--no-ff", "topic", "-m", "CI merge checkout")
            self.assertIn(unrelated, git("diff", "--name-only", f"{base}...HEAD"))
            with (
                patch.dict(os.environ, {"TEST_BASE_SHA": base, "TEST_HEAD_SHA": head}),
                patch(f"{__name__}.ROOT", work),
            ):
                self.test_changed_tests_have_explicit_platform_coverage()

    def test_slow_marker_cannot_exclude_whole_modules_or_classes(self):
        for path in (ROOT / "xinference").rglob("test_*.py"):
            if "thirdparty" in path.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id == "pytestmark":
                            self.assertNotIn(
                                "platform_slow", ast.unparse(node.value), path
                            )
                if isinstance(node, ast.ClassDef):
                    for decorator in node.decorator_list:
                        self.assertNotIn("platform_slow", ast.unparse(decorator), path)


if __name__ == "__main__":
    unittest.main()
