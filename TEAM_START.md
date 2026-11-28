# Start from the existing team repository

Vikkash owns setup for [vikkash27/reality-check-hack](https://github.com/vikkash27/reality-check-hack). The scaffold archive contains source files and **no Git history**. Merge it into the existing repository; preserve teammate work and its `.git` directory.

## Join the integrated workspace

The initial shared commit is `c6f6081`. The integrated team branch is `origin/setup/team-scaffold`. From an existing checkout, fetch it and create a separate task worktree. For example, the data owner can run the following for a new DATA-01 assignment.

```sh
git fetch origin
git worktree add -b data/real-audit ../rc-data-audit origin/setup/team-scaffold
cd ../rc-data-audit
make check PYTHON="uv run --python 3.12 python"
```

Use the [task board](docs/team/TASK_BOARD.md) to select an unclaimed task and the [role map](docs/team/ROLES.md) to find its writable paths. The original archive integration procedure follows for reference.

## 1. Open or clone the existing repository

If you already have a checkout, open it. Otherwise:

```sh
git clone https://github.com/vikkash27/reality-check-hack.git
cd reality-check-hack
```

Use your normal authenticated GitHub connection if Git requests access. The scaffold preparation could not inspect the remote, so no claim is made about its current contents, commits or publication status.

Inspect before changing anything:

```sh
git remote -v
git status --short --branch
git log -1 --oneline
```

Confirm the origin is `vikkash27/reality-check-hack`. Keep uncommitted teammate work intact. The lead should inspect the current shared branch and remote changes before deciding the integration base.

## 2. Create an isolated scaffold branch

If the repository has no commits yet, `git log`/`git rev-parse --verify HEAD` will report that HEAD does not exist. In that case, stay in the existing checkout on its current branch, merge the scaffold there, and create the first commit in step 4. Do not run the worktree command until a commit exists.

If the repository already has a commit, create a separate worktree:

```sh
git worktree add ../reality-check-scaffold -b setup/team-scaffold HEAD
cd ../reality-check-scaffold
```

This preserves the original checkout and its uncommitted files. If the branch/worktree already exists, use that existing worktree after inspecting its status. Do not create another repository or replace `.git`.

## 3. Merge the scaffold files

Extract the new scaffold ZIP to a separate temporary folder outside this checkout. Give your core coding agent this task:

```text
We already have https://github.com/vikkash27/reality-check-hack.
Work on setup/team-scaffold in the existing repository/worktree; if the
repository has no commits, use its existing checkout for the first commit.
Inspect git status, remote and existing files first.

Compare the extracted scaffold with this checkout. Merge useful setup,
team docs, interface checks and helpers while preserving teammate work,
existing implementations and Git history. Do not copy over .git or replace
an implemented policy/trainer with a placeholder. Resolve conflicting
interfaces deliberately and record the decision.

Keep the official competition snapshot intact. Use current role/provider
routing: core work belongs to our four humans and Codex/Cursor/Antigravity;
Devin is lightweight QA only. Run the relevant checks, show the diff and
report exactly what was merged and what remains untested.
```

The original participant ZIP stays outside the repository. Large models, datasets, local caches and credentials also stay out of the source commit.

## 4. Check and push the integration branch

After the merged scaffold is coherent:

```sh
make doctor
make check
```

Use Python 3.12. With uv:

```sh
make check PYTHON="uv run --python 3.12 python"
```

The scaffold checks exercise the explicit hold backend and source plumbing. They do not establish trained FLUX inference. If an existing trained implementation has already replaced the scaffold, preserve it and run the appropriate checks for that implementation.

Review the changes, stage the intended files and commit them. When the working tree contains only reviewed intended edits, the normal sequence is:

```sh
git diff --stat
git diff
git status --short
git add <reviewed-paths>
git diff --cached
git commit -m "Add shared team scaffold and QA workflow"
git push -u origin HEAD
```

Replace `<reviewed-paths>` with the files you reviewed. For a repository with existing history, use your team's normal pull-request/integration flow to merge the scaffold branch. For an initially empty repository, this creates its first shared commit on your current branch. No remote changes have been made by this archive.

## 5. Bring the four owners onto the shared branch

Give the three teammates access if they do not already have it. They open their checkout or clone the existing repository, then check out the agreed shared branch after the scaffold merge.

Assign the names in [ROLES.md](docs/team/ROLES.md):

1. **Vikkash:** integration/runtime, compute and submissions.
2. **Teammate 2:** learning and FLUX.
3. **Teammate 3:** simulation/data.
4. **Teammate 4:** evaluation and failure analysis.

Each teammate runs the cheap checks and takes the first ready task in their area. Human owners remain responsible for decisions and interpreting results.

## 6. Start core work and lightweight QA

Give [START_LEAD_PROMPT.md](START_LEAD_PROMPT.md) to the lead. Use [TASK_BOARD.md](docs/team/TASK_BOARD.md) for dependencies and file ownership.

The thirteen core entries are capabilities, not a mandatory thirteen-agent launch. Start Codex/Cursor/Antigravity workers for ready independent tasks. Core writers use separate worktrees or checkouts and distinct output directories. Core owners operate heavy training, generation and evaluation jobs on Modal.

Start **two Devin QA sessions** on independent cheap checks, then expand up to the available 2–50 sessions only when useful separate checks exist. Follow [QA_PLAYBOOK.md](docs/team/QA_PLAYBOOK.md). Devin returns reports; it does not train, provision GPUs, generate data, do heavy implementation, deploy, submit or merge.

## 7. Import the simulator pack where needed

```sh
make pack PACK_ZIP=/absolute/path/reality-check-contestant-pack.zip
```

The importer verifies the archive and puts it under ignored `.local/contestant-pack/`. Follow [PRACTICE_LOCAL.md](docs/PRACTICE_LOCAL.md) for native or image-based practice. Initial source smoke checks need no GPU.

## 8. Run the first four core deliverables concurrently

| Owner | Deliverable |
|---|---|
| Runtime | Actual FLUX load/act path in the pinned runtime; precise blockers |
| Learning | Correct preprocessing and a full backward-pass pilot |
| Data | Audited real episodes, verified command conversion and a valid sim trajectory |
| Evaluation | One public run with saved outcome and failure evidence |

Continue through [the overnight plan](docs/team/OVERNIGHT_PLAN.md). Keep a continuing baseline and parallel core experiments. Use QA to catch cheap regressions quickly while core workers improve the robot policy.
