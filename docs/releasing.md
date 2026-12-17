# Releasing

A step-by-step checklist for publishing Phoenix to [PyPI][] as `phoenix-spatial`. The import name stays `phoenix`.
It was written for the first pre-release, `0.0.1rc1`. For later releases, replace the version everywhere and skip
the one-time phases (0 and 1).

How publishing works:

- `.github/workflows/release.yaml` builds the sdist and wheel once, then uploads them with
  [trusted publishing][] (OIDC), so there are no API tokens to create, store or rotate.
- **Running the workflow by hand** ("Run workflow" in the Actions tab) uploads to [TestPyPI][] as a dry run.
- **Publishing a GitHub release** uploads to the real PyPI.
- The version comes only from `version` in `pyproject.toml`. The docs read it from the installed package metadata,
  and so does `importlib.metadata.version("phoenix-spatial")`.
- PyPI refuses packages with direct (git) references in their dependencies, so every dependency, `spatialrefinery`
  included, must be a released package on PyPI.

```{warning}
PyPI and TestPyPI never accept the same filename twice, even after you delete a release. If an upload is broken, bump
the version (`0.0.1rc1` → `0.0.1rc2`) and try again.
```

## Phase 0: One-time accounts

- [ ] Have a PyPI account and a separate TestPyPI account, both with two-factor authentication. The ones used for
      `spatialrefinery` work.
- [ ] Check that you have **admin** rights on `peng-lab/phoenix` on GitHub. You need them to create deployment
      environments.

## Phase 1: Register trusted publishers (one time, about 10 min)

The project doesn't exist on PyPI yet, so you register a _pending_ publisher. It turns into a normal project on the
first successful upload.

- [ ] On PyPI, open _Your account → Publishing_ (<https://pypi.org/manage/account/publishing/>). Under
      _Add a new pending publisher → GitHub_, fill in exactly:

    | Field             | Value             |
    | ----------------- | ----------------- |
    | PyPI Project Name | `phoenix-spatial` |
    | Owner             | `peng-lab`        |
    | Repository name   | `phoenix`         |
    | Workflow name     | `release.yaml`    |
    | Environment name  | `pypi`            |

- [ ] Do the same on TestPyPI (<https://test.pypi.org/manage/account/publishing/>) with **Environment name
      `testpypi`**. All the other values stay the same.
- [ ] On GitHub, go to _Settings → Environments → New environment_, name it `pypi`, and click _Configure environment_.
      Recommended:
    - [ ] _Required reviewers_: add yourself, so every PyPI upload waits for one click of approval.
    - [ ] _Deployment branches and tags_: choose _Selected branches and tags_ and add the tag rule `v*`.
- [ ] Create a second environment named `testpypi`. It doesn't need any protection rules.

## Phase 2: Release-prep pull request

- [ ] Start from an up-to-date `main`: `git switch main && git pull`.
- [ ] Create a branch: `git switch -c release/0.0.1rc1`.
- [ ] In `pyproject.toml`, set `version = "0.0.1rc1"`. Use the canonical [PEP 440][] form: not `0.0.1-rc1` or
      `0.0.1.rc1`.
- [ ] Check that no dependency in `pyproject.toml` is a git reference (`@ git+...`).
- [ ] In `CHANGELOG.md`, rename the current `## [Unreleased]` section to `## [0.0.1rc1] - YYYY-MM-DD`, add a fresh
      empty `## [Unreleased]` above it, and add the link reference at the bottom of the file.
- [ ] Refresh the lockfile: `uv lock`. The project's own version is recorded in `uv.lock`.
- [ ] Run the local checks:
    - [ ] Tests: `hatch test` (on a machine whose NVIDIA driver is older than torch's CUDA build, `CUDA_VISIBLE_DEVICES="" hatch test`).
    - [ ] Docs: `hatch run docs:build`. It runs with `-W`, so warnings fail the build.
    - [ ] Lint and format: `prek run -a`.
- [ ] Build and inspect the distributions:
    - [ ] `rm -rf dist && uv build` produces `dist/phoenix_spatial-0.0.1rc1.tar.gz` and
          `dist/phoenix_spatial-0.0.1rc1-py3-none-any.whl`.
    - [ ] `uvx twine check --strict dist/*` passes. This is what PyPI uses to render the README.
    - [ ] `unzip -l dist/*.whl` lists only `phoenix/**` (including `py.typed`) and
          `phoenix_spatial-0.0.1rc1.dist-info/**` (including `licenses/LICENSE`).
    - [ ] `tar tzf dist/*.tar.gz` contains no `phoenix_demo.ipynb`, `scripts/`, `slurm_scripts/`, weights or data.
    - [ ] In the output of `unzip -p dist/*.whl '*/METADATA' | head -60`, check `Name: phoenix-spatial`,
          `Version: 0.0.1rc1`, `License-Expression: PolyForm-Noncommercial-1.0.0`, and that no `Requires-Dist` line
          contains `@ git+`.
- [ ] Smoke-test the wheel in a throwaway environment:

    ```bash
    uv venv /tmp/phx-wheel
    uv pip install -p /tmp/phx-wheel dist/*.whl
    /tmp/phx-wheel/bin/python -c "import importlib.metadata as m; print(m.version('phoenix-spatial'))"   # -> 0.0.1rc1
    /tmp/phx-wheel/bin/python -c "from phoenix.models.flow_simple import FlowTransformerModel"
    ```

- [ ] Commit, push, and open a pull request. Wait for _Test_, _Check Build_ and the Read the Docs preview to go
      green, then merge into `main`.

## Phase 3: TestPyPI dry run

- [ ] On GitHub, go to _Actions → Release → Run workflow_, keep the branch on `main`, and click _Run workflow_. From a
      terminal with the GitHub CLI, run `gh workflow run release.yaml --ref main`.
- [ ] Both jobs finish green: _Build distributions_ and _Upload to TestPyPI_.
- [ ] Open <https://test.pypi.org/project/phoenix-spatial/0.0.1rc1/> and check that the README renders and that the
      license, project links, classifiers and the "pre-release" marker look right.
- [ ] Install it into a clean environment. TestPyPI doesn't host the dependencies, so they have to come from real
      PyPI:

    ```bash
    uv venv /tmp/phx-test
    uv pip install -p /tmp/phx-test \
      --index-url https://test.pypi.org/simple/ \
      --extra-index-url https://pypi.org/simple/ \
      --index-strategy unsafe-best-match \
      "phoenix-spatial==0.0.1rc1"
    /tmp/phx-test/bin/python -c "import importlib.metadata as m; print(m.version('phoenix-spatial'))"
    /tmp/phx-test/bin/python -c "from phoenix.models.flow_simple import FlowTransformerModel; from phoenix.datasets.zarr_dataset import SpatialDataset"
    ```

- [ ] Optional: run the CPU forward-pass check from the [installation guide](installation.md).
- [ ] If something is wrong, fix it in a new PR, bump to `0.0.1rc2`, and repeat this phase.

## Phase 4: Publish to PyPI

- [ ] On GitHub, go to _Releases → Draft a new release_.
    - [ ] _Choose a tag_: type `v0.0.1rc1` and select _Create new tag on publish_, with target `main`.
    - [ ] _Release title_: `v0.0.1rc1`.
    - [ ] _Description_: paste the `## [0.0.1rc1]` section of `CHANGELOG.md`, or click _Generate release notes_.
    - [ ] Tick **Set as a pre-release**.
- [ ] Click _Publish release_. This starts the _Release_ workflow, which runs _Build distributions_ and then
      _Upload release to PyPI_.
- [ ] If you added a required reviewer to the `pypi` environment, open the workflow run, click _Review deployments_,
      and approve.
- [ ] The run finishes green, and <https://pypi.org/project/phoenix-spatial/0.0.1rc1/> is live.

## Phase 5: Verify and follow up

- [ ] In a clean environment, `pip install --pre phoenix-spatial` installs `0.0.1rc1`. While no final release exists,
      a plain `pip install phoenix-spatial` does not pick up a pre-release. With uv, a plain
      `uv pip install phoenix-spatial` works.
- [ ] Repeat the import checks from Phase 3.
- [ ] Read the Docs: make sure the `phoenix-spatial` project exists, and optionally activate `v0.0.1rc1` under
      _Versions_.
- [ ] Optional: add a PyPI badge to `README.md`: `https://img.shields.io/pypi/v/phoenix-spatial`.
- [ ] Keep collecting changes under `## [Unreleased]`. A final `0.0.1` needs a final `spatialrefinery` release first,
      then repeat Phases 2–5 with `version = "0.0.1"` and leave _Set as a pre-release_ unticked.

## Troubleshooting

`invalid-publisher` from the publish step
: The values registered in Phase 1 don't exactly match the run. Check the owner (`peng-lab`), repository (`phoenix`),
workflow file name (`release.yaml`) and environment name (`pypi` or `testpypi`).

`File already exists`
: That version was already uploaded to this index. Bump the version. Deleting the release doesn't free the filename.

`Can't have direct dependency` (HTTP 400)
: A dependency is a git or URL reference. Replace it with a released version on PyPI.

`spatialrefinery` doesn't resolve
: It only has pre-releases. Pass `--pre` to pip; uv takes them without a flag.

`import instanseg` fails with `invalid literal for int() with base 10: '0rc1'`
: A numpy release candidate was installed, usually by `uv … --prerelease=allow`, and `fastremap` can't parse its
version. Reinstall without that flag.

The workflow waits forever at _Upload release to PyPI_
: The `pypi` environment has a required reviewer. Approve the deployment from the workflow run page.

The tag and the uploaded version differ
: The tag name is only a label. The uploaded version is whatever `pyproject.toml` says at the tagged commit.

[pypi]: https://pypi.org/project/phoenix-spatial/
[testpypi]: https://test.pypi.org/project/phoenix-spatial/
[trusted publishing]: https://docs.pypi.org/trusted-publishers/
[pep 440]: https://peps.python.org/pep-0440/
