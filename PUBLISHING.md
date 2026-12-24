# Publishing Imowledge

## 1. GitHub

Create an empty repository `pooyaphoenix/imowledge`, then in the project folder:

```bash
git init -b main
git add .
git status          # check: no private images, .env or data folders
git commit -m "Imowledge 0.1.0"
git remote add origin https://github.com/pooyaphoenix/imowledge.git
git push -u origin main
```

## 2. Accounts

Register on https://pypi.org and https://test.pypi.org (separate accounts), verify the email
and enable two-factor authentication.

## 3. Trusted publishers

On both sites open *Account > Publishing* and add a **pending publisher** (GitHub):

| Field | PyPI | TestPyPI |
|---|---|---|
| Project name | imowledge | imowledge |
| Owner | pooyaphoenix | pooyaphoenix |
| Repository | imowledge | imowledge |
| Workflow | publish.yml | publish.yml |
| Environment | pypi | testpypi |

In the GitHub repository, *Settings > Environments*: create `pypi` and `testpypi`.
A pending publisher does not reserve the name until the first upload.

## 4. Test release

GitHub *Actions > Publish > Run workflow*, then in a fresh virtual environment:

```bash
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "imowledge[server]"
```

Use this only for testing: mixing two indexes is not safe for production installs.

## 5. Release

Create a GitHub release with tag `v0.1.0`. The workflow uploads to PyPI.
Check with `pip install "imowledge[server]"`.

## Later versions

Change `version` in `pyproject.toml` and `__version__` in `src/imowledge/__init__.py`,
commit, and create a new release. PyPI never lets you reuse a version's files.

## Official guides

- https://packaging.python.org/en/latest/tutorials/packaging-projects/
- https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/
- https://docs.pypi.org/trusted-publishers/
