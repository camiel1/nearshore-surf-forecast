# nearshore-surf-forecast

MVP Streamlit app that ingests NOAA NDBC buoy data, computes a simple near-shore **surf face proxy (ft)**, and shows a short-term **EMA forecast**.

## Quickstart

Use CPython **3.11.x** and run the commands from the repository root. Check `python --version` before creating the virtual environment. Use the path to your Python 3.11 executable if `python` points to another version or to the Windows Store alias.

```sh
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. If activation is unavailable, replace `python` in the remaining commands with `.\.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on macOS or Linux.

```sh
python -m pip install -r requirements.txt
python -m streamlit run src/app/streamlit_app.py
```

Choose **Sample only** under **Data source** to view the bundled `data/sample/sample_ndbc_socal.csv`. The app reads this CSV from disk. Installing packages may require internet access.

## Regenerate the sample intentionally

Run this from the repository root to overwrite the bundled CSV with 48 synthetic hourly observations ending at the current UTC time.

```sh
python scripts/make_sample_data.py
```

## Offline regression tests

From the repository root, install the runtime and development dependencies into the same virtual environment. See the [dependency policy](docs/DECISIONS.md#d08-use-python-311-and-bounded-pip-requirements) for the tested versions and rationale.

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
```

Run the suite after installation. It uses local NDBC text fixtures, the bundled CSV, and a temporary directory for the sample generator. Test execution works without internet access, credentials, or repository secrets.

```bash
python -m pytest -q
```

GitHub Actions runs the same command on pull requests and pushes to `main`. Open **Offline regression tests** in the PR checks or the **Actions** tab for failure details.

See the [Version 1 bug reproductions](docs/REPOSITORY_AUDIT.md#version-1-bug-reproductions) for cases tracked by follow-up issues.

## Project documentation

- [Project working guidelines](AGENTS.md)
- [Public GitHub Project](https://github.com/users/camiel1/projects/1)
- [Project management guide](docs/PROJECT_MANAGEMENT.md)
- [Version 2 roadmap](PROJECT_ROADMAP.md)
- [Current and proposed architecture](docs/ARCHITECTURE.md)
- [Architectural decision log](docs/DECISIONS.md)
- [Proposed Epic 01 backlog](docs/EPIC_01_BACKLOG.md)
