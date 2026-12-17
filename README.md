# nearshore-surf-forecast

MVP Streamlit app that ingests NOAA NDBC buoy data, computes a simple near-shore **surf face proxy (ft)**, and shows a short-term **EMA forecast**.

## Quickstart
```bash
# create env
python -m venv .venv
# win
.venv\Scripts\Activate.ps1
# mac/linux
# source .venv/bin/activate

pip install -r requirements.txt
python scripts/make_sample_data.py
streamlit run src/app/streamlit_app.py
```

## Offline regression tests

From the repository root, install the application and development dependencies in your virtual environment. Use pandas 2.x for Version 1 verification until the hourly frequency alias is updated in [Issue #3](https://github.com/camiel1/nearshore-surf-forecast/issues/3).

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt "pandas<3"
```

Run the suite after installation. It reads local NDBC text fixtures and the bundled sample CSV and works without network access.

```bash
python -m pytest -q
```

See the [Version 1 bug reproductions](docs/REPOSITORY_AUDIT.md#version-1-bug-reproductions) for cases tracked by follow-up issues.

## Project documentation

- [Project working guidelines](AGENTS.md)
- [Public GitHub Project](https://github.com/users/camiel1/projects/1)
- [Project management guide](docs/PROJECT_MANAGEMENT.md)
- [Version 2 roadmap](PROJECT_ROADMAP.md)
- [Current and proposed architecture](docs/ARCHITECTURE.md)
- [Architectural decision log](docs/DECISIONS.md)
- [Proposed Epic 01 backlog](docs/EPIC_01_BACKLOG.md)
