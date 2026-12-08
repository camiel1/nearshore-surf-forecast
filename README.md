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

## Project documentation

- [Project working guidelines](AGENTS.md)
- [Public GitHub Project](https://github.com/users/camiel1/projects/1)
- [Project management guide](docs/PROJECT_MANAGEMENT.md)
- [Version 2 roadmap](PROJECT_ROADMAP.md)
- [Current and proposed architecture](docs/ARCHITECTURE.md)
- [Architectural decision log](docs/DECISIONS.md)
- [Proposed Epic 01 backlog](docs/EPIC_01_BACKLOG.md)
