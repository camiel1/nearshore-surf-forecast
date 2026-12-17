# Read-only repository audit

> **Historical context.** This audit describes the Version 1 baseline at commit `a987ffa21d14f69d80e491397870de0529eeaf2d`. The file tree, test coverage, and Git status are snapshots from that audit.
> The [bug reproductions](#version-1-bug-reproductions) were added during I01-01.

The repository is a working prototype for turning offshore buoy observations into a surf-height proxy and displaying it in Streamlit. The data path is small enough to follow end to end, which makes it a good base for learning Python and time-series engineering. The biggest gaps for Bolsa Chica are a defined local forecast target, reliable observation timing, and a way to measure forecast skill. The current model repeats one smoothed value across the forecast horizon and has no site-specific inputs.

I inspected the source and saved data, ran parser and forecast checks in memory, and verified the live GitHub branch. I did not launch Streamlit or run the download and sample-generation commands, which write files. No files, commits, or remote refs were changed.

## 1. Directory structure

```text
nearshore-surf-forecast/
├── .git/                              Git metadata
├── .gitignore
├── .venv/                             Local, ignored Python environment
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                           Local, ignored parsed NOAA snapshots
│   │   ├── ndbc_46086_realtime_20250824T220205Z.csv
│   │   └── ndbc_46086_realtime_20250824T221341Z.csv
│   └── sample/
│       └── sample_ndbc_socal.csv        Tracked synthetic sample
├── scripts/
│   └── make_sample_data.py
├── src/
│   ├── __init__.py
│   ├── app/
│   │   ├── __init__.py
│   │   └── streamlit_app.py
│   ├── core/
│   │   └── __init__.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── build.py
│   ├── ingest/
│   │   ├── __init__.py
│   │   └── ndbc_pull.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── baseline.py
│   └── utils/
│       └── __init__.py
└── test/                              Empty local directory
```

The tree omits generated `__pycache__` directories. `.gitignore` also reserves `data/curated/`, which does not currently exist. [`.gitignore`](../.gitignore)

## 2. Python modules

| Module | Purpose |
|---|---|
| `src.ingest.ndbc_pull` | Downloads a station’s NOAA standard meteorological text file, parses it into a pandas DataFrame, and writes a timestamped CSV. Its command-line entry point accepts a station ID and an optional output directory. [Source](../src/ingest/ndbc_pull.py) |
| `src.features.build` | Converts wave and wind units, fills missing periods, computes the surf-height proxy, and implements the exponentially weighted moving average forecast. Feature engineering and forecasting currently share this module. [Source](../src/features/build.py) |
| `src.models.baseline` | Exposes `make_baseline_forecast()`. This small wrapper builds the proxy and calls the EMA forecast. The forecast algorithm itself lives in `features.build`. [Source](../src/models/baseline.py) |
| `src.app.streamlit_app` | Selects a saved CSV, normalizes timestamps, displays recent observations and metrics, and plots proxy history and projected values with Matplotlib. [Source](../src/app/streamlit_app.py) |
| `scripts/make_sample_data.py` | Generates 48 synthetic hourly rows for height, period, direction, and wind, then writes the sample CSV. A fixed random seed makes the generated values repeatable, while timestamps depend on when the script runs. [Source](../scripts/make_sample_data.py) |
| All seven `__init__.py` files | Empty package markers. `core` and `utils` are placeholders with no implementation. |

## 3. Ingestion and transformation workflow

1. **Download and parse.** The ingestion command makes one HTTP request with a 20-second timeout. The parser finds the whitespace-delimited header, skips comments and rows with the wrong field count, builds UTC timestamps, and converts measurements to numbers. NOAA’s `MM` markers become missing values. The download command saves the parsed table as a CSV. [Ingestion code](../src/ingest/ndbc_pull.py#L10) · [NOAA measurement format](https://www.ndbc.noaa.gov/faq/measdes.shtml)
2. **Select and normalize.** Streamlit reads either the synthetic sample or one matching CSV from `data/raw/`. It drops invalid and duplicate timestamps, sorts observations oldest first, and displays the most recent 12 rows. Opening the app does not trigger a fresh NOAA download. [App loading code](../src/app/streamlit_app.py#L19)
3. **Build the proxy.** The transform converts significant wave height (`WVHT`) from meters to feet and wind speed (`WSPD`) from meters per second to mph and knots. It uses dominant period (`DPD`) when available, falls back to average period (`APD`), then fills gaps forward and backward and clips periods to 3–22 seconds. A fixed formula multiplies offshore height by a period-dependent factor. Wave direction and wind do not affect that calculation. [Feature code](../src/features/build.py#L5)
4. **Project and display.** The EMA gives more weight to recent valid proxy values. The app takes the final smoothed value and repeats it at each hourly forecast timestamp. When the entire proxy is missing but wave height is available, it projects `1.2 × Hs_ft`. The horizon slider controls how many future timestamps appear. [Forecast code](../src/features/build.py#L59)

The important physical distinction is that **significant wave height describes the offshore sea state, while breaking-wave face height is a local surf-zone quantity**. The proxy gives you a baseline to evaluate once you have local observations and a precise definition of wave height. [NOAA wave measurement definitions](https://www.ndbc.noaa.gov/faq/measdes.shtml)

## 4. Data sources and buoy stations

| Source | Audit finding |
|---|---|
| NOAA NDBC `realtime2/{station}.txt` | The only external feed implemented. The CLI accepts a station ID. There is no configured station list or default station. NOAA provides a rolling real-time window, typically about 45 days. [NOAA real-time data guide](https://www.ndbc.noaa.gov/faq/rt_data_access.shtml) |
| **NDBC 46086, San Clemente Basin** | The only station represented in the local NOAA files. NOAA lists it at **32.504° N, 118.029° W**, offshore southeast of San Clemente Island. I verified that the public feed returned observations on the audit date. [Station information](https://www.ndbc.noaa.gov/station_realtime.php?station=46086) · [Live feed](https://www.ndbc.noaa.gov/data/realtime2/46086.txt) |
| Local NOAA snapshots | One saved CSV contains only a header. The other contains **6,597 rows** through **August 24, 2025 at 21:40 UTC**. Of those, **3,319** have wave height, **2,187** have dominant period, **3,317** have average period, and **zero** have tide. The most common row interval is 10 minutes. |
| Tracked sample CSV | **48 synthetic hourly rows** with wave height, dominant period, mean wave direction, and wind speed. Useful for a predictable demonstration, with no station identity or measured surf labels. [Sample CSV](../data/sample/sample_ndbc_socal.csv) |

The project has no integrations for historical NOAA archives, directional spectra, CDIP, tide predictions, bathymetry, or beach observations. CDIP appears in the app as a future idea. [App roadmap](../src/app/streamlit_app.py#L112)

## 5. Dependencies and environment

I verified that the local `.venv` runs **Python 3.11.5**. The project declares no supported Python version or locked dependency set. [Requirements](../requirements.txt) · [Setup instructions](../README.md#L5)

| Dependency | Declared minimum | Installed locally | Used for |
|---|---:|---:|---|
| pandas | 2.2.2 | 2.3.2 | Parsing, tables, timestamps, EMA |
| NumPy | 1.26.4 | 2.3.2 | Numeric transforms and synthetic data |
| Requests | 2.32.3 | 2.32.5 | NOAA HTTP requests |
| Matplotlib | 3.9.0 | 3.10.5 | History and forecast plots |
| Streamlit | 1.36.0 | 1.48.1 | Browser dashboard |

The documented launch assumes the repository root is the working directory because the app resolves data paths relative to it. Sample mode needs only the bundled CSV. Fresh NOAA ingestion requires outbound HTTPS and a writable output directory.

## 6. Bugs, technical debt, and architectural weaknesses

| Priority | Finding | Consequence |
|---|---|---|
| **High** | **Stale or empty input can be selected automatically.** The app chooses a raw CSV by filename without checking whether it has usable observations or how old they are. Sorting the whole filename also sorts by station ID before timestamp. | With the current files, Auto selects observations from August 2025. A later header-only file could suppress a usable snapshot. With multiple stations, an older file from another station can win. [File selection](../src/app/streamlit_app.py#L23) |
| **High** | **Forecasts can overlap observed timestamps or inherit the wrong start time.** The normal path starts from the last valid proxy. The fallback separately picks the latest timestamp and latest valid height. | I reproduced forecast timestamps that also appeared in the observation rows. I also reproduced an old height being projected from a newer timestamp in the fallback. The app needs separate concepts for observation time, forecast issue time, and forecast valid time. [Forecast logic](../src/features/build.py#L66) |
| **High** | **Time handling can inflate backtest results.** `bfill()` can give an early record a period that was only observed later. `ffill()` can carry a value across an arbitrarily long gap. EMA weights valid observations by row order, so six observations represent different spans of clock time in the hourly sample and buoy data. | A backtest must reproduce what was known at each forecast issue time. I reproduced the future-value fill with a four-row example. [Period and EMA code](../src/features/build.py#L18) |
| **High** | **Required and optional input columns are implicit.** The parser can accept feeds with some recognized weather columns while the downstream app expects wave height and wind-derived columns. | In memory, a missing `WVHT` column produced a forecast `KeyError`, and a missing `WSPD` column produced a `KeyError` in the app’s metric lookup. Invalid timestamps can also leave the parser with an empty result instead of a clear error. [Parser](../src/ingest/ndbc_pull.py#L24) · [Metric lookup](../src/app/streamlit_app.py#L78) |
| **High** | **A fresh install can break on pandas compatibility.** Both the forecast and sample generator use `freq="H"`. | The installed pandas 2.3.2 emitted a deprecation warning, and pandas 3.0 removed the uppercase alias. The current minimum-only dependency allows that incompatible version. [Forecast code](../src/features/build.py#L82) · [Sample generator](../scripts/make_sample_data.py#L8) · [pandas 3.0 release notes](https://pandas.pydata.org/pandas-docs/stable/whatsnew/v3.0.0.html) |
| **Medium** | **The interface obscures the source of some estimates.** `APD` and filled values are displayed as “Tp (dominant),” the height-only fallback is plotted as EMA, and each metric independently takes its latest valid value. | The displayed values can refer to different observation times and methods. A period source and timestamp would let a reader distinguish a measurement from an estimate. [Metrics and plot labels](../src/app/streamlit_app.py#L78) |
| **Medium** | **There is no durable observation contract or lineage.** `data/raw/` stores parsed snapshots without the original response, station metadata inside the table, or row-level quality information. Direct CSV writes can expose partial files to the app. | Overlapping downloads, corrected observations, and model runs are harder to reproduce. Keeping downloads recoverable and keying normalized observations by station and UTC observation time would support both backfills and evaluation. [Snapshot writer](../src/ingest/ndbc_pull.py#L102) |
| **Medium** | **The UI owns data preparation, and the model computes features twice.** Streamlit builds the proxy, then passes it to a wrapper that builds it again. Timestamp cleanup currently lives in the app, and the app edits `sys.path` while still resolving data from the current working directory. | A backtest or future API could process the same data differently from the dashboard. A shared preparation function and one forecast entry point would give both callers the same behavior. [App integration](../src/app/streamlit_app.py#L47) · [Model wrapper](../src/models/baseline.py#L5) |

A smaller usability issue is that the README’s quickstart regenerates and overwrites a tracked CSV even though the sample is already bundled. Running the generator also changes its timestamps, so following the quickstart can dirty an otherwise clean checkout. [README](../README.md#L5) · [Generator](../scripts/make_sample_data.py#L6)

## 7. Existing testing coverage

**There are no automated tests checked in.** The local `test/` directory is empty, `unittest` discovery ran zero tests, and I found no CI workflow or coverage configuration. The sample CSV is a useful fixture candidate, but nothing currently asserts its expected outputs.

During the audit, in-memory checks confirmed that the parser handles NOAA-style headers, `MM`, and a two-digit year with no minute column. The baseline produced six forecast rows at one constant value from both the synthetic sample and the nonempty buoy snapshot. The edge-case checks reproduced the timestamp, missing-column, and deprecation issues above. The Streamlit browser UI and the CSV-writing paths were outside the runtime checks.

## 8. Git branch and repository status

- **Branch:** `main`, tracking `origin/main`
- **Remote:** [camiel1/nearshore-surf-forecast](https://github.com/camiel1/nearshore-surf-forecast)
- **HEAD:** `a987ffa21d14f69d80e491397870de0529eeaf2d`
- **Working tree:** Clean, with no staged, unstaged, or untracked changes. The local virtual environment, raw snapshots, and Python caches are ignored.
- **Synchronization:** Zero commits ahead or behind local `origin/main`. A live, read-only `git ls-remote` confirmed that GitHub’s `main` points to the same commit.

## Version 1 bug reproductions

These examples were recorded for follow-up tickets. For the two-row forecast cases, use `time_utc` values of 00:00 and 01:00 UTC on January 1, 2025, and use a one-hour forecast horizon.

| Follow-up | Input and action | Current result |
| --- | --- | --- |
| [#3 · Hourly alias](https://github.com/camiel1/nearshore-surf-forecast/issues/3) | Call `make_baseline_forecast()` with the bundled sample on pandas 2.3.2. | The forecast emits a `FutureWarning` for `freq="H"`. The sample generator uses the same alias, which pandas 3.0 removed. [pandas release notes](https://pandas.pydata.org/pandas-docs/version/3.0/whatsnew/v3.0.0.html#removal-of-prior-version-deprecations) |
| [#4 · Invalid observation time](https://github.com/camiel1/nearshore-surf-forecast/issues/4) | Pass a `#YY MM DD hh WVHT` header followed by the row `25 13 01 00 1.0` to `parse_ndbc_realtime()`. | The parser returns an empty DataFrame after dropping the invalid timestamp. |
| [#4 · Missing columns](https://github.com/camiel1/nearshore-surf-forecast/issues/4) | Pass a frame containing only `time_utc` and `WSPD=5` to `make_baseline_forecast()`. For the dashboard case, use a sample-shaped CSV with the `WSPD` column removed. | The baseline raises `KeyError` for `surf_face_proxy_ft`. The dashboard metric lookup requires `wind_mph`, which is absent without `WSPD`. |
| [#5 · Saved-file selection](https://github.com/camiel1/nearshore-surf-forecast/issues/5) | For Auto mode, put a valid `ndbc_46086_realtime_20250102T000000Z.csv` and a header-only `ndbc_46086_realtime_20250103T000000Z.csv` under `data/raw/` in a scratch checkout. For the station case, use valid `ndbc_46086_realtime_20250101T000000Z.csv` and `ndbc_46025_realtime_20250102T000000Z.csv` files. | Source inspection shows that `find_latest_raw()` picks the lexically last filename in both cases. It selects the header-only file in the first case and the older station 46086 file in the second. A recent snapshot name can also select old observations because the selection does not inspect observation times. |
| [#6 · Period look-ahead](https://github.com/camiel1/nearshore-surf-forecast/issues/6) | Pass `WVHT=[1, 1]` and `DPD=[None, 12]` to `nearshore_surf_proxy()`. | The 00:00 row receives a 12 s period from 01:00. |
| [#6 · Forecast overlaps history](https://github.com/camiel1/nearshore-surf-forecast/issues/6) | Pass `WVHT=[1, None]` and `DPD=[12, 12]` to `make_baseline_forecast()`. | The forecast row is timestamped 01:00, which is already present in history. |
| [#6 · Height-only fallback timing](https://github.com/camiel1/nearshore-surf-forecast/issues/6) | Pass `WVHT=[1, None]` with both period columns omitted to `make_baseline_forecast()`. | The fallback uses the height from 00:00 and anchors the forecast to the 01:00 row, producing a forecast at 02:00. |
| [#8 · Period and fallback labels](https://github.com/camiel1/nearshore-surf-forecast/issues/8) | Use a sample-shaped CSV with `DPD` empty and populated `APD` for the period label. Leave both periods empty for the chart label. | Source inspection shows that the period metric labels the average period as dominant, and the chart labels the height-only fallback as EMA. |

## 9. Recommended next development steps

1. **Make the current baseline dependable.** Declare a supported Python version, record a reproducible dependency set, fix the hourly frequency alias, and add a small regression suite. Start with parsing a NOAA fixture, handling an empty or stale snapshot, choosing the correct snapshot across stations, and verifying forecast timestamps. This is a good exercise in separating pure functions, which are easy to test with small inputs, from file and network operations.
2. **Define the Bolsa Chica forecast target and input contract.** Pick a specific beach segment, the quantity to predict, its units, and the hours ahead you care about. Breaking-wave face height and nearshore significant wave height require different validation data. On the input side, keep station ID, observation time, and retrieval time. Define an hourly sampling rule and a maximum age for using carried-forward values.
3. **Build a walk-forward evaluation before adding model complexity.** At each historical issue time, compute a forecast from the data available then. Compare the current EMA with simple persistence, which carries the last valid value forward. Report mean absolute error and bias by lead time. Buoy observations can validate buoy-height forecasts. To evaluate beach-height forecasts, use independently collected beach measurements or a clearly defined local observation protocol.
4. **Map and compare the candidate inputs before choosing a buoy.** Start with station `46086` and assess alternatives such as CDIP San Pedro (`092` / `46222`) and Dana Point (`096` / `46223`) using overlapping coverage, direction, and exposure. Add a map of bathymetry, buoy positions, shoreline orientation, and the chosen beach segment. Evaluate NOAA Los Angeles tide station `9410660` as a candidate, checking its suitability and vertical datum. This makes the station and tide choices inspectable. [CDIP San Pedro](https://cdip.ucsd.edu/a/stations/092p1/displacement/) · [NDBC Dana Point](https://www.ndbc.noaa.gov/station_page.php/?station=46223) · [NOAA Los Angeles tide station](https://www.co-ops.nos.noaa.gov/stationhome.html?id=9410660) · [NOAA Southern California bathymetry](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ngdc.mgg.dem%3A4970)
5. **Add physical modeling in stages, then evaluate whether ML improves it.** Start with an interpretable transformation using swell direction, period, tide, and local depth. Consider SWAN once you have suitable bathymetry, offshore boundary inputs, and observations for validation. SWAN can represent shoaling, refraction, and depth-induced breaking. With enough local labels, test whether a small statistical model can correct systematic errors on time periods held out from training. [SWAN scientific documentation](https://swanmodel.sourceforge.io/online_doc/swantech/swantech.html)
