# Architectural decision log

**Adopted** decisions guide current work. **Proposed** decisions describe a direction to test before implementation. Revisit a decision when new data, measurements, or operational needs change its rationale.

## D01. Stabilize the proof of concept first — Adopted

- **Decision.** Keep the existing NDBC CLI and Streamlit app as the working baseline. Write regression tests before major refactoring. Treat the experimental blueprint as an external, untracked reference. Any future published copy requires explicit authorization and a review to remove sensitive and work-derived material that is outside that authorization.
- **Rationale.** A tested baseline helps distinguish an intentional improvement from an accidental change. The experimental blueprint is optional background. The published project documentation must stand on its own.
- **Assumptions.** The bundled sample gives a reproducible offline starting point. The current app's edge cases need fixes even while its main workflows are preserved.
- **Setup.** D08 records the supported Python series and dependency policy.

## D02. Separate responsibilities within a small Python application — Adopted

- **Decision.** Give ingestion, transformation, physics, forecasting, evaluation, and presentation distinct responsibilities. Share tested data preparation between the app and future evaluation tools.
- **Rationale.** A numerical routine that accepts data directly can be tested without invoking a dashboard or network. The evaluation pipeline can then exercise the same calculation that users see.
- **Assumptions.** A small Python package and local storage can support early work.
- **Open.** Choose the package layout when a tested second caller gives enough evidence. Revisit execution and storage boundaries if actual data volume or concurrency warrants it.

## D03. Use point-in-time data contracts — Adopted

- **Decision.** Track timezone-aware UTC observation, retrieval, forecast issue, and forecast valid times separately. Require causal inputs and chronological evaluation. Track provenance when periods are substituted or carried forward.
- **Rationale.** A wave period measured at 11:00 cannot fill an input for a 10:00 forecast. An observation that arrived late also cannot inform an earlier forecast even if its measurement time precedes the issue time.
- **Assumptions.** Source timestamps have product-specific meaning. Some historical archives may lack original publication or retrieval records.
- **Open.** Define freshness windows, resampling rules, revision and duplicate policies, and how to disclose estimated historical availability. Begin with explicit defaults that a fixture can exercise in Epic 01 and refine them with source evidence in Epic 02.

## D04. Specify the wave quantity and reference independently — Adopted

- **Decision.** Keep offshore Hs, nearshore Hs, and breaking-wave face height separate. Label the Version 1 heuristic as a proxy. Treat CDIP MOP as a modeled nearshore reference, including when it supplies a training target. Record whether references share data or models with the forecast being evaluated.
- **Rationale.** Agreement with a product that estimates nearshore Hs establishes performance against that product. A beach-facing claim requires a reference with the corresponding measured quantity, location, and time.
- **Assumptions.** Independent breaking-wave records may be limited. Camera-based estimates need a repeatable protocol and a way to describe their uncertainty.
- **Open.** Select the beach segment, define the face-height statistic and sampling interval, and identify usable local observations in Epics 02–04. Verify candidate station and transect IDs, coordinates, depths, products, orientation, directional conventions, and availability before use, including for candidates suggested by the external experimental blueprint. [NOAA measurement definitions](https://www.ndbc.noaa.gov/faq/measdes.shtml) · [CDIP MOP documentation](https://cdip.ucsd.edu/MOP_v1.1/)

## D05. Persist forecast verification independently of caches — Adopted

- **Decision.** Retain issued forecast records and reference provenance in durable storage so that a score can be rebuilt after a cache clear or restart.
- **Rationale.** Re-running a model can produce a different result after its input or version changes. A forecast issued at a particular time is the record to verify.
- **Assumptions.** Early record volumes should fit simple local storage. Records need identifiers for site, target, method and version, issue and valid times, and input provenance.
- **Open.** Choose a format, uniqueness and retry policy, backup and retention approach, and strategy for reference revisions in Epic 03. Compare options such as SQLite and structured files against access and concurrency needs.

## D06. Establish baselines before adding complexity — Proposed

- **Decision.** Compare persistence and EMA first. Add an interpretable local physics model once its inputs are verified. Evaluate ML or a spatial model when suitable data and scores justify the added complexity.
- **Rationale.** A common set of held-out cases helps show whether another model improves on a simple forecast and where its extra requirements pay off.
- **Assumptions.** Offshore baselines can be evaluated before independent beach labels become available. Skill for each quantity will depend on the locations, lead times, and dates evaluated.
- **Open.** Select success thresholds and minimum sample coverage, decide which physical parameters can be estimated from available data, and determine what evidence warrants a gridded model.

## D07. Propose pytest for Epic 01

- **Status.** Adopted for the offline regression suite in I01-01 and used by GitHub Actions in I01-02.
- **Decision.** Start with `pytest` as a development-only dependency. Use the same offline test command locally and in GitHub Actions.
- **Tradeoffs.** Python's standard-library `unittest` needs no additional installation and provides discovery, setup and teardown, and `subTest` for repeated cases. Pytest adds a dependency to maintain and fixture conventions to learn. Its plain assertions, reusable fixtures, and parametrized tests make it easier to run a single parser across several source formats or the same wave calculation across depths and periods while reporting which case failed. [Python unittest documentation](https://docs.python.org/3/library/unittest.html) · [pytest fixtures](https://docs.pytest.org/en/stable/how-to/fixtures.html) · [pytest parametrization](https://docs.pytest.org/en/stable/example/parametrize.html)
- **Assumptions.** Small local fixtures cover the initial NOAA parser and Version 1 baseline. Future numerical tests can use NumPy and pandas comparison helpers with explicit tolerances where appropriate. No pytest plugins are needed for the initial suite.
- **Implementation.** Declare pytest in `requirements-dev.txt` and run the suite with `python -m pytest -q` from the repository root.

## D08. Use Python 3.11 and bounded pip requirements

- **Decision.** Support CPython 3.11.x for Version 1. Install the app from `requirements.txt` and add `requirements-dev.txt` for testing. CI uses Python 3.11 on GitHub-hosted Ubuntu and runs the same pytest command as local development after installation.
- **Rationale.** Bounds let pip choose newer versions within the supported dependency ranges without adding a package manager. Direct pins fix the listed packages while allowing their dependencies to vary. A lockfile would record the full resolved environment and introduce a lock update process. The current setup supports repeatable installation and test execution with some variation in resolved versions. [pip repeatable installs](https://pip.pypa.io/en/stable/topics/repeatable-installs/)
- **Compatibility.** Use `freq="h"` for both hourly date ranges and stay on pandas 2.x while Version 1 is stabilized. Qualify the broader pandas 3 changes separately. Review the Python baseline before 3.11 reaches end of support in October 2027. [pandas 3.0 release notes](https://pandas.pydata.org/docs/whatsnew/v3.0.0.html) · [CPython version lifecycle](https://devguide.python.org/versions/)
- **Verified environment.** A clean Windows install on CPython 3.11.5 resolved pandas 2.3.3, NumPy 2.4.6, Requests 2.34.2, Matplotlib 3.11.2, Streamlit 1.68.0, and pytest 9.2.0. `python -m pip check` and the five offline regression tests passed.
