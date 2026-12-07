# Architectural decision log

**Adopted** decisions guide current work. **Proposed** decisions describe a direction to test before implementation. Revisit a decision when new data, measurements, or operational needs change its rationale.

## D01. Stabilize the proof of concept first — Adopted

- **Decision.** Keep the existing NDBC CLI and Streamlit app as the working baseline. Write regression tests before major refactoring. Use `docs/BLUEPRINT.md` as a record of experiments and possible techniques.
- **Rationale.** A tested baseline helps distinguish an intentional improvement from an accidental change. The blueprint describes a separate implementation with modules and tests that are absent from this checkout.
- **Assumptions.** The bundled sample gives a reproducible offline starting point. The current app's edge cases need fixes even while its main workflows are preserved.
- **Open.** Choose an initial supported Python range and a dependency constraints strategy in Epic 01. The blueprint's Python version, package layout, tools, and corporate TLS workaround are experimental context.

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
- **Open.** Select the beach segment, define the face-height statistic and sampling interval, and identify usable local observations in Epics 02–04. Verify the blueprint's candidate station and transect IDs, coordinates, depths, products, orientation, directional conventions, and availability before use. [NOAA measurement definitions](https://www.ndbc.noaa.gov/faq/measdes.shtml) · [CDIP MOP documentation](https://cdip.ucsd.edu/MOP_v1.1/)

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
