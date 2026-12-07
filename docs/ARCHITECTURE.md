# Architecture

## Current architecture — Version 1

Version 1 is a single-station proof of concept with two CLI scripts and a Streamlit app. This document describes the checked-in implementation and the proposed direction. The experimental blueprint is an external, untracked reference. The [decision log](DECISIONS.md) records the project's decisions and open questions.

```text
NOAA NDBC standard meteorological text
  -> ingestion CLI -> parsed CSV snapshot in data/raw/

Bundled synthetic CSV or one saved NOAA snapshot
  -> Streamlit source selection and UTC cleanup
  -> unit conversions and period fallback
  -> offshore-derived surf-face proxy
  -> flat EMA projection or height-only fallback
  -> Streamlit metrics and Matplotlib chart
```

| Component | Current responsibility |
| --- | --- |
| [NDBC ingestion](../src/ingest/ndbc_pull.py) | Fetches the requested station and parses its standard meteorological feed. Saves the parsed table as a timestamped CSV. The available local NOAA snapshots are for station 46086. |
| [Sample generator](../scripts/make_sample_data.py) | Generates 48 synthetic hourly observations. The app can use the bundled CSV directly. |
| [Features and forecast math](../src/features/build.py) | Converts units and uses dominant period, average period, and then gap fills to derive a heuristic proxy. Computes the EMA projection. |
| [Baseline entry point](../src/models/baseline.py) | Calls feature construction and the forecast routine. |
| [Streamlit app](../src/app/streamlit_app.py) | Selects an input file, drops invalid and duplicate timestamps, sorts rows, builds display values, and plots history and forecasts. Feature construction is called here and again through the baseline entry point. |

The app reads local files. Its current `time_utc` column is used for both observed and projected rows, distinguished by `is_forecast`. For acquired data, the filename timestamp records when the snapshot was written. The heuristic uses offshore wave height and period without local bathymetry or a calibrated surf-zone target. The repo currently has no checked-in regression suite, durable forecast log, or evaluation pipeline.

## Proposed architecture — Version 2

Add boundaries as they become useful. Keep the existing CLI and dashboard working through stabilization. The components below describe responsibilities and can initially live in a small Python package with local storage.

| Boundary | Responsibility |
| --- | --- |
| Ingestion | Source-specific retrieval and parsing, with timeouts and explicit errors. Preserve source product identity and retrieval metadata. Keep source payloads recoverable when needed for reprocessing. |
| Transformation | Normalize timestamps, units, direction conventions, missing values, and quality flags. Resolve duplicates and build causal features with documented sampling and gap policies. |
| Physics | Accept explicit site, water depth, wave, and direction inputs. Return a physical estimate with its method and validity limits. Keep numerical routines independent of network access and UI. |
| Forecasting | Produce issue-time predictions from shared features or physics outputs, starting with persistence and EMA. Emit a record for each target, location, model version, and lead time. |
| Evaluation | Join persisted predictions to compatible references, evaluate on chronological splits, and report sample coverage and skill by lead time. Separate modeled-reference comparisons from measurement-based verification. |
| Presentation | Render normalized data, estimates, and scores. Show source, age, units, target, and method. Keep scientific transformations in shared code. |

### Time and data contracts

| Timestamp | Meaning |
| --- | --- |
| `observation_time_utc` | When the measurement applies, according to the provider's sampling convention. |
| `retrieval_time_utc` | When the payload was acquired. A measurement timestamp alone does not establish when it became available. |
| `forecast_issue_time_utc` | When a forecast was issued, or the declared historical cutoff for a replay. A provider's model issue time should be retained when available. |
| `forecast_valid_time_utc` | The time the forecast predicts. Lead time is valid time minus issue time. |

All four timestamps are timezone-aware UTC. For historical data without known publication times, record any availability assumptions and distinguish reconstructed evaluation from live verification. Keep station or site identifiers, quantity, units, source and product metadata, and original direction conventions through normalization. Store issued forecasts durably with enough information to reconstruct the score, including reference identity and evaluation inputs. A short-lived cache may speed up the app.

### Wave quantities and reference roles

- **Offshore significant wave height** describes the offshore sea state at a specified offshore point. **Nearshore significant wave height** describes the sea state at a specified nearshore location and depth. Each has a location and a measurement or model method. [NOAA wave measurement definitions](https://www.ndbc.noaa.gov/faq/measdes.shtml)
- **Breaking-wave face height** needs a separate operational definition for the chosen Bolsa Chica beach segment and an observation protocol that can test it. Continue to label Version 1 output as a proxy.
- **CDIP MOP** estimates nearshore conditions. Use it as a modeled comparison or explicitly identified modeling target. Calibrating against MOP establishes agreement with that product. Independent surf-zone observations are needed to verify claims about actual breaking waves. [CDIP MOP documentation](https://cdip.ucsd.edu/documents/index/product_docs/mops/mop_intro.html)
