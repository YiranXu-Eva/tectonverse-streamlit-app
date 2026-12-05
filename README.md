# TectonVerse

TectonVerse is an AI-native geological data processing and scientific visualization framework.

## Goal

TectonVerse aims to build a unified workflow:

Geoscience Data
→ TectonData
→ TectonProcess
→ TectonVisual
→ Publication-ready Scientific Figures

## Core Modules

### TectonData

Unified reading and management of geological data.

Supported formats in v0.1:

- NetCDF
- HDF5
- CSV
- VTK

### TectonProcess

Data selection, slicing, interpolation, coordinate processing and scientific preprocessing.

### TectonVisual

Scientific visualization with publication-oriented styles.

Initial rendering backend:

- PyGMT

Future backends:

- PyVista
- Matplotlib

## AI Interface

Natural language requests will be converted into a structured TaskSpec.

Natural Language
→ TaskSpec
→ TectonData
→ TectonProcess
→ TectonVisual

## Current Development Stage

### v0.1

Current focus:

- Define TectonData
- Define TaskSpec
- Implement NetCDF reader
- Implement CSV reader
- Implement HDF5 reader
- Implement VTK reader
- Implement data summary

## Status

TectonVerse is currently under active development.

## Streamlit scientific workflow assistant

The default reviewer-facing examples are five bundled real-data excerpts:
three NOAA sea-surface temperature fields and two EarthScope seismic velocity
fields. The temperature and seismic groups are separate in the app. Each
example preselects its variable, depth, and scientific focus, and links to its
source. See [`sample_data/real_examples/README.md`](sample_data/real_examples/README.md)
for provenance. The older synthetic benchmark data remain available for
internal tests and are not shown in the default demo picker.

For the internal palette benchmark and evaluation workflow, see
[`docs/palette_benchmark_progress_2026-11-21.md`](docs/palette_benchmark_progress_2026-11-21.md).

The interface in `app.py` is a structured geoscience analysis workspace rather
than a chat-only demo. It reuses the existing planner and plotting backend and
adds deterministic dataset inspection, quality checks, robust statistical
extreme detection, three candidate figures, rule-based comparison, educational
explanation, and a reproducible recommendation.

The workflow is:

```text
Understand → Inspect → Analyze → Diagnose → Plan → Visualize
→ Explain → Compare → Recommend → Teach
```

Install GMT and the optional app dependencies on macOS:

```bash
brew install gmt
python -m pip install -e ".[app]"
```

Set the API key and start the app from the project root:

```bash
export OPENAI_API_KEY="your-api-key"
python -m streamlit run app.py
```

Example request:

```text
Map sea-surface temperature anomaly east of Japan and emphasize the coherent warm region.
```

To test the two data paths:

1. Leave the uploader empty and generate a figure with the sample request.
2. Upload a NetCDF file containing a depth, latitude, and longitude grid, then
   request a variable and depth available in that file.

Common coordinate aliases are supported: `depth/depth_km/z`,
`latitude/lat/y`, and `longitude/lon/x`. Version 1 supports map tasks only.

For sequential fields, the first comparison set maps `cns_warm`, `cns_cool`,
and `batlow` to GMT's `lajolla`, `oslo`, and `batlow` palettes. Diverging fields
map `cns_blue_red`, `cns_cool_warm`, and `vik` to `polar`, `roma`, and `vik`.
Each candidate gets its own CPT and PNG under `outputs/streamlit/`.
The map colorbar is rendered below the geographic panel. Candidate figures use
a gentle display-only two-pass 3×3 smoothing plus B-spline interpolation so
isolated test extremes blend into the continuous field; all statistics and
outlier detection still use the unchanged source values. The sidebar keeps up
to eight completed requests for the current Streamlit session.

### Analysis modules

- `analysis/data_quality.py`: NaN, Inf, missing-value metadata, constant-field,
  and coordinate checks.
- `analysis/outlier_detector.py`: MAD-based modified z-score detection with an
  IQR fallback. Finite extremes are retained and shown through the continuous
  color scale, never auto-deleted or boxed with geometric outlines.
- `ai/analysis_narrator.py`: constrained LLM explanation grounded in computed
  JSON, with a deterministic template fallback. It presents testable geological
  cause hypotheses and the independent evidence needed to distinguish them;
  simulated fields are treated as plausible geological scenarios rather than
  dismissed as meaningless.
- `workflows/visualization_workflow.py`: reusable end-to-end workflow result.
- `workflows/map_candidates.py`: actual CPT generation, palette metadata,
  comparison inputs, and independent candidate PNGs.

`sample_data/sample_with_outliers.nc` is a regional thermal-anomaly scenario
with designed high/low structures and two NaN values. Regenerate it with:

```bash
python sample_data/create_sample_with_outliers.py
```
