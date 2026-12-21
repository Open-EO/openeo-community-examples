# THOR patch embeddings from openEO-loaded Sentinel-1/2/3

Computes [THOR](https://github.com/FM4CS/THOR) (Norwegian Computing Center + UiT + ESA
Φ-lab's compute-adaptive foundation model for Earth Observation) patch embeddings for a
custom AOI and time period directly from openEO. THOR unifies Sentinel-1 (SAR),
Sentinel-2 (MSI) and Sentinel-3 (OLCI/SLSTR) in a single FlexiViT backbone with
per-band-group patch embeddings and 2D ALiBi position encoding. This example uses **all
three Sentinel**: Sentinel-2 L2A + Sentinel-1 GRD at 10 m GSD, plus Sentinel-3 OLCI (21
reflectance bands, 240 m) and SLSTR (6 reflectance + 3 brightness-temperature bands,
480/960 m). The model uses a lighter ~9.6 km ground cover than THOR's own reference
configuration, to keep the per-tile compute cost manageable.

The THOR encoder runs as an **ONNX model** through openEO's native `predict_onnx`
process, with an MLM STAC description. A compatible backend can load the ONNX model
without a custom inference UDF. The prepared models for this example are hosted, so the
notebook only passes their URL to the backend.

The output is a task-agnostic embedding cube (768 bands for `thor_v1_base`) on THOR's
token grid, which can be materialised to NetCDF and reused for land-cover
classification, change detection, similarity search, etc. THOR does not make one
embedding per pixel: it cuts the tile into small squares (patches) and makes one
embedding per patch. A patch and its embedding are called a **token**. By default a
9.6 km tile gives 30 × 30 tokens of 320 m, each with 768 numbers.

### Why ONNX?

- A prepared ONNX model and its STAC description are reusable and easier to ship.
- `predict_onnx` lets a compatible backend manage inference without shipping a Python
  inference UDF with each job.
- **The trade-off we accept:** THOR's headline "compute-adaptive resolution" feature
  (choosing `ground_cover`/`patch_sizes` at will) becomes a *design-time* choice baked
  into the exported graph rather than a runtime parameter. See
  [Caveats](#caveats).

The [THOR paper](https://arxiv.org/abs/2601.16011) describes the model's multi-sensor
training and flexible patching. Here, openEO prepares before/after observations and
runs THOR to explore change around La Palma's 2021 eruption. [Kelko and Gil
(2026)](https://doi.org/10.3390/rs18183115) study the same eruption using complementary
optical and radar observations, with different methods.

## Requirements

- An openEO backend with `SENTINEL2_L2A`, `SENTINEL1_GRD`, `SENTINEL3_OLCI_L1B` and
  `SENTINEL3_SLSTR` collections and the `predict_onnx`, `sar_backscatter` and
  `resample_cube_spatial` processes (the notebook checks for these at startup; this example targets the
  [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/) openEO endpoint).
  **Verify the Sentinel-3 band names exposed by your backend** (e.g. via
  `connection.describe_collection("SENTINEL3_OLCI_L1B")`): CDSE exposes plain
  `B01`..`B21` (OLCI) and `S1`..`S9` (SLSTR), which is what the notebook uses.
- Install the notebook dependencies in the notebook's Python environment:

  ```python
  %pip install openeo numpy xarray netCDF4 matplotlib geopandas shapely requests scikit-learn
  ```

  The notebook uses the hosted prepared model, so it needs no ONNX packages. The La Palma
  example runs two THOR batch jobs and one light UDF job.

## Architecture

The diagram below details the input and model path. It runs once for each period;
the notebook downloads both the composites and embeddings for comparison with the
EMS outline.

<!-- mermaid-checked: no \n, no em-dash/en-dash, no {} in labels, subgraphs are id["label"], arrows are -->|"label"|, all subgraphs closed by end, ids unique -->
```mermaid
flowchart LR
    subgraph Sources2["Sentinel collections"]
        S12["Sentinel-1 GRD"]
        S22["Sentinel-2 L2A"]
        S32["Sentinel-3 OLCI and SLSTR"]
    end
    subgraph Prep2["openEO preprocessing"]
        Radar2["Sigma0, median and dB"]
        Optical2["Cloud mask, median and reflectance"]
        S3prep2["Temporal median"]
        Merge2["Align grids and merge bands"]
    end
    subgraph Inference2["openEO inference"]
        Model2["Prepared THOR ONNX and STAC"]
        Predict2["predict_onnx"]
        Output2["Composite and token embeddings"]
    end
    S12 --> Radar2 --> Merge2
    S22 --> Optical2 --> Merge2
    S32 --> S3prep2 --> Merge2
    Merge2 --> Predict2
    Model2 --> Predict2
    Merge2 --> Output2
    Predict2 --> Output2
```

The model receives these 36 bands, in this order:

| Collection | Bands | Input to THOR |
|---|---|---|
| Sentinel-1 GRD | VV, VH | Sigma0 backscatter in dB |
| Sentinel-2 L2A | B02, B03, B04, B08 | Reflectance |
| Sentinel-3 OLCI | B01–B21 | Reflectance |
| Sentinel-3 SLSTR | S1–S6 | Reflectance |
| Sentinel-3 SLSTR | S7–S9 | Brightness temperature |

Sentinel-2 SCL is used for cloud masking, but is not a model input band.

All bands are resampled to one common grid (`GRID`, 10 m by default) before merging,
because `predict_onnx` takes a single input tensor. Inside the model, each sensor group
is resized to its own native resolution and patch-embedded separately, and the per-group
token grids are then merged. The common grid therefore only needs to be fine enough not
to lose Sentinel-1/2 detail. Going finer than 10 m adds nothing.

### Ground cover

The tile size is the `ground_cover` the model is exported for: `GROUND_COVER` in the
notebook, 9600 m (9.6 km) by default. It must divide evenly by every sensor's native
pixel size, so each sensor gets whole pixels and whole patches. In practice it must be a
multiple of 960 m. For 9.6 km:

| Sensor | Pixel size | Pixels in 9.6 km |
|---|---|---|
| Sentinel-1/2 | 10 m | 960 |
| OLCI | 240 m | 40 |
| SLSTR reflectance | 480 m | 20 |
| SLSTR brightness temperature | 960 m | 10 |

THOR's own multi-sensor example uses 26.88 km, which is much heavier. Changing
`GROUND_COVER` changes the area of the tile, so the notebook derives `EXTENT` from it.

### Patch sizes

Each sensor group is cut into patches of its `PATCH_SIZES` entry, and each patch becomes one
token. Each patch size must divide its group's pixel count. Two configurations are
hosted for a 9.6 km tile:

| Patch sizes (S1, S2, OLCI, SLSTR refl, SLSTR BT) | S1/S2 grid | S3 grids (OLCI, refl, BT) | S1/S2 token size |
|---|---|---|---|
| 32, 32, 8, 4, 2 (default) | 30 × 30 | 5 × 5, 5 × 5, 5 × 5 | 320 m |
| 16, 16, 4, 2, 2 | 60 × 60 | 10 × 10, 10 × 10, 5 × 5 | 160 m |

For example, the default S1/S2 patch covers 32 × 10 m = 320 m per side, and an OLCI patch
covers 8 × 240 m = 1920 m. The per-group grids are merged onto the finer S1/S2 grid.
The 240/480/960 m values are THOR's working-grid spacings, not the nominal native
300/500/1000 m Sentinel-3 resolutions. Smaller patches mean more tokens and can
increase memory substantially. Self-attention compares tokens with one another, so
the number of attention pairs grows quadratically with token count. Actual memory use
also depends on the implementation, backend, hardware, parallelism and scene; neither
configuration is necessarily optimal. On CDSE, the default configuration peaked at 5.1 to
5.6 GB per executor with 3 GB JVM memory and 5 GB `executor-memoryOverhead`. For
`16,16,4,2,2`, start from about 24 GB overhead.

THOR's 26.88 km reference configuration (`32,32,16,8,4`) produces an 84 × 84 S1/S2
grid rather than 30 × 30. It has not been tested with `predict_onnx` in this example.
Compare configurations on the same scenes and backend, measuring job success, peak
memory, runtime and usefulness of the resulting token resolution before selecting one.

## Workflow

Run [`thor-embedding.ipynb`](./thor-embedding.ipynb) from this directory. Its
`THOR_MODEL`, `GROUND_COVER`, `PATCH_SIZES` and `GRID` settings must match a hosted
model. Prepared models for `thor_v1_base`, 9600 m and `GRID = 10` with patch sizes
32,32,8,4,2 (default) or 16,16,4,2,2 are hosted at
`https://s3.waw3-1.cloudferro.com/project_dependencies/thor_embedding/`: each is an
`.onnx` file with a fixed input shape and a matching MLM STAC description.

1. **Run the notebook**: it builds composites before and after the 2021 La Palma
   eruption and calls `predict_onnx` in two batch jobs with the hosted model.

2. **Explore the change**: cosine distances between the embeddings of both periods
   are used to map unusually changed tokens. A colour map of the change vectors, with
   the change shared by the whole tile removed, then shows which tokens changed in a
   similar way. Compare the map with the Copernicus Emergency Management
   Service lava outline (EMSR546), then summarise candidate change areas and save them
   as GeoJSON for follow-up processing, e.g. with `aggregate_spatial`.
   The threshold is illustrative: the areas are not a complete lava delineation, and
   this single example is not a benchmark against raw Sentinel data.
   The notebook computes the change and robust threshold locally.

3. **Predict lava-covered fraction**: train a ridge regression on embedding differences
   and EMS-derived token fractions. A token can contain both
   lava and other surfaces. [Li et al. (2015)](https://doi.org/10.1016/j.jag.2015.03.015)
   study mixed lava and vegetation fractions using a different spectral-unmixing method.
   The notebook applies the regression as a UDF in an additional openEO job. That job
   loads the stored embeddings of the two earlier jobs with `load_stac_from_job`, so
   THOR does not run again. The eastern holdout uses the same EMS outline as training
   and is not an independent reference.

The `predict_onnx` requirements (one backend tile on the AOI, fixed shapes, enough
native memory, a grid that matches the model) are explained in the notebook, next to
the code that handles them.

The output is the token grid as is: `GROUND_COVER / 10 / PATCH_SIZES["S2L2A"]` tokens per
side (30 × 30 tokens of 320 m by default).

## Files

- `thor-embedding.ipynb`: load S2 L2A + S1 GRD + S3 OLCI/SLSTR, run `predict_onnx`
  for two periods, and explore change on La Palma against the Copernicus EMS lava
  outline.
- `udf_lava_fraction.py`: applies the fitted regression to paired embeddings.

## Caveats

- **THOR expects specific physical units per sensor**: this example converts
  Sentinel-2 L2A DN to reflectance and Sentinel-1 GRD linear sigma0 to dB. The
  [THOR paper](https://arxiv.org/abs/2601.16011) describes sigma0 preprocessing,
  and its [published S1 normalization means](https://github.com/FM4CS/thor_terratorch_ext/blob/main/thor_terratorch_ext/models/backbones/thor_vit.py)
  are negative and consistent with dB. Verify the input units on your backend to avoid
  converting data that is already in dB. In the GeoPySpark Orfeo implementation,
  [dB conversion is optional](https://github.com/Open-EO/openeo-geopyspark-driver/blob/master/openeogeotrellis/collections/s1backscatter_orfeo.py).
  Sigma0-ellipsoid is not radiometrically terrain-flattened. A switch to
  gamma0-terrain would change the inputs and has not been validated against THOR's
  pretraining data. The example uses Sentinel-3 OLCI and SLSTR reflectance and SLSTR
  brightness temperatures. Sentinel-3 values are passed through as supplied by CDSE.
  Verify the band units for your backend and convert radiance to reflectance where
  necessary. Incorrect units make the baked-in standardization unreliable.
- **THOR is single-timestep** in this example: all bands are reduced to a temporal
  median before encoding. Other compositing methods would need their own validation.
- **THOR's compute-adaptive resolution is a per-export choice, not a runtime one.** The
  default uses a ~9.6 km ground cover with per-modality patch sizes (`S1GRD`/`S2L2A`
  32 px, `S3OLCI` 8 px, `S3SLSTR_REFL` 4 px, `S3SLSTR_BT` 2 px), chosen over THOR's own
  reference config (26 880 m ground cover, patch sizes 32, 32, 16, 8, 4) for manageable
  compute cost. A single `.onnx` file cannot switch resolution at inference: a different
  `GROUND_COVER`/`PATCH_SIZES` in the notebook means a new export. 
- **Compute cost:** A 960 × 960 px, 36-channel float32 tile is roughly
  130 MB of input, and model inference needs additional native memory. This example is sized
  to be *one single tile*, not something to run over a large area unmodified. Scaling
  requires tiles whose pixel shape and ground coverage match the exported model, with
  careful grid alignment and handling of partial or missing data at the edges.
