# THOR patch embeddings from openEO-loaded Sentinel-1/2/3

Computes [THOR](https://github.com/FM4CS/THOR) (Norwegian Computing Center + UiT + ESA
Φ-lab's compute-adaptive foundation model for Earth Observation) patch embeddings for a
custom AOI and time period directly from openEO. THOR unifies Sentinel-1 (SAR),
Sentinel-2 (MSI) and Sentinel-3 (OLCI/SLSTR) in a single FlexiViT backbone with
per-band-group patch embeddings and 2D ALiBi position encoding; this example uses **all
three**: Sentinel-2 L2A + Sentinel-1 GRD at 10 m GSD, plus Sentinel-3 OLCI (21
reflectance bands, 240 m) and SLSTR (6 reflectance + 3 brightness-temperature bands,
480/960 m). The model uses a lighter ~9.6 km ground cover than THOR's own reference
configuration, to keep the per-tile compute cost manageable.

The THOR encoder runs as an **ONNX model** through openEO's native `predict_onnx`
process: the backend needs no PyTorch, TerraTorch or `thor_terratorch_ext`, and no
custom code. The model file is uploaded as a temporary artifact and described by a small
MLM STAC file.

The output is a task-agnostic embedding cube (768 bands for `thor_v1_base`) on THOR's
token grid, which can be materialised to NetCDF and reused for land-cover
classification, change detection, similarity search, etc. THOR does not make one
embedding per pixel: it cuts the tile into small squares (patches) and makes one
embedding per patch. A patch and its embedding are called a **token**. By default a
9.6 km tile gives 30 × 30 tokens of 320 m, each with 768 numbers.

### Why ONNX instead of vendored PyTorch?

- **THOR isn't a self-contained model file.** It is only buildable through two separate
  git repositories (`FM4CS/THOR` + `FM4CS/thor_terratorch_ext`) plus `terratorch` plus
  `torch`. Shipping one traced ONNX graph is far simpler than reproducing FlexiViT, 2D
  ALiBi position encoding and the multi-modality patch-embedding/merge logic on a backend.
- **The backend stays minimal.** `predict_onnx` runs the model with the backend's own
  ONNX Runtime, so nothing else has to be installed or shipped.
- **The trade-off we accept:** THOR's headline "compute-adaptive resolution" feature
  (choosing `ground_cover`/`patch_sizes` at will) becomes a *design-time* choice baked
  into the exported graph rather than a runtime parameter — see
  [Caveats](#caveats).

## Requirements

- An openEO backend with `SENTINEL2_L2A`, `SENTINEL1_GRD`, `SENTINEL3_OLCI_L1B` and
  `SENTINEL3_SLSTR` collections and the `predict_onnx` process (this example targets the
  [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/) openEO endpoint).
  **Verify the Sentinel-3 band names exposed by your backend** (e.g. via
  `connection.describe_collection("SENTINEL3_OLCI_L1B")`): CDSE exposes plain
  `B01`..`B21` (OLCI) and `S1`..`S9` (SLSTR), which is what the notebook uses.
- Python packages: `openeo[artifacts]`, `onnx`, `onnxruntime`, `scikit-learn`, `xarray`,
  `netCDF4`, `matplotlib`, plus `geopandas` and `scipy` for the La Palma use case,
  which runs a second batch job.
- Only for a ground cover or patch sizes other than the two hosted exports: PyTorch and
  THOR, to build the export locally (see
  [THOR](https://github.com/FM4CS/THOR) and
  [thor_terratorch_ext](https://github.com/FM4CS/thor_terratorch_ext)). `terratorch`
  1.2.5 needs `torchgeo<0.8`:

  ```bash
  pip install torch onnxscript "thor-terratorch-ext @ git+https://github.com/FM4CS/thor_terratorch_ext" "torchgeo<0.8"
  ```

## Architecture

```
SENTINEL2_L2A      (B02, B03, B04, B08, SCL cloud mask, temporal median, DN -> reflectance) ─┐
SENTINEL1_GRD      (VV, VH sigma0-ellipsoid, temporal median, linear -> dB)                  │
SENTINEL3_OLCI_L1B (B01..B21 reflectance, temporal median)                                   ├─ merge_cubes / resample ─► one GROUND_COVER tile
SENTINEL3_SLSTR    (S1..S6 reflectance, S7..S9 BT, temporal median)                          ┘                                  │
                                                                                                                                ▼
                                                                                                          predict_onnx: THOR encoder (merge_method="mean",
                                                                                                          per-group patch sizes, standardization baked in)
                                                                                                                                │
                                                                                                                                ▼
                                                                                                           embedding cube (768 bands) on the token grid
```

All bands are resampled to one common grid (`GRID`, 10 m by default) before merging,
because `predict_onnx` takes a single input tensor. Inside the model, each sensor group
is resized to its own native resolution and patch-embedded separately; the per-group
token grids are then merged. The common grid therefore only needs to be fine enough not
to lose Sentinel-1/2 detail — going finer than 10 m adds nothing.

### Ground cover

The tile size is the `ground_cover` the model is exported for: `GROUND_COVER` in the
notebook, 9600 m (9.6 km) by default. It must divide evenly by every sensor's native
pixel size, so each sensor gets whole pixels and whole patches; in practice it must be a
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

Each sensor group is cut into patches of its `PATCH_SIZES` entry; each patch becomes one
token. Each patch size must divide its group's pixel count. Two configurations are
hosted for a 9.6 km tile:

| Patch sizes (S1, S2, OLCI, SLSTR refl, SLSTR BT) | Token grid (S1/S2) | Token size | Memory (measured, one tile) |
|---|---|---|---|
| 32, 32, 8, 4, 2 (default) | 30 × 30 | 320 m | ~1.6 GB |
| 16, 16, 4, 2, 2 | 60 × 60 | 160 m | ~9.5 GB (18.4 GB once a second tile runs) |

Sentinel-3 groups use larger patches, giving 5 × 5 or 10 × 10 tokens that are merged
onto the S1/S2 token grid. Smaller patches mean more tokens, and since every token
attends to every other, memory grows much faster than the token count.

## Workflow

[`thor-embedding.ipynb`](./thor-embedding.ipynb) runs everything; set `THOR_MODEL`,
`GROUND_COVER`, `PATCH_SIZES` and `GRID` in its settings cell.

1. **Export** with [`export_thor_to_onnx.py`](./export_thor_to_onnx.py). It writes
   `<model>_gc<ground cover>_ps<patch sizes>/` with the `.onnx` file and a
   `bands_order.json` (input channel order, ground cover, patch sizes, embedding
   dimension), and does nothing if that folder already exists. The two hosted
   configurations are downloaded; anything else is built locally: the script downloads
   the pretrained weights from Hugging Face (`FM4CS/THOR-1.0-*`), builds the backbone
   from 5 modality groups (`S1GRD`, `S2L2A`, `S3OLCI`, `S3SLSTR_REFL`, `S3SLSTR_BT`) and
   bakes THOR's published per-band mean/std into the graph. By hand:

   ```bash
   python export_thor_to_onnx.py --model thor_v1_base --ground-cover 9600 --patch-sizes 32,32,8,4,2
   ```

2. **Prepare** with [`prepare_thor_for_predict_onnx.py`](./prepare_thor_for_predict_onnx.py).
   It fixes the ONNX input shape to one tile (`GROUND_COVER / GRID` px per side, e.g.
   960 × 960 at 10 m) and writes a single `.onnx` file plus the MLM STAC description that
   `predict_onnx` reads. `GRID` must divide the ground cover evenly. If the files already
   match it does nothing. By hand:

   ```bash
   python prepare_thor_for_predict_onnx.py thor_v1_base_gc9600_ps32-32-8-4-2 10
   ```

3. **Run** the rest of the notebook: it builds the input cube, uploads the `.onnx` file
   as a temporary artifact, runs `predict_onnx` in one batch job (saving both the input
   cube and the embedding), checks the result against a local `onnxruntime` run and
   previews the embedding with PCA and K-means.

4. **Use case: the 2021 lava field on La Palma.** The notebook computes a second
   embedding for summer 2022 (the first is summer 2021, before the eruption) and scores
   the change per token. The same score on the raw Sentinel-1/2 bands is the baseline.
   Both are checked against the lava outline mapped by the Copernicus Emergency
   Management Service (EMSR546). A few-shot linear probe (a simple classifier trained on
   5 to 40 labelled tokens per class) compares how much THOR and the raw bands learn
   from a few labels. Without labels both find the lava about equally well; with 20 or
   more labels per class THOR does better. Changed tokens are merged into change areas
   and saved as GeoJSON.

The `predict_onnx` requirements (one backend tile on the AOI, fixed shapes, enough
native memory, a grid that matches the model) are explained in the notebook, next to
the code that handles them.

The output is the token grid as is: `GROUND_COVER / 10 / PATCH_SIZES["S2L2A"]` tokens per
side (30 × 30 tokens of 320 m by default).

## Files

- `thor-embedding.ipynb` — end-to-end example: export and prepare the model, load S2 L2A
  + S1 GRD + S3 OLCI/SLSTR, run `predict_onnx`, check against a local run, preview with
  PCA and K-means, and detect the 2021 lava field on La Palma, checked against the
  Copernicus EMS lava outline.
- `export_thor_to_onnx.py` — exports THOR to ONNX for a given model size, ground cover
  and patch sizes (downloads the hosted exports, builds anything else).
- `prepare_thor_for_predict_onnx.py` — writes the fixed-shape `.onnx` file and STAC
  description for `predict_onnx`.

## Caveats

- **THOR expects specific physical units per sensor**: Sentinel-2 L2A reflectance in
  `[0, 1]` (raw DN / 10000), Sentinel-1 GRD sigma0 in **dB** (not linear power — its SAR
  pretraining statistics are fit in log space), and Sentinel-3 OLCI/SLSTR TOA
  **reflectance** in `[0, 2]`. The conversions happen in the openEO graph. CDSE's
  `SENTINEL3_OLCI_L1B`/`SENTINEL3_SLSTR` already deliver reflectance (OLCI values are
  around 0.1-0.5), so Sentinel-3 is passed through unconverted; on a backend that
  delivers TOA radiance, convert it first. Get any of these wrong and the baked-in
  standardization will silently produce meaningless embeddings.
- **THOR is single-timestep** in this example: all bands are reduced to a temporal
  median before encoding. A BAP composite works equally well and can be swapped in for
  S1/S2.
- **THOR's compute-adaptive resolution is a per-export choice, not a runtime one.** The
  default uses a ~9.6 km ground cover with per-modality patch sizes (`S1GRD`/`S2L2A`
  32 px, `S3OLCI` 8 px, `S3SLSTR_REFL` 4 px, `S3SLSTR_BT` 2 px), chosen over THOR's own
  reference config (26 880 m ground cover, patch sizes 32, 32, 16, 8, 4) for manageable
  compute cost. A single `.onnx` file cannot switch resolution at inference: a different
  `GROUND_COVER`/`PATCH_SIZES` in the notebook means a new export. Dropping Sentinel-3
  for an S1+S2-only model needs changes to the modalities in `export_thor_to_onnx.py` and
  to the input cube.
- **Compute cost is meaningfully higher than an S1+S2-only export**, though far lighter
  than THOR's own reference config. A 960 × 960 px, 36-channel float32 tile is roughly
  130 MB of input; the model itself needs the memory listed above. This example is sized
  to be *one single tile*, not something to run over a large area unmodified: every
  additional tile adds model memory (see the figures above). For a lighter experiment,
  use larger patch sizes, a smaller THOR model, or a model without `S3OLCI`/`S3SLSTR_*`.
- **Fine-tuning**: retrain / adapt with `terratorch fit` offline (see
  `thor_terratorch_ext`), then export the fine-tuned backbone the same way as
  `export_thor_to_onnx.py` does: the prep script and notebook work with any export
  folder.
