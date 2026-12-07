"""Prepare a THOR ONNX export for openEO's native ``predict_onnx``.

    python prepare_thor_for_predict_onnx.py <export_folder> [grid_resolution_m]

``<export_folder>`` is a folder written by ``export_thor_to_onnx.py`` (an ``.onnx`` file
plus ``bands_order.json``). The grid resolution defaults to 10 m and must divide the
export's ground cover evenly. Writes next to this file (skipped if both files already
exist with the same input shape):

- ``<export_folder>.onnx``: one self-contained file with a fixed input shape;
- ``<export_folder>.stac.json``: the matching MLM STAC description.

``predict_onnx`` cuts the cube into tiles of the STAC input shape and requires the ONNX
input shape to be the same, so the dynamic height/width of the export are fixed here.
One tile covers ``ground_cover`` metres (see ``bands_order.json``), which is
``ground_cover / grid_resolution`` pixels per side.
"""
import json
import sys
from pathlib import Path

import onnx
from onnxruntime.tools.onnx_model_utils import fix_output_shapes, make_input_shape_fixed

HERE = Path(__file__).resolve().parent

# THOR's internal band names (as in bands_order.json) -> band names of the openEO input cube.
BAND_NAMES = {
    "S1:IW-VV": "S1_VV", "S1:IW-VH": "S1_VH",
    "S2:Blue": "S2_B02", "S2:Green": "S2_B03", "S2:Red": "S2_B04", "S2:NIR": "S2_B08",
    **{f"S3:Oa{i:02d}_reflectance": f"OLCI_B{i:02d}" for i in range(1, 22)},
    **{f"S3:S{i}_reflectance_an": f"SLSTR_S{i}" for i in range(1, 7)},
    **{f"S3:S{i}_BT_in": f"SLSTR_S{i}" for i in range(7, 10)},
}

if len(sys.argv) < 2:
    sys.exit(__doc__)
export_dir = Path(sys.argv[1])
if not export_dir.is_absolute():
    export_dir = HERE / export_dir
grid_resolution = int(sys.argv[2]) if len(sys.argv) > 2 else 10   # metres

sources = [p for p in export_dir.rglob("*.onnx") if (p.parent / "bands_order.json").is_file()]
if not sources:
    sys.exit(f"No export in {export_dir}; run export_thor_to_onnx.py first")
source_onnx = sources[0]
cfg = json.loads((source_onnx.parent / "bands_order.json").read_text())
unknown = [b for b in cfg["band_order"] if b not in BAND_NAMES]
if unknown:
    sys.exit(f"Export has bands without an openEO name: {unknown}")
input_bands = [BAND_NAMES[b] for b in cfg["band_order"]]

ground_cover = cfg["ground_cover"]
if grid_resolution <= 0 or ground_cover % grid_resolution:
    sys.exit(f"Grid resolution {grid_resolution} m must divide the ground cover ({ground_cover} m) evenly")
tile = ground_cover // grid_resolution
in_shape = [1, len(input_bands), tile, tile]

name = export_dir.name
out_onnx = HERE / f"{name}.onnx"
out_stac = out_onnx.with_suffix(".stac.json")
if out_onnx.is_file() and out_stac.is_file():
    existing = json.loads(out_stac.read_text())["properties"]["mlm:input"][0]["shape"]
    if existing == in_shape:
        print(f"{out_onnx.name} is up to date (input {in_shape})")
        sys.exit(0)

model = onnx.load(source_onnx.as_posix(), load_external_data=True)
make_input_shape_fixed(model.graph, model.graph.input[0].name, in_shape)
fix_output_shapes(model)
onnx.save(model, out_onnx.as_posix(), save_as_external_data=False)
onnx.checker.check_model(out_onnx.as_posix())

out_shape = [d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim]
assert out_shape[:2] == [1, cfg["embed_dim"]] and out_shape[2] == out_shape[3] > 0, f"unexpected output shape {out_shape}"

patch_sizes = "-".join(str(v) for v in cfg["patch_sizes"].values())
dim_order = ["batch", "bands", "height", "width"]
stac = {
    "stac_version": "1.1.0",
    "stac_extensions": ["https://stac-extensions.github.io/mlm/v1.5.1/schema.json"],
    "type": "Feature",
    "id": name.replace("_", "-"),
    "geometry": None,
    "properties": {
        "datetime": "2026-12-03T00:00:00Z",
        "description": f"THOR patch embeddings from Sentinel-1/2/3 on a {ground_cover} m tile, patch sizes {patch_sizes}.",
        "mlm:name": f"THOR multi-sensor patch embeddings ({name})",
        "mlm:architecture": "FlexiViT, per-sensor patch embeddings, mean merge",
        "mlm:tasks": ["regression"],
        "mlm:framework": "ONNX",
        "mlm:input": [{
            "name": model.graph.input[0].name,
            "bands": input_bands,
            "input": {"shape": in_shape, "dim_order": dim_order, "data_type": "float32"},
            "shape": in_shape,
            "dim_order": dim_order,
            "data_type": "float32",
        }],
        "mlm:output": [{
            "name": model.graph.output[0].name,
            "tasks": ["regression"],
            "result": {"shape": out_shape, "dim_order": dim_order, "data_type": "float32"},
            "shape": out_shape,
            "dim_order": dim_order,
            "data_type": "float32",
            "bands": [f"embedding_{i:03d}" for i in range(cfg["embed_dim"])],
        }],
    },
    "links": [],
    "assets": {"model": {"href": out_onnx.name, "type": "application/onnx",
                         "roles": ["mlm:model"], "mlm:artifact_type": "onnx.save"}},
}
out_stac.write_text(json.dumps(stac, indent=2) + "\n")
print(f"Wrote {out_onnx.name} ({out_onnx.stat().st_size / 1e6:.0f} MB) and {out_stac.name}")
print(f"Input {in_shape} -> output {out_shape}")
