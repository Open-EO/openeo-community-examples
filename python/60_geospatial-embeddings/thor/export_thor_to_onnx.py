"""Export a THOR ViT encoder to ONNX for a chosen ground cover and patch sizes.

    python export_thor_to_onnx.py --ground-cover 9600 --patch-sizes 32,32,8,4,2
    python export_thor_to_onnx.py --model thor_v1_small --ground-cover 26880 --patch-sizes 32,32,16,8,4

Writes ``<model>_gc<ground_cover>_ps<patch sizes>/`` next to this file, containing
``<model>_encoder.onnx`` (+ ``.onnx.data``) and ``bands_order.json``. Nothing is done if
that folder already holds an export. If the settings match an export hosted for this
example (``thor_v1_base``, 9600 m, ps32 or ps16), it is downloaded instead of built, which
needs no PyTorch; ``--build`` forces a local build.

THOR (https://github.com/FM4CS/THOR) is a compute-adaptive foundation model that
unifies Sentinel-1, -2 and -3 in a single FlexiViT backbone with per-band-group
patch embeddings. This example uses all three: Sentinel-2 L2A (BLUE, GREEN, RED,
NIR, 10 m), Sentinel-1 GRD (VV, VH, 10 m), Sentinel-3 OLCI (21 reflectance bands,
240 m) and Sentinel-3 SLSTR (6 reflectance + 3 brightness-temperature bands,
480/960 m), with ``merge_method="mean"`` so every group's token grid is
interpolated to the same spatial resolution and averaged into a single
``(B, D, H, W)`` feature map.

Ground cover and patch sizes
----------------------------
``ground_cover`` is the side of one tile in metres. Each sensor group is resized to
``ground_cover / native GSD`` pixels and cut into patches of its ``patch_size``; each
patch becomes one token. Both numbers must be whole, so ``ground_cover`` must be a
multiple of 960 m (the coarsest GSD) and every patch size must divide its group's
pixel count. Patch sizes are given in the order S1GRD, S2L2A, S3OLCI, S3SLSTR_REFL,
S3SLSTR_BT. Examples:

- 9600 m with 32,32,8,4,2: the lighter default of this example (30 x 30 S1/S2 tokens).
- 9600 m with 16,16,4,2,2: 4x more S1/S2 tokens (60 x 60), far more memory.
- 26880 m with 32,32,16,8,4: THOR's own multi-sensor reference config
  (``10_multimodal_thor_inference.ipynb`` in ``thor_terratorch_ext``), much heavier.

The exported graph:
    - takes a single input ``x (B, C, H, W)`` with channels in the exact order
      of ``backbone.bands`` (36 channels: 2 S1 + 4 S2 + 21 OLCI + 6
      SLSTR-reflectance + 3 SLSTR-BT; saved to ``bands_order.json``),
    - applies THOR's published pretraining per-band mean/std internally (baked
      as constants, taken from ``thor_terratorch_ext``'s
      ``THOR_NORMALIZATION_PARAMS``), so inference needs no extra scaling,
    - returns the last encoder block's merged feature map ``(B, D, H, W)``.

The input height/width are exported as dynamic axes: THOR resizes any input to its
fixed working size internally. ``prepare_thor_for_predict_onnx.py`` fixes them
afterwards, because ``predict_onnx`` needs fixed shapes. Ground cover and patch sizes,
however, are baked into the graph: a different profile needs a new export.

A local build requires ``thor_terratorch_ext`` (which pulls ``terratorch`` and ``thor``),
``torch`` and ``onnx``; see https://github.com/FM4CS/thor_terratorch_ext. The first build
downloads the pretrained weights from Hugging Face (``FM4CS/THOR-1.0-*``).
"""
import argparse
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = ["S1GRD", "S2L2A", "S3OLCI", "S3SLSTR_REFL", "S3SLSTR_BT"]
GSD = {"S1GRD": 10, "S2L2A": 10, "S3OLCI": 240, "S3SLSTR_REFL": 480, "S3SLSTR_BT": 960}
HOSTED_URL = "https://s3.waw3-1.cloudferro.com/project_dependencies/thor_embedding/"
HOSTED = {"thor_v1_base_gc9600_ps32-32-8-4-2", "thor_v1_base_gc9600_ps16-16-4-2-2"}
OPSET = 17


def export_name(model: str, ground_cover: int, patch_sizes: dict) -> str:
    return f"{model}_gc{ground_cover}_ps{'-'.join(str(patch_sizes[g]) for g in GROUPS)}"


def check_config(ground_cover: int, patch_sizes: dict) -> None:
    errors = []
    for group in GROUPS:
        if ground_cover % GSD[group]:
            errors.append(f"{group}: ground cover {ground_cover} m is not a multiple of its {GSD[group]} m GSD")
            continue
        pixels = ground_cover // GSD[group]
        if patch_sizes[group] <= 0 or pixels % patch_sizes[group]:
            errors.append(f"{group}: patch size {patch_sizes[group]} does not divide its {pixels} px")
    if errors:
        sys.exit("Invalid configuration:\n  " + "\n  ".join(errors))


def find_export(folder: Path):
    """Return the .onnx file of an existing export in ``folder``, or None."""
    for onnx_path in folder.rglob("*.onnx"):
        if (onnx_path.parent / "bands_order.json").is_file():
            return onnx_path
    return None


def download_hosted(name: str, out_dir: Path) -> None:
    zip_path = HERE / f"{name}.zip"
    print(f"Downloading hosted export {HOSTED_URL}{zip_path.name} ...")
    urllib.request.urlretrieve(HOSTED_URL + zip_path.name, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(out_dir)
    zip_path.unlink()


def build(model: str, ground_cover: int, patch_sizes: dict, out_dir: Path) -> None:
    # Heavy imports only when building locally.
    import torch
    import torch.nn as nn
    import thor_terratorch_ext  # noqa: F401  (registers THOR backbones with terratorch)
    from terratorch.registry import BACKBONE_REGISTRY
    from thor.utils import patch_embed as thor_patch_embed
    from thor_terratorch_ext.datasets.utils import S2L2ABands, S3OLCIBands, S3SLSTRBands, SARThorBands
    from thor_terratorch_ext.models.backbones.thor_vit import THOR_NORMALIZATION_PARAMS

    def resize_patch_embed(self, patch_embed, patch_size, new_patch_size):
        """Same result as THOR's version, which uses torch.vmap; vmap can't be traced for ONNX."""
        if patch_size == new_patch_size:
            return patch_embed
        pinv = self.get_pinv(patch_size, new_patch_size, patch_embed.device)
        n_out, n_in = patch_embed.shape[:2]
        kernels = patch_embed.to(pinv.dtype).reshape(n_out, n_in, -1)
        resized = torch.einsum("nk,oik->oin", pinv, kernels)
        return resized.reshape(n_out, n_in, *new_patch_size).to(patch_embed.dtype)

    thor_patch_embed.FlexiBase.resize_patch_embed = resize_patch_embed

    # THOR wraps some functions in torch.compile, which torch.onnx.export can't trace.
    # Put the original functions back; they compute the same result.
    from thor.models import thor_vit
    for module in (thor_vit, thor_patch_embed):
        for attr, obj in list(vars(module).items()):
            original = getattr(obj, "_torchdynamo_orig_callable", None)
            if callable(original):
                setattr(module, attr, original)

    # THOR's position bias uses torch.cartesian_prod, which has no ONNX export; for two
    # 1-D tensors a meshgrid gives the same result. Only affects this export process.
    cartesian_prod = torch.cartesian_prod

    def cartesian_prod_exportable(*tensors):
        if len(tensors) == 2 and all(t.dim() == 1 for t in tensors):
            return torch.stack(torch.meshgrid(*tensors, indexing="ij"), dim=-1).reshape(-1, 2)
        return cartesian_prod(*tensors)

    torch.cartesian_prod = cartesian_prod_exportable

    class THOREncoderONNX(nn.Module):
        """Standardize (baked THOR pretraining stats) + backbone(mean-merge) + last block."""

        def __init__(self, backbone, means, stds):
            super().__init__()
            self.backbone = backbone
            self.register_buffer("mean", torch.tensor(means, dtype=torch.float32).view(1, -1, 1, 1))
            self.register_buffer("std", torch.tensor(stds, dtype=torch.float32).view(1, -1, 1, 1))

        def forward(self, x):
            x = (x - self.mean) / self.std
            out = self.backbone(x)
            if isinstance(out, (list, tuple)):
                out = out[-1]
            return out   # (B, D, H, W)

    modalities = {
        "S1GRD": [SARThorBands.IW_VV, SARThorBands.IW_VH],
        "S2L2A": [S2L2ABands.BLUE, S2L2ABands.GREEN, S2L2ABands.RED, S2L2ABands.NIR_BROAD],
        "S3OLCI": list(S3OLCIBands),   # all 21 Oa01-Oa21 reflectance bands
        "S3SLSTR_REFL": [
            S3SLSTRBands.S1_REFLECTANCE_AN, S3SLSTRBands.S2_REFLECTANCE_AN,
            S3SLSTRBands.S3_REFLECTANCE_AN, S3SLSTRBands.S4_REFLECTANCE_AN,
            S3SLSTRBands.S5_REFLECTANCE_AN, S3SLSTRBands.S6_REFLECTANCE_AN,
        ],
        "S3SLSTR_BT": [S3SLSTRBands.S7_BT_IN, S3SLSTRBands.S8_BT_IN, S3SLSTRBands.S9_BT_IN],
    }

    print(f"Building {model} (ground cover {ground_cover} m, patch sizes {patch_sizes}) ...")
    backbone = BACKBONE_REGISTRY.build(
        model,
        pretrained=True,
        modalities=modalities,
        ground_cover=ground_cover,
        patch_sizes=patch_sizes,
        # Only matters when a patch size is a list of candidates; with one int per group it's a no-op.
        select_patch_strategy="min",
        merge_method="mean",
    ).eval()

    # backbone.bands is the channel order the model expects; look up the
    # pretraining mean/std per band from the package instead of hardcoding.
    band_order = list(backbone.bands)
    means = [THOR_NORMALIZATION_PARAMS[b]["mean"] for b in band_order]
    stds = [THOR_NORMALIZATION_PARAMS[b]["std"] for b in band_order]
    embed_dim = backbone.out_channels[0]
    input_px = ground_cover // backbone.lowest_gsd
    print(f"{len(band_order)} channels, embedding dim {embed_dim}, input {input_px} px")

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{model}_encoder.onnx"
    dummy = torch.zeros(1, len(band_order), input_px, input_px)
    torch.onnx.export(
        THOREncoderONNX(backbone, means, stds).eval(),
        (dummy,),
        onnx_path.as_posix(),
        input_names=["x"],
        output_names=["features"],
        # Output H/W stay fixed: the token grid is set by ground cover and patch sizes.
        dynamic_axes={"x": {0: "batch", 2: "height", 3: "width"}, "features": {0: "batch"}},
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False,
    )
    (out_dir / "bands_order.json").write_text(json.dumps({
        "band_order": band_order,
        "ground_cover": ground_cover,
        "patch_sizes": patch_sizes,
        "embed_dim": embed_dim,
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="thor_v1_base",
                        help="thor_v1_tiny, thor_v1_small, thor_v1_base or thor_v1_large")
    parser.add_argument("--ground-cover", type=int, default=9600, help="tile side in metres")
    parser.add_argument("--patch-sizes", default="32,32,8,4,2",
                        help="comma-separated, in the order " + ",".join(GROUPS))
    parser.add_argument("--build", action="store_true", help="build locally even if a hosted export exists")
    args = parser.parse_args()

    sizes = [int(s) for s in args.patch_sizes.split(",")]
    if len(sizes) != len(GROUPS):
        sys.exit(f"--patch-sizes needs {len(GROUPS)} values ({','.join(GROUPS)})")
    patch_sizes = dict(zip(GROUPS, sizes))
    check_config(args.ground_cover, patch_sizes)

    name = export_name(args.model, args.ground_cover, patch_sizes)
    out_dir = HERE / name
    existing = find_export(out_dir) if out_dir.is_dir() else None
    if existing:
        print(f"{name} already exported ({existing.relative_to(HERE)})")
        return

    try:
        if name in HOSTED and not args.build:
            download_hosted(name, out_dir)
        else:
            build(args.model, args.ground_cover, patch_sizes, out_dir)
    except BaseException:
        shutil.rmtree(out_dir, ignore_errors=True)   # don't leave a half-written export behind
        raise
    print(f"Exported {name}: {find_export(out_dir).relative_to(HERE)}")


if __name__ == "__main__":
    main()
