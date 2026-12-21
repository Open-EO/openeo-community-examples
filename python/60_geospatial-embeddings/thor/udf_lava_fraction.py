import numpy as np
import xarray as xr
from openeo.metadata import CubeMetadata


def apply_metadata(metadata: CubeMetadata, context: dict) -> CubeMetadata:
    return metadata.filter_bands([context["before_bands"][0]]).rename_labels("bands", ["lava_fraction"])


def apply_datacube(cube: xr.DataArray, context: dict) -> xr.DataArray:
    before = cube.sel(bands=context["before_bands"]).transpose("bands", ...)
    after = cube.sel(bands=context["after_bands"]).transpose("bands", ...)
    coefficients = np.asarray(context["coefficients"])
    if len(coefficients) != before.sizes["bands"] or before.shape != after.shape:
        raise ValueError("The regression coefficients and embedding bands do not match.")

    difference = after.values - before.values
    predicted = np.clip(np.tensordot(coefficients, difference, axes=(0, 0)) + context["intercept"], 0, 1)
    result = before.isel(bands=0, drop=True).copy(data=predicted.astype("float32"))
    return result.expand_dims(bands=["lava_fraction"]).transpose(*cube.dims)
