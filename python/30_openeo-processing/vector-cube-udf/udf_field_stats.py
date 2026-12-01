"""openEO vector UDF: add an area attribute, drop small polygons, number the rest.

Run on a vector cube via ``apply_dimension(process=udf, dimension="geometry")``.
Assumes the geometries are in a projected CRS with metre units.
"""

import numpy as np
from openeo.udf import FeatureCollection, UdfData

MIN_AREA_M2 = 5000


def apply_udf_data(data: UdfData) -> UdfData:
    fc = data.get_feature_collection_list()[0]
    gdf = fc.data
    gdf["area_m2"] = gdf.geometry.area
    gdf = gdf[gdf["area_m2"] >= MIN_AREA_M2]
    gdf = gdf.sort_values("area_m2", ascending=False).reset_index(drop=True)
    gdf["patch_id"] = np.arange(1, len(gdf) + 1)
    data.set_feature_collection_list([FeatureCollection(id=fc.id, data=gdf)])
    return data
