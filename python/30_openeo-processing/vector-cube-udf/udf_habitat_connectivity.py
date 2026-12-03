"""openEO vector UDF: habitat connectivity graph.

Run on a vector cube via ``apply_dimension(process=udf, dimension="geometry")``.
Each polygon is a node; two polygons are connected when the shortest distance
between them is at most ``max_distance_m``. Connected groups are found with the SciPy
sparse graph routines (NetworkX is not available in the default backend UDF runtime).
Assumes the geometries are in a projected CRS with metre units.

Context parameters (all optional):
    max_distance_m: maximum edge-to-edge distance to connect two patches (default 100)
    min_area_m2: patches smaller than this are dropped before building the graph (default 1000)
"""

import geopandas as gpd
import numpy as np
from openeo.udf import FeatureCollection, UdfData
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DEFAULT_MAX_DISTANCE_M = 100
DEFAULT_MIN_AREA_M2 = 1000


def build_connectivity(gdf: gpd.GeoDataFrame, max_distance_m: float, min_area_m2: float) -> gpd.GeoDataFrame:
    # Keep only patches large enough to matter; this also removes single-pixel noise.
    gdf = gdf.copy()
    gdf["area_m2"] = gdf.geometry.area
    gdf = gdf[gdf["area_m2"] >= min_area_m2].reset_index(drop=True)
    gdf["patch_id"] = np.arange(1, len(gdf) + 1)

    # Find all pairs of patches (graph edges) whose edges are within the connection distance.
    n = len(gdf)
    left = right = np.array([], dtype=int)
    if n > 1:
        # "dwithin" compares the shortest distance between two polygons, not their centroids.
        # Keeping only i < j drops self-matches and the mirrored duplicate of every pair.
        left, right = gdf.sindex.query(gdf.geometry, predicate="dwithin", distance=max_distance_m)
        keep = left < right
        left, right = left[keep], right[keep]

    # Build a sparse adjacency matrix (patch i and j are linked) and label its connected groups.
    adjacency = coo_matrix((np.ones(len(left)), (left, right)), shape=(n, n))
    _, labels = connected_components(adjacency, directed=False)

    # Renumber the groups: 1 = group with the most habitat area. Labels from SciPy are arbitrary.
    # Number groups from the largest (by total habitat area) to the smallest.
    group_area = gdf.groupby(labels)["area_m2"].sum().sort_values(ascending=False)
    new_number = {label: number for number, label in enumerate(group_area.index, start=1)}

    # Add the graph results as attributes. A patch is isolated when its group has only itself.
    gdf["component_id"] = [new_number[label] for label in labels]
    gdf["n_neighbours"] = np.bincount(np.concatenate([left, right]), minlength=n)
    gdf["component_size"] = gdf.groupby("component_id")["patch_id"].transform("count")
    gdf["component_area_m2"] = gdf.groupby("component_id")["area_m2"].transform("sum")
    gdf["isolated"] = gdf["component_size"] == 1
    return gdf


def apply_udf_data(data: UdfData) -> UdfData:
    # Parameters set with openeo.UDF(..., context={...}) arrive here.
    context = data.user_context or {}
    # The vector cube arrives as a FeatureCollection wrapping a GeoDataFrame.
    fc = data.get_feature_collection_list()[0]
    result = build_connectivity(
        fc.data,
        max_distance_m=context.get("max_distance_m", DEFAULT_MAX_DISTANCE_M),
        min_area_m2=context.get("min_area_m2", DEFAULT_MIN_AREA_M2),
    )
    data.set_feature_collection_list([FeatureCollection(id=fc.id, data=result)])
    return data
