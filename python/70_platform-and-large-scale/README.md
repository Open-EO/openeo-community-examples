# 70 · Platform and Large-Scale Processing

Notebooks about running openEO across multiple backends and scaling jobs from single AOIs to continents.

## Notebooks

| Notebook | Focus | Key openEO features | Description |
|---|---|---|---|
| [federation/federated-processing.ipynb](./federation/federated-processing.ipynb) | Federation | `openeofed` endpoint | Query capabilities and transparently use multiple federated backends. |
| [managing-large-scale-jobs/managing-large-scale-jobs.ipynb](./managing-large-scale-jobs/managing-large-scale-jobs.ipynb) | Orchestration | `MultiBackendJobManager` | Split a large AOI into tiles and run parallel jobs across backends. |
| [managing-large-scale-jobs/splitting-and-grouping-geometries.ipynb](./managing-large-scale-jobs/splitting-and-grouping-geometries.ipynb) | Job splitting | `split_area`, `group_geometries` | How the area splitter and geometry grouper work, how to feed batches to a job database, and current caveats. |
| [managing-large-scale-jobs/visualising-openeo-jobs.ipynb](./managing-large-scale-jobs/visualising-openeo-jobs.ipynb) | Monitoring | `MultiBackendJobManager`, interactive maps | Visualise Best-Available-Pixel job statuses on a spatial grid. |
