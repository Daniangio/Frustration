"""Keep local direction axes separate; these are not verified reactive mechanisms."""

import pandas as pd

from frustration_es.directional.clustering import cluster_directions


def direction_routes(table, vectors, threshold):
    rows = []
    for (run, frame), group in table.groupby(["source_run", "source_frame"], sort=False):
        ids = group.vector_index.to_numpy()
        labels = cluster_directions(vectors[ids], threshold)
        for candidate, label in zip(group.candidate_id, labels):
            rows.append(
                {
                    "source_run": run,
                    "source_frame": frame,
                    "candidate_id": candidate,
                    "local_direction_cluster": int(label),
                }
            )
    return pd.DataFrame(rows)
