from __future__ import annotations

import numpy as np
import lightgbm as lgb


def main() -> None:
    features = np.array(
        [
            [0.1, 0.2],
            [0.2, 0.1],
            [0.8, 0.7],
            [0.7, 0.8],
            [0.0, 0.1],
            [0.3, 0.2],
            [0.9, 0.8],
            [0.6, 0.7],
        ],
        dtype=float,
    )
    relevance = np.array([0, 1, 3, 2, 0, 1, 3, 2], dtype=int)
    dataset = lgb.Dataset(features, label=relevance, group=[4, 4])
    model = lgb.train(
        {
            "objective": "lambdarank",
            "metric": "ndcg",
            "learning_rate": 0.10,
            "num_leaves": 4,
            "min_data_in_leaf": 1,
            "verbosity": -1,
        },
        dataset,
        num_boost_round=5,
    )
    predictions = model.predict(features)
    if not np.isfinite(predictions).all():
        raise RuntimeError("LightGBM produced non-finite predictions.")
    print(f"LightGBM {lgb.__version__} LambdaRank verification passed.")


if __name__ == "__main__":
    main()
