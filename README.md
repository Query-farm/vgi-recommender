<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">Collaborative-Filtering Recommendations (ALS) in DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-recommender/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-recommender/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-recommender/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-recommender?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/recommender/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-recommender</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

A [VGI](https://query.farm) worker that brings **collaborative-filtering
recommendations** to DuckDB/SQL: top-N recommendations per user, item-item
similarity, and recommendations for a single user — backed by
[implicit](https://github.com/benfred/implicit) (MIT) implicit-feedback
Alternating Least Squares (ALS).

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/recommender/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'recommender' AS recommender (
  TYPE vgi,
  LOCATION 'uvx --from git+https://github.com/Query-farm/vgi-recommender@v0.5.0 vgi-recommender'
);

-- Top-3 recommended items per user (recommend_all), ranked best-first.
SELECT user, item, rank
FROM recommender.main.recommend_all(
  (
    SELECT * FROM (
      VALUES ('u1','A',1.0),
      ('u1','B',1.0),
      ('u1','C',1.0),
      ('u2','A',1.0),
      ('u2','B',1.0),
      ('u2','C',1.0),
      ('u3','A',1.0),
      ('u3','B',1.0),
      ('u4','A',1.0),
      ('u4','B',1.0)
    ) AS events(u, i, v)
  ),
  user := 'u',
  item := 'i',
  value := 'v',
  n := 3
)
ORDER BY user, rank;

-- Top-2 nearest-neighbour items per item (similar_items) by ALS cosine.
SELECT item, similar_item, rank
FROM recommender.main.similar_items(
  (
    SELECT * FROM (
      VALUES ('u1','A',1.0),
      ('u1','B',1.0),
      ('u1','C',1.0),
      ('u2','A',1.0),
      ('u2','B',1.0),
      ('u2','C',1.0),
      ('u3','A',1.0),
      ('u3','B',1.0),
      ('u4','A',1.0),
      ('u4','B',1.0)
    ) AS events(u, i, v)
  ),
  user := 'u',
  item := 'i',
  value := 'v',
  n := 2
)
ORDER BY item, rank;

-- Top-2 recommendations for one target user (recommend_for), ranked best-
-- first.
SELECT item, rank
FROM recommender.main.recommend_for(
  (
    SELECT * FROM (
      VALUES ('u1','A',1.0),
      ('u1','B',1.0),
      ('u1','C',1.0),
      ('u2','A',1.0),
      ('u2','B',1.0),
      ('u2','C',1.0),
      ('u3','A',1.0),
      ('u3','B',1.0),
      ('u4','A',1.0),
      ('u4','B',1.0)
    ) AS events(u, i, v)
  ),
  user := 'u',
  item := 'i',
  value := 'v',
  target_user := 'u3',
  n := 2
)
ORDER BY rank;
```

## Documentation

- **[Orchard: Collaborative-Filtering Recommendations (ALS)](https://query.farm/products/orchard/connectors/recommender/)**: every function and table, with examples you can run, and setup for each way to run the worker (release binary, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/recommender/#catalog): the full list of functions and tables with their arguments and columns.
- [Executed notebooks](notebooks/README.md): worked analyses using the published worker.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```sh
make check      # everything CI runs
make test       # unit tests + SQL E2E
make test-unit  # pytest only
make test-sql   # haybarn-unittest over test/sql/*
make lint
```

## License

MIT, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm
