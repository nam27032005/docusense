# Qdrant

Qdrant is started via the root `docker-compose.yml` service `qdrant`.

- REST API: http://localhost:6333
- gRPC: localhost:6334
- Dashboard: http://localhost:6333/dashboard

The collection (`docusense`) is created automatically by the backend on
startup (`app/core/retriever.py`) with cosine distance and the configured
embedding dimensionality.

Persistent data lives in the `qdrant_storage` Docker volume.
