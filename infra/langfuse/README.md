# Langfuse

Langfuse provides LLM observability (traces, spans, costs). It is started via
the root `docker-compose.yml` services `langfuse` + `langfuse-db`.

- UI: http://localhost:3000

## First-time setup

1. Open http://localhost:3000 and create an account + project.
2. Copy the project's **public** and **secret** keys.
3. Put them in your `.env`:

   ```
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   LANGFUSE_HOST=http://localhost:3000
   ```

4. Restart the backend. Every QA pipeline run and ingestion is then traced
   (see `app/services/observability.py`).

When keys are absent, tracing is a no-op and the app runs normally.
