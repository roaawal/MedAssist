"""Observability.

- Langfuse: one trace per chat turn (every model call, timings, token counts) plus a "claims_supported" score.
  Keyed by the pseudonymous patient code. Prompts and answers are redacted before they leave the app unless
  LANGFUSE_CAPTURE_CONTENT=true (only for test accounts or synthetic eval runs, and only in a
  data-residency-compliant deployment).
- Azure Application Insights (OpenTelemetry): application health – requests, dependencies (Azure OpenAI,
  AI Search, Blob, Document Intelligence, crawled sites), exceptions, and custom events such as chat_turn.
  Rule: telemetry NEVER contains message text, document contents, names, emails or patient codes.
Both are no-ops when not configured.
"""
from __future__ import annotations

import atexit
import contextlib
import logging
import os
from typing import Any

from medassist.config import get_settings

log = logging.getLogger(__name__)
_events = logging.getLogger("medassist.events")
_telemetry_on = False

# Outgoing calls whose URLs carry user input (the place a patient searched for) are not recorded.
EXCLUDED_DEPENDENCY_URLS = "atlas.microsoft.com"


# ---------------- Langfuse ----------------
REDACTED = "[redacted]"


def redact(*, data: Any, **_: Any) -> Any:
    """Langfuse mask: every piece of text becomes "[redacted]"; structure, numbers and booleans stay."""
    if isinstance(data, str):
        return REDACTED if data else data
    if isinstance(data, dict):
        return {k: redact(data=v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [redact(data=v) for v in data]
    if isinstance(data, (int, float, bool)) or data is None:
        return data
    return REDACTED


_langfuse_client = None


def _langfuse():
    """The Langfuse client (v3+), created once with the mask in place, or None when off or not installed."""
    global _langfuse_client
    s = get_settings()
    if not s.langfuse_enabled:
        return None
    if _langfuse_client is None:
        try:
            from langfuse import Langfuse
        except ImportError:
            log.warning("langfuse not installed; tracing disabled")
            return None
        _langfuse_client = Langfuse(public_key=s.langfuse_public_key, secret_key=s.langfuse_secret_key,
                                    host=s.langfuse_host, mask=None if s.langfuse_capture_content else redact)
    return _langfuse_client


def run_config(*, session_id: str, user_id: str, tags: list[str], run_name: str) -> dict:
    """LangChain/LangGraph RunnableConfig with Langfuse metadata attached.

    `user_id` should be the pseudonymous patient code, never a name or email. Each call gets its own trace id,
    so a score (see `score_trace`) can be attached to that one trace.
    """
    cfg: dict = {
        "run_name": run_name,
        "metadata": {"langfuse_session_id": session_id, "langfuse_user_id": user_id, "langfuse_tags": tags},
        "tags": tags,
    }
    client = _langfuse()
    if client is not None:
        try:
            from langfuse.langchain import CallbackHandler

            trace_id = client.create_trace_id()
            cfg["callbacks"] = [CallbackHandler(public_key=get_settings().langfuse_public_key,
                                                trace_context={"trace_id": trace_id})]
            cfg["metadata"]["langfuse_trace_id"] = trace_id
        except Exception as exc:  # tracing must never stop a chat
            log.warning("Langfuse tracing disabled: %s", exc)
    return cfg


def follow_up_config(config: dict | None, run_name: str) -> dict:
    """A fresh config for work that runs after the turn has finished (in the background), traced on the same Langfuse
    trace. The turn's own callbacks are not reused: their run has already ended."""
    metadata = dict((config or {}).get("metadata") or {})
    cfg: dict = {"run_name": run_name, "metadata": {k: v for k, v in metadata.items() if k.startswith("langfuse_")},
                 "tags": list((config or {}).get("tags") or [])}
    trace_id = metadata.get("langfuse_trace_id")
    if trace_id and _langfuse() is not None:
        try:
            from langfuse.langchain import CallbackHandler

            cfg["callbacks"] = [CallbackHandler(public_key=get_settings().langfuse_public_key,
                                                trace_context={"trace_id": trace_id})]
        except Exception as exc:  # tracing must never stop the memory step
            log.warning("Langfuse tracing disabled for %s: %s", run_name, exc)
    return cfg


def score_trace(cfg: dict, name: str, value: float, comment: str = "") -> None:
    """Attach a numeric score to the trace of `cfg` (from run_config). No-op when tracing is off."""
    trace_id = (cfg.get("metadata") or {}).get("langfuse_trace_id")
    client = _langfuse()
    if not trace_id or client is None:
        return
    try:
        client.create_score(name=name, value=value, trace_id=trace_id, data_type="NUMERIC", comment=comment or None)
    except Exception as exc:
        log.warning("Langfuse score failed: %s", exc)


# ---------------- Application Insights ----------------
def init_telemetry(role: str = "web") -> bool:
    """Configure Azure Monitor once per process. `role` becomes the cloud role name (web | kb-job)."""
    global _telemetry_on
    s = get_settings()
    if _telemetry_on or not s.appinsights_enabled:
        return _telemetry_on
    os.environ.setdefault("OTEL_SERVICE_NAME", f"{s.otel_service_name}-{role}")
    os.environ.setdefault("OTEL_PYTHON_REQUESTS_EXCLUDED_URLS", EXCLUDED_DEPENDENCY_URLS)
    os.environ.setdefault("OTEL_PYTHON_URLLIB3_EXCLUDED_URLS", EXCLUDED_DEPENDENCY_URLS)
    try:
        from azure.monitor.opentelemetry import configure_azure_monitor

        configure_azure_monitor(
            connection_string=s.applicationinsights_connection_string,
            logger_name="medassist",  # only our loggers are exported, not third-party libraries
            # Live Metrics uses a separate QuickPulse endpoint and can time out on restricted networks.
            # Regular Application Insights traces, metrics, logs, and custom events remain enabled.
            enable_live_metrics=False,
        )
    except Exception as exc:  # telemetry must never break the app
        log.warning("Application Insights not initialised: %s", exc)
        return False
    logging.getLogger("medassist").setLevel(logging.INFO)
    quiet_library_logs()
    _telemetry_on = True
    # atexit runs callbacks in reverse order, so this flushes before logging.shutdown() reaches the OTel
    # handler (which would otherwise fail with "can't create new thread at interpreter shutdown" on Ctrl+C).
    atexit.register(shutdown_telemetry)
    return True


# Libraries that log every HTTP request/response at INFO (Azure SDK pipeline, exporters, httpx).
NOISY_LOGGERS = ("azure", "azure.core.pipeline.policies.http_logging_policy", "azure.monitor.opentelemetry",
                 "httpx", "httpx2", "httpcore", "openai", "urllib3", "opentelemetry", "trafilatura", "chromadb")

# The exporter retries in the background when its Azure DNS endpoint is unavailable.
# Keep actual exporter errors, but do not flood the Streamlit console with retry warnings.
EXPORTER_RETRY_LOGGER = "azure.monitor.opentelemetry.exporter.export._base"


def quiet_library_logs(level: int = logging.WARNING) -> None:
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(level)
    logging.getLogger(EXPORTER_RETRY_LOGGER).setLevel(logging.ERROR)


def shutdown_telemetry() -> None:
    """Flush and close telemetry while the interpreter is still alive.

    Without this, logging's own atexit flush reaches the OpenTelemetry handler after Python has started
    shutting down and fails with "can't create new thread at interpreter shutdown". Scripts call this last.
    """
    global _telemetry_on
    if _langfuse_client is not None:
        with contextlib.suppress(Exception):
            _langfuse_client.flush()
    if not _telemetry_on:
        return
    try:
        from opentelemetry import metrics, trace
        from opentelemetry._logs import get_logger_provider

        for provider in (trace.get_tracer_provider(), metrics.get_meter_provider(), get_logger_provider()):
            for method in ("force_flush", "shutdown"):
                fn = getattr(provider, method, None)
                if fn:
                    with contextlib.suppress(Exception):
                        fn()
    except Exception as exc:
        log.debug("Telemetry shutdown: %s", exc)
    for name in ("", "medassist"):  # detach OTel handlers so logging.shutdown() has nothing left to flush
        lg = logging.getLogger(name)
        for h in list(lg.handlers):
            if type(h).__module__.startswith("opentelemetry"):
                lg.removeHandler(h)
    _telemetry_on = False


def _clean(dims: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in dims.items() if isinstance(v, (str, int, float, bool)) and v is not None}


def track(event: str, **dims: Any) -> None:
    """Custom event → Application Insights customEvents (dimensions must be non-identifying)."""
    if not _telemetry_on:
        return
    _events.info(event, extra={"microsoft.custom_event.name": event, **_clean(dims)})


def span(name: str, **attrs: Any):
    """OpenTelemetry span (shows as a dependency/operation in App Insights); no-op when disabled."""
    if not _telemetry_on:
        return contextlib.nullcontext()
    from opentelemetry import trace

    return trace.get_tracer("medassist").start_as_current_span(name, attributes=_clean(attrs))
