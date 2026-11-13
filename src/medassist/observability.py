"""Observability.

- Langfuse: LLM traces (prompts, retrieved context, answers) for evaluation. Contains medical content, so it is
  keyed by the pseudonymous patient code and should run in a data-residency-compliant deployment.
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
def _handler():
    s = get_settings()
    if not s.langfuse_enabled:
        return None
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", s.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", s.langfuse_secret_key)
    os.environ.setdefault("LANGFUSE_HOST", s.langfuse_host)
    try:  # Langfuse v3
        from langfuse.langchain import CallbackHandler
    except ImportError:  # Langfuse v2
        try:
            from langfuse.callback import CallbackHandler
        except ImportError:
            log.warning("langfuse not installed; tracing disabled")
            return None
    return CallbackHandler()


def run_config(*, session_id: str, user_id: str, tags: list[str], run_name: str) -> dict:
    """LangChain/LangGraph RunnableConfig with Langfuse metadata attached.

    `user_id` should be the pseudonymous patient code, never a name or email.
    """
    cfg: dict = {
        "run_name": run_name,
        "metadata": {"langfuse_session_id": session_id, "langfuse_user_id": user_id, "langfuse_tags": tags},
        "tags": tags,
    }
    handler = _handler()
    if handler is not None:
        cfg["callbacks"] = [handler]
    return cfg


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
