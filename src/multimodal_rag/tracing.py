"""Optional Langfuse tracing -- entirely opt-in, no code path requires it.

Never sends data to the public Langfuse Cloud by default -- not gated on
allow_external alone, since "this profile may call our own company's
external AI gateway" and "this profile may hand a third party's cloud
our real query/answer content" are different questions with different
answers. Tracing only activates once LANGFUSE_HOST is set explicitly;
the public cloud (cloud.langfuse.com and its regional variants) needs a
SECOND, separate opt-in on top of that -- LANGFUSE_ALLOW_CLOUD_HOST=true
-- for the rare, deliberate case where the cloud is genuinely fine (e.g.
a personal dev machine with no confidential documents). Even with that
opt-in, an air-gapped profile (allow_external=False) still refuses it,
same as any other external host -- the cloud opt-in only removes the
cloud-specific block, not the general one.

Deliberately NOT wired through litellm's own `success_callback =
["langfuse"]` integration. litellm==1.85.0 (pinned deliberately, see
config.py) only declares compatibility with the OLD v2 langfuse client
(`langfuse==2.59.7`), which itself pins `wrapt<2.0` -- directly
incompatible with `unstructured[pdf]`'s `wrapt>=2.1.1` requirement,
already a hard dependency for document ingestion. Confirmed by direct
inspection, not assumption: litellm's LangfuseLogger does
`langfuse.version.__version__`, a module that doesn't even exist in the
modern (4.x, OpenTelemetry-based) client this project actually installs.
So this module instruments `litellm.completion()` calls manually instead,
using the v4 client directly.

Nesting: langfuse v4's `start_as_current_observation()` nests
automatically via OpenTelemetry's own context propagation (contextvars
under the hood), which is also what lets it survive the
`run_in_threadpool` boundary FastAPI uses to call the (synchronous) agent
code -- no manual trace_id threading through LLMProvider's interface is
needed, and no existing test's fake LLMProvider needs to change at all.

Every actual call into the Langfuse SDK in this file is wrapped
defensively: "not configured" (get_langfuse_client() returns None) was
always a no-op, but "configured, then failing mid-request" (host
unreachable, service down, a network blip) was not fully covered before
-- a Langfuse hiccup could otherwise have broken a real, already-
successful query. Every function here is safe to call whether or not
Langfuse is reachable, full stop.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Literal
from urllib.parse import urlparse

import litellm
from langfuse import Langfuse, ObservationTypeLiteral, propagate_attributes
from langfuse.model import TemplateParser

from .config import get_settings
from .privacy_guard import ExternalCallBlockedError, enforce_privacy_guard

_TIMEOUT_SECONDS = 10
"""Explicit, not the SDK default -- this project has already been burned
more than once this session by a call with no bounded timeout hanging for
hours; better to fail visibly than silently stall a request."""

_LANGFUSE_CLOUD_HOSTS = {"cloud.langfuse.com", "us.cloud.langfuse.com", "eu.cloud.langfuse.com"}
"""Blocked by default, regardless of allow_external -- allow_external is
this project's "is this profile permitted to call ANY external service"
switch, true on a normal company laptop since it needs to reach the
company's own external LLM gateway. That is a completely different
question from "may this specific data (real user questions/answers/
retrieved content) be sent to a third-party's cloud," which must stay no
even when the first answer is yes, UNLESS settings.langfuse_allow_cloud_host
is also explicitly set -- the deliberate, separate opt-in for the rare
case where the cloud genuinely is fine (see config.py). Even then,
allow_external=False (an air-gapped profile) still wins: the cloud
opt-in only lifts the cloud-specific block, not the general external-
host guard below.
"""

_logger = logging.getLogger(__name__)

Level = Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"]

_model_call_label: ContextVar[str | None] = ContextVar("model_call_label", default=None)
"""What the next model call is FOR ("plan searches", "check answer"). Set by
labelled_model_call() around a provider call, read by traced_generation() --
so a call shows up once, under a name a person understands, instead of a
generic "generate" generation nested inside a second wrapper span that
repeated the same prompt."""


def _safe_enter(context_manager: Any) -> bool:
    """Best-effort `__enter__` -- returns whether it actually succeeded,
    so a caller can skip the matching `__exit__` if not. Never raises:
    a context manager that fails to open (e.g. the SDK doing something
    network-bound on entry) must not be able to take a real request
    down with it.
    """
    try:
        context_manager.__enter__()
        return True
    except Exception:
        _logger.warning("Langfuse tracing failed to start; continuing without it.", exc_info=True)
        return False


def _safe_exit(context_manager: Any) -> None:
    """Best-effort `__exit__`, for a context manager `_safe_enter` already
    confirmed was opened. Never raises -- a failure closing a span must
    never surface after the real work it wrapped already completed
    (successfully or not).
    """
    try:
        context_manager.__exit__(None, None, None)
    except Exception:
        _logger.warning("Langfuse tracing failed to close cleanly.", exc_info=True)


@lru_cache(maxsize=1)
def get_langfuse_client() -> Langfuse | None:
    """None when tracing isn't configured (the default) -- every other
    function in this module treats that as "do nothing," never an error.
    Cached so the client (and its background export thread) is
    constructed once per process, not once per query.
    """
    settings = get_settings()
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        return None

    # No silent default to the public cloud -- a host must be given
    # explicitly, in full, by whoever configures this. The SDK itself
    # defaults an unset host to "https://cloud.langfuse.com"; that
    # default is refused here, not inherited, so tracing simply stays off
    # until someone deliberately points it at a real (ideally
    # self-hosted, internal) address.
    host = settings.langfuse_host
    if not host:
        _logger.warning(
            "Langfuse tracing disabled: LANGFUSE_PUBLIC_KEY/SECRET_KEY are set but "
            "LANGFUSE_HOST is not. Refusing to default to the public Langfuse Cloud -- "
            "set LANGFUSE_HOST explicitly (a self-hosted instance) to enable tracing."
        )
        return None

    hostname = urlparse(host).hostname
    is_cloud_host = hostname is not None and hostname.lower() in _LANGFUSE_CLOUD_HOSTS
    if is_cloud_host and not settings.langfuse_allow_cloud_host:
        _logger.warning(
            "Langfuse tracing disabled: LANGFUSE_HOST=%r points at the public Langfuse "
            "Cloud, which this project refuses to send data to by default, regardless of "
            "allow_external -- real query/answer/retrieved content is not something to "
            "hand to a third party without a deliberate decision to do so. Point "
            "LANGFUSE_HOST at a self-hosted instance instead, or set "
            "LANGFUSE_ALLOW_CLOUD_HOST=true if you've made that call for this "
            "environment specifically.",
            host,
        )
        return None

    try:
        enforce_privacy_guard(host, settings.allow_external)
    except ExternalCallBlockedError:
        # Tracing is a nice-to-have, never a reason to break every query
        # -- but silently disabling it would leave a developer wondering
        # why traces never show up. Logged loudly, disabled quietly.
        _logger.warning(
            "Langfuse tracing disabled: allow_external=False and %r is not a "
            "local/internal host. Point LANGFUSE_HOST at a self-hosted instance "
            "on this network, or leave LANGFUSE_PUBLIC_KEY/SECRET_KEY unset.",
            host,
        )
        return None

    try:
        return Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=host,
            timeout=_TIMEOUT_SECONDS,
        )
    except Exception:
        # Caught, not just fail-soft-by-convention: this is @lru_cache'd,
        # and lru_cache does NOT cache a raised exception -- an unguarded
        # failure here would retry (and fail) on every single request
        # forever, once Langfuse is configured but unreachable. Returning
        # None instead is what actually gets cached, so this constructor
        # runs at most once per process even when it fails.
        _logger.warning(
            "Langfuse tracing disabled: failed to construct a client for host %r.",
            host,
            exc_info=True,
        )
        return None


@contextmanager
def traced_query(
    conversation_id: str,
    query_id: str,
    question: str,
    metadata_filter: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Wraps one /query call as its own trace, grouped into a session per
    conversation -- every turn of a conversation becomes its own trace,
    all visible together under one session in the Langfuse UI. Yields
    the span (or None -- see below) so the caller can attach the final
    answer once it's known, via update_span_output(span, answer); this
    span's own `input` is set eagerly to `question`, since that's
    already known when the query starts.

    `metadata_filter`, if given, is the caller's tags/author/date-range
    "Filters" panel selection for this turn (see
    api.schemas.MetadataFilterRequest) -- attached to the trace's own
    metadata so it's visible at a glance in the Langfuse UI which filter
    (if any) narrowed this specific question's retrieval, without having
    to cross-reference the request that produced the trace.

    A no-op (yields None) if tracing isn't configured OR if opening the
    trace fails for any reason -- either way, the wrapped query still
    runs normally.
    """
    client = get_langfuse_client()
    if client is None:
        yield None
        return

    attrs_cm = propagate_attributes(session_id=conversation_id, trace_name="query")
    if not _safe_enter(attrs_cm):
        yield None
        return

    span_cm = client.start_as_current_observation(
        name="query",
        as_type="span",
        input=question,
        metadata={"query_id": query_id, "metadata_filter": metadata_filter},
    )
    try:
        span = span_cm.__enter__()
    except Exception:
        _logger.warning("Langfuse tracing failed to start; continuing without it.", exc_info=True)
        _safe_exit(attrs_cm)
        yield None
        return
    try:
        yield span
    finally:
        _safe_exit(span_cm)
        _safe_exit(attrs_cm)


@contextmanager
def traced_span(
    name: str,
    *,
    as_type: ObservationTypeLiteral = "span",
    input: Any = None,
    metadata: dict[str, Any] | None = None,
    level: Level | None = None,
) -> Iterator[Any]:
    """Generic child observation -- nests under whatever's currently
    active (a `traced_query` trace, another `traced_span`, etc.). This
    is what gives retrieval real per-step timing: Retriever.retrieve()
    (retrieval/retriever.py) wraps its actual embedder/vector-search/
    keyword-search/reranker calls in one of these each, so their
    durations are real measurements, not estimates from a callback that
    fires after the fact (the previous approach here, log_search_event,
    which this superseded -- an event has no start time to measure a
    duration against).

    `as_type` should be one of Langfuse's real observation types where
    one fits -- "embedding" for an embedding call, "retriever" for a
    retrieval step -- so the UI renders it meaningfully rather than as
    an undifferentiated generic span.

    Same safety contract as traced_generation: yields None (a no-op) if
    tracing isn't configured or opening the observation fails for any
    reason, so callers don't need to branch on whether tracing is on.
    """
    client = get_langfuse_client()
    if client is None:
        yield None
        return

    # The SDK statically overloads this method per literal as_type value,
    # which a genuinely generic wrapper (as_type passed in as a variable,
    # not a literal at each call site's source line) can never satisfy --
    # every concrete call in this codebase passes a real literal, so this
    # is a real typing limitation of wrapping an overloaded API, not a
    # masked bug.
    extra: dict[str, Any] = {"level": level} if level is not None else {}
    span_cm = client.start_as_current_observation(
        name=name,
        as_type=as_type,  # type: ignore[arg-type]
        input=input,
        metadata=metadata,
        **extra,
    )
    try:
        observation = span_cm.__enter__()
    except Exception:
        _logger.warning("Langfuse tracing failed to start; continuing without it.", exc_info=True)
        yield None
        return
    try:
        yield observation
    finally:
        _safe_exit(span_cm)


def update_span_output(observation: Any, output: Any) -> None:
    """Best-effort: attaches `output` to an in-flight span/observation
    (see traced_span), once it's known. A no-op if `observation` is
    None. Never raises -- a Langfuse hiccup here must not be able to
    take down real work that already completed.
    """
    if observation is None:
        return
    try:
        observation.update(output=output)
    except Exception:
        _logger.warning("Langfuse span-output logging failed; continuing.", exc_info=True)


def update_span(
    observation: Any,
    *,
    output: Any = None,
    level: Level | None = None,
    status_message: str | None = None,
    metadata: dict[str, Any] | None = None,
    usage_details: dict[str, int] | None = None,
) -> None:
    """update_span_output plus a level and a one-line status: WARNING marks a
    step a reader should notice (an answer rejected, a question escalated),
    and Langfuse shows the status message next to the step's name. Same
    contract: a no-op on None, never raises."""
    if observation is None:
        return
    fields: dict[str, Any] = {
        k: v
        for k, v in {
            "output": output,
            "level": level,
            "status_message": status_message,
            "metadata": metadata,
            "usage_details": usage_details,
        }.items()
        if v is not None
    }
    try:
        observation.update(**fields)
    except Exception:
        _logger.warning("Langfuse span update failed; continuing.", exc_info=True)


@contextmanager
def trace_attributes(
    *,
    session_id: str | None = None,
    tags: list[str] | None = None,
    trace_name: str | None = None,
) -> Iterator[None]:
    """Session, tags and name for the trace opened inside this block -- e.g.
    one Langfuse session per evaluation run, grouping its dossier traces.
    A no-op when tracing is off; never raises."""
    if get_langfuse_client() is None:
        yield
        return
    attrs_cm = propagate_attributes(session_id=session_id, tags=tags, trace_name=trace_name)
    entered = _safe_enter(attrs_cm)
    try:
        yield
    finally:
        if entered:
            _safe_exit(attrs_cm)


@contextmanager
def labelled_model_call(label: str) -> Iterator[None]:
    """Names the model call(s) made inside this block (see _model_call_label)."""
    token = _model_call_label.set(label)
    try:
        yield
    finally:
        _model_call_label.reset(token)


def start_detached_span(name: str, input: Any = None, metadata: Any = None) -> Any:
    """A span under the current one that is NOT made current and stays open
    until end_span() -- for something that outlives one function call, such
    as one question's work across several graph nodes. Children are added
    with child_span(). Returns None when tracing is off or opening fails."""
    client = get_langfuse_client()
    if client is None:
        return None
    try:
        return client.start_observation(name=name, as_type="span", input=input, metadata=metadata)
    except Exception:
        _logger.warning("Langfuse tracing failed to start; continuing without it.", exc_info=True)
        return None


@contextmanager
def child_span(parent: Any, name: str, *, input: Any = None) -> Iterator[Any]:
    """Like traced_span, but nested under `parent` (a detached span) rather
    than under whatever is current; it IS current while the block runs, so
    model calls and searches inside it nest under it. With parent None it
    falls back to traced_span."""
    if parent is None:
        with traced_span(name, input=input) as span:
            yield span
        return
    try:
        span_cm = parent.start_as_current_observation(name=name, as_type="span", input=input)
        observation = span_cm.__enter__()
    except Exception:
        _logger.warning("Langfuse tracing failed to start; continuing without it.", exc_info=True)
        yield None
        return
    try:
        yield observation
    finally:
        _safe_exit(span_cm)


def end_span(observation: Any, **update: Any) -> None:
    """Closes a detached span, after an optional update_span(...)."""
    if observation is None:
        return
    if update:
        update_span(observation, **update)
    try:
        observation.end()
    except Exception:
        _logger.warning("Langfuse span end failed; continuing.", exc_info=True)


def observation_ids(observation: Any) -> tuple[str, str] | None:
    """(trace_id, observation_id) of a live span, for scoring it later."""
    try:
        return str(observation.trace_id), str(observation.id)
    except Exception:
        return None


def score_observation(
    trace_id: str,
    observation_id: str | None,
    name: str,
    value: float | str,
    comment: str | None = None,
    data_type: Literal["NUMERIC", "CATEGORICAL", "BOOLEAN"] | None = None,
) -> None:
    """Attaches a score to an observation that has already ended -- e.g. the
    grader's verdict on one question, computed after the run finished.
    No-op when tracing is off; never raises."""
    client = get_langfuse_client()
    if client is None:
        return
    try:
        if isinstance(value, str):
            client.create_score(
                trace_id=trace_id,
                observation_id=observation_id,
                name=name,
                value=value,
                comment=comment,
                data_type="CATEGORICAL",
            )
        else:
            client.create_score(
                trace_id=trace_id,
                observation_id=observation_id,
                name=name,
                value=value,
                comment=comment,
                data_type="BOOLEAN" if data_type == "BOOLEAN" else "NUMERIC",
            )
    except Exception:
        _logger.warning("Langfuse score failed; continuing.", exc_info=True)


def update_span_score(
    observation: Any, name: str, value: float, comment: str | None = None
) -> None:
    """Best-effort: attaches a score (e.g. an LLM-as-judge verdict) to an
    in-flight span/observation (see traced_span), while it's still open --
    the SDK's own create_score accepts a bare trace_id/observation_id and
    could in principle score a span after the fact, but nothing in this
    codebase threads those ids anywhere a later call could reach, so every
    caller here scores its own observation before exiting. Same contract
    as update_span_output: a no-op if `observation` is None, never raises.
    """
    if observation is None:
        return
    try:
        observation.score(name=name, value=value, comment=comment)
    except Exception:
        _logger.warning("Langfuse span-score logging failed; continuing.", exc_info=True)


def _generation_name(default: str) -> str:
    label = _model_call_label.get()
    return f"model · {label}" if label else default


@contextmanager
def traced_generation(name: str, model: str, messages: list[dict[str, Any]]) -> Iterator[Any]:
    """Wraps one litellm.completion() call as a generation observation,
    plus the actual prompt as `input` (visible in the Langfuse UI).
    Yields None (a no-op)
    if tracing isn't configured OR if opening the observation fails for
    any reason -- callers don't need to branch on whether tracing is on;
    they just need to treat None as "nothing to attach a result to" (see
    record_generation_result).
    """
    client = get_langfuse_client()
    if client is None:
        yield None
        return

    span_cm = client.start_as_current_observation(
        name=_generation_name(name), as_type="generation", model=model, input=messages
    )
    try:
        generation = span_cm.__enter__()
    except Exception:
        _logger.warning("Langfuse tracing failed to start; continuing without it.", exc_info=True)
        yield None
        return
    try:
        yield generation
    finally:
        _safe_exit(span_cm)


def record_generation_result(generation: Any, response: Any, output: Any) -> None:
    """Attaches output/usage/cost to an in-flight generation observation,
    once the completion response is available. A no-op if `generation` is
    None (see traced_generation). Cost lookup is fail-soft on its own: an
    unrecognized/custom model just means no cost attached, not a broken
    trace -- same "nice-to-have, never blocks the real thing" precedent
    as generation/title.py's generate_title(). The `.update()` call
    itself is wrapped too -- this runs right after a real, successful LLM
    response comes back, and a Langfuse hiccup here must not be able to
    take that already-obtained answer down with it.
    """
    if generation is None:
        return
    usage = getattr(response, "usage", None)
    usage_details = (
        {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        }
        if usage is not None
        else None
    )
    try:
        cost = litellm.completion_cost(completion_response=response)
    except Exception:
        cost = None
    try:
        generation.update(
            output=output,
            usage_details=usage_details,
            cost_details={"total": cost} if cost is not None else None,
        )
    except Exception:
        _logger.warning("Langfuse generation-result logging failed; continuing.", exc_info=True)


def get_rendered_prompt(prompt_name: str, fallback_template: str, **variables: Any) -> str:
    """Renders the prompt named `prompt_name` with `variables`, fetching
    its current "production"-labeled version from Langfuse if
    configured -- auto-seeding it from `fallback_template` the first
    time this name is seen, so a prompt gets real version history (and
    a UI to edit it from) the moment Langfuse is turned on, with no
    manual setup step. Falls back to compiling `fallback_template`
    itself whenever Langfuse isn't configured, or the fetch/seed fails
    for any reason -- never raises, same contract as every other
    function in this module: a broken optional integration must not be
    able to block real work.

    Both parameters are named with a prefix, not just `name`/`fallback`,
    specifically so they can never collide with a real template
    variable passed in `**variables` -- `name` is an entirely plausible
    one or a prompt to actually need.

    `fallback_template` (and every prompt passed through here) uses
    Langfuse's own {{variable}} syntax, not Python's str.format() -- the
    one templating convention a prompt needs regardless of whether it's
    actually served from Langfuse or from this fallback, so editing one
    in the Langfuse UI later behaves identically to the code's own
    default. TemplateParser (langfuse.model) is what both paths below
    compile through, so there is exactly one implementation of that
    syntax, not two that could quietly drift apart.
    """
    client = get_langfuse_client()
    if client is None or get_settings().prompt_source == "code":
        return TemplateParser.compile_template(fallback_template, variables)
    try:
        prompt = client.get_prompt(prompt_name, label="production", fallback=fallback_template)
    except Exception:
        _logger.warning(
            "Langfuse prompt fetch failed for %r; using the built-in default.",
            prompt_name,
            exc_info=True,
        )
        return TemplateParser.compile_template(fallback_template, variables)
    if prompt.is_fallback:
        try:
            client.create_prompt(name=prompt_name, prompt=fallback_template, labels=["production"])
        except Exception:
            _logger.warning(
                "Langfuse prompt seeding failed for %r; continuing.", prompt_name, exc_info=True
            )
    elif prompt.prompt != fallback_template and prompt_name not in _drift_warned:
        # Either someone edited it in the UI (fine) or the code changed after
        # the first seed (then the code change is silently NOT in effect).
        _drift_warned.add(prompt_name)
        _logger.warning(
            "Langfuse prompt %r differs from the code's version; the Langfuse version is "
            "used. If the code changed since it was seeded, that change is not in effect "
            "(set PROMPT_SOURCE=code, or publish the new text in Langfuse).",
            prompt_name,
        )
    return prompt.compile(**variables)


_drift_warned: set[str] = set()


_pydantic_ai_instrumented = False


def enable_pydantic_ai_instrumentation() -> bool:
    """Sends every Pydantic AI agent's OpenTelemetry spans to Langfuse: one
    span per agent run, per model request (full messages, including any
    thinking/reasoning parts the model returns) and per tool call (arguments
    and returned content). No exporter wiring is needed -- the Langfuse
    client registers itself as the global OTel tracer provider, Pydantic AI
    instruments against that global provider by default, and Langfuse's
    span filter already allow-lists the "pydantic-ai" scope. Because both
    share one OTel context, an agent's spans nest under whatever
    traced_span is open (a graph node, a comparison run).

    Returns whether instrumentation is on. Idempotent; a no-op when Langfuse
    isn't configured -- same opt-in rule as everything else in this module.
    """
    global _pydantic_ai_instrumented
    if _pydantic_ai_instrumented:
        return True
    if get_langfuse_client() is None:
        return False
    try:
        from pydantic_ai import Agent, InstrumentationSettings

        Agent.instrument_all(InstrumentationSettings(include_content=True))
    except Exception:
        _logger.warning("Pydantic AI instrumentation failed; continuing without it.", exc_info=True)
        return False
    _pydantic_ai_instrumented = True
    return True
