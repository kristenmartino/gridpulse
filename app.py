"""
GridPulse — Energy Demand Forecasting Dashboard.

Entry point for the Dash application. Sets up:
- Structured logging via observability module
- Dash app with Bootstrap DARKLY theme
- Custom CSS (assets/custom.css loaded automatically)
- Main layout from components.layout
- All callbacks from components.callbacks
- Health check + metrics endpoints for Cloud Run
- Request logging middleware

Run:
    python app.py
    gunicorn app:server --bind :8080 --workers 2 --timeout 300
"""

import os

from dotenv import load_dotenv

# Load .env file before any other imports that use environment variables
load_dotenv()

# Configure observability FIRST (before any other imports that use structlog)
from observability import add_request_logging, configure_logging  # noqa: E402

configure_logging()

import dash  # noqa: E402
import dash_bootstrap_components as dbc  # noqa: E402
import structlog  # noqa: E402
from flask import Flask, jsonify, request  # noqa: E402
from flask_compress import Compress  # noqa: E402

log = structlog.get_logger()

# Flask server (needed for gunicorn and health/metrics endpoints)
server = Flask(__name__)
server.secret_key = os.getenv("FLASK_SECRET_KEY", os.urandom(32).hex())

# Gzip responses larger than 500 bytes. Plotly figure JSON sent on every
# callback round-trip is the dominant wire-size win — typical figure
# payload is 30-80 KB pre-compression and compresses to roughly 10-25 KB
# (60-70% reduction). The 500-byte floor keeps the encoding overhead
# off small responses (health checks, dependency manifests, etc.).
Compress(server)
server.config["COMPRESS_MIN_SIZE"] = 500

# Cap request-body size so an unbounded POST can't buffer into a 4Gi worker
# (OOM amplifier). Flask returns 413 past this. The API is GET-only and Dash
# callbacks POST small JSON, so MAX_REQUEST_BYTES (2 MiB default) is headroom. (#253)
from config import MAX_REQUEST_BYTES  # noqa: E402

server.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES

# Add request logging middleware
add_request_logging(server)


# Asset / callback cache headers. Dash's built-in fingerprinting
# (``?v={hash}`` query suffix on /assets/ requests) makes 1-year
# immutable caching safe — content changes always rotate the hash.
# Callback responses (``/_dash-update-component``) are dynamic and
# must not cache. The ``/health`` and ``/metrics`` endpoints don't
# benefit from caching either way; leave their default behavior alone.
@server.after_request
def _set_cache_headers(response):
    path = request.path
    # Gated on 200: this used to stamp the 1-year immutable header on ANY
    # /assets/ response, so a typo'd asset path had its 404 pinned for a year
    # in every browser and intermediary that saw it.
    if path.startswith("/assets/") and response.status_code == 200:
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    elif path.startswith("/_dash-update-component") or path == "/_dash-dependencies":
        response.headers["Cache-Control"] = "no-cache"
    return response


# Dash app
app = dash.Dash(
    __name__,
    server=server,
    external_stylesheets=[dbc.themes.DARKLY],
    suppress_callback_exceptions=True,
    # Descriptive rather than just the wordmark: this is the <title> a search
    # result shows, and "GridPulse" alone says nothing to someone who has not
    # heard of it (Bing URL Inspection flagged it as too short, 2026-08-12).
    # Deliberately NOT the same as /about's title — that page is *about* the
    # platform, this one *is* it, and two near-identical titles compete.
    title="GridPulse — live US electricity demand forecasts",
    update_title="Loading...",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)


@server.errorhandler(dash.exceptions.DependencyException)
def _unknown_component_asset(exc):
    """Answer a request for a nonexistent Dash bundle with 404, not 500.

    Dash raises on any ``/_dash-component-suites/`` path it did not register,
    which Flask turns into a 500. A client enumerating dcc locale files sent 138
    of them in one burst on 2026-11-29, 12-06 and 12-16, each time tripping the
    "web service sustained 5xx" alert (threshold 25) with nothing wrong.
    """
    if not request.path.startswith("/_dash-component-suites/"):
        raise exc
    log.warning("unknown_component_asset", path=request.path)
    return "Not found", 404


# Google Analytics (GA4)
# Preconnect hints sit at the top of <head> so the TCP/TLS handshake to
# fonts.googleapis.com, fonts.gstatic.com, and googletagmanager.com starts
# in parallel with the rest of HTML parsing — saves 100–200ms of RTT on
# cold loads. fonts.gstatic.com requires crossorigin since the @font-face
# request itself is anonymous CORS.
#: NOTE: this is a template, not an f-string, and cannot become one — the
#: body contains {%metas%}, {%css%}, {%app_entry%}, {%config%}, {%scripts%}
#: and {%renderer%}, and `{` opens a replacement field. Absolute URLs are
#: substituted via the __BASE__ sentinel below.
_INDEX_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
  <head>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link rel="preconnect" href="https://www.googletagmanager.com">
    <script async src="https://www.googletagmanager.com/gtag/js?id=G-97LE6K3X9N"></script>
    <script>
      window.dataLayer = window.dataLayer || [];
      function gtag(){dataLayer.push(arguments);}
      gtag('js', new Date());
      gtag('config', 'G-97LE6K3X9N');
    </script>
    {%metas%}
    <title>{%title%}</title>
    <link rel="icon" type="image/svg+xml" href="/assets/favicon.svg">
    <link rel="alternate icon" type="image/x-icon" href="/assets/favicon.ico">
    <link rel="apple-touch-icon" sizes="180x180" href="/assets/apple-touch-icon.png">
    <link rel="mask-icon" href="/assets/favicon.svg" color="#3b82f6">
    <meta name="theme-color" content="#0a0a0b">
    <!-- content-language is superseded by <html lang="en"> above and is not
         needed by Google. Bing's URL Inspection still checks for it, and one
         obsolete line is cheaper than a permanent warning nobody reads. -->
    <meta http-equiv="content-language" content="en">
    <link rel="canonical" href="__BASE__/">
    <meta name="description" content="Compare reported electricity demand, weather-aware forecasts, and model error across 51 US balancing authorities.">
    <meta property="og:type" content="website">
    <meta property="og:url" content="__BASE__/">
    <meta property="og:title" content="GridPulse — Electricity demand forecasting">
    <meta property="og:description" content="Compare reported electricity demand, weather-aware forecasts, and model error across 51 US balancing authorities.">
    <meta property="og:image" content="__BASE__/assets/og-image.png">
    <meta property="og:image:width" content="1200">
    <meta property="og:image:height" content="630">
    <meta property="og:image:alt" content="GridPulse — Electricity demand forecasting">
    <meta name="twitter:card" content="summary_large_image">
    <meta name="twitter:title" content="GridPulse — Electricity demand forecasting">
    <meta name="twitter:description" content="Compare reported electricity demand, weather-aware forecasts, and model error across 51 US balancing authorities.">
    <meta name="twitter:image" content="__BASE__/assets/og-image.png">
    <script type="application/ld+json">
    {
      "@context": "https://schema.org",
      "@graph": [
        {
          "@type": "WebSite",
          "@id": "__BASE__/#website",
          "url": "__BASE__/",
          "name": "GridPulse",
          "description": "Weather-aware energy demand forecasting and grid visibility for 51 US balancing authorities.",
          "inLanguage": "en",
          "publisher": {"@id": "__BASE__/#person"}
        },
        {
          "@type": "Person",
          "@id": "__BASE__/#person",
          "name": "Kristen Martino",
          "url": "https://kristenmartino.ai",
          "sameAs": [
            "https://kristenmartino.ai",
            "https://www.linkedin.com/in/kristenmartino",
            "https://github.com/kristenmartino"
          ]
        }
      ]
    }
    </script>
    {%css%}
  </head>
  <body>
    <noscript>
      <h1>GridPulse — live US electricity demand forecasts</h1>
      <p>Weather-aware hourly demand forecasts for 51 US balancing
         authorities, with per-BA accuracy published in the open.</p>
      <nav aria-label="Site">
        <ul>
          <li><a href="/about">About GridPulse</a></li>
          <li><a href="/methodology">How GridPulse forecasts demand</a></li>
          <li><a href="/coverage">The 51 balancing authorities covered</a></li>
          <li><a href="/benchmark">Forecast benchmark</a></li>
        </ul>
      </nav>
      <p>GridPulse is an interactive dashboard and needs JavaScript. The
         pages above are static and work without it.</p>
    </noscript>
    {%app_entry%}
    <footer>{%config%}{%scripts%}{%renderer%}</footer>
  </body>
</html>"""

# The canonical tag on ``/`` is deliberately static. The C2 bookmark flow
# generates unbounded query-param variants (?region=&persona=&tab=&f.*=) of
# what is one page; a fixed canonical collapses that whole space to a single
# URL. Absolute, and built from PUBLIC_BASE_URL rather than the request host —
# the *.run.app origin serves identical content and must not self-canonicalize.
#
# og:image and twitter:image were RELATIVE until 2026-08-11, which meant every
# share of the production URL unfurled without a card on Facebook, LinkedIn,
# Slack and X. The Open Graph spec requires absolute URLs.
#
# The <noscript> nav is the only link out of this page that a non-rendering
# agent can see. app.layout is served as JSON from /_dash-layout and rendered
# client-side, so every href inside build_layout() is invisible to the
# Slack/LinkedIn/X unfurlers and to most LLM fetchers. Not cloaking: same
# links and same anchor text as the footer nav JS users get. It also fixes a
# real courtesy gap — a no-JS visitor previously got a blank page with no exit.
from config import PUBLIC_BASE_URL  # noqa: E402

app.index_string = _INDEX_TEMPLATE.replace("__BASE__", PUBLIC_BASE_URL)

# Layout
from components.layout import build_layout  # noqa: E402

app.layout = build_layout()

# Register all callbacks
from components.callbacks import register_callbacks  # noqa: E402

register_callbacks(app)

# ── Public read-only JSON API (v1, #250) ───────────────────────
# Thin blueprint over the same gridpulse:* Redis keys the web tier reads —
# no new data path, honors the web-tier I/O guardrail (Redis-only).
from api import api_v1  # noqa: E402

server.register_blueprint(api_v1)

# Marketing landing page at /about — static, portfolio-neutral, decoupled
# from Dash (see landing.py for the placement + cache rationale).
from landing import landing_bp  # noqa: E402

server.register_blueprint(landing_bp)

# Crawler surfaces: /robots.txt, /sitemap.xml, and a real 404.
#
# The guard is registered AFTER the blueprints so their routes already exist
# in the url_map when it starts asking which rule matched, and BEFORE
# _rate_limit_dash so scanner traffic short-circuits ahead of anything that
# touches Redis. It fires only on requests that matched Dash's <path:path>
# catch-all — i.e. that matched nothing else. See seo.py.
from seo import register_not_found_guard, seo_bp  # noqa: E402

server.register_blueprint(seo_bp)
register_not_found_guard(server, app)


# Per-IP rate limit on the Dash callback route (#253). ``/_dash-update-component``
# drives CPU-heavy Plotly figure generation against a small pool of request
# slots, so it's the strongest availability-DoS lever on the public surface.
# Enforced only in Redis-only mode (staging/prod); fails open on Redis error.
@server.before_request
def _rate_limit_dash():
    if request.path != "/_dash-update-component":
        return None
    from config import DASH_RATE_LIMIT_PER_MIN, rate_limit_active

    if not rate_limit_active():
        return None
    from ratelimit import caller_ip, check_rate_limit, is_exempt

    ip = caller_ip(request)
    if is_exempt(ip):
        return None
    result = check_rate_limit("dash", ip, DASH_RATE_LIMIT_PER_MIN)
    if result.allowed:
        return None
    log.warning("dash_rate_limited", ip=ip, limit=DASH_RATE_LIMIT_PER_MIN)
    resp = jsonify({"error": "rate_limited", "retry_after_seconds": result.retry_after})
    resp.status_code = 429
    resp.headers["Retry-After"] = str(result.retry_after)
    return resp


# ── Optional in-process precompute (development only) ─────────
# In staging/production the scoring + training Cloud Run Jobs own the
# pipeline, so PRECOMPUTE_ENABLED defaults to False (see config._ENV_DEFAULTS).
# Dev keeps an in-process trigger so contributors can run the app end-to-end
# without Cloud Run Jobs or a separate Redis populator. The trigger fires on
# the first HTTP request — not at import time — to avoid Python import-lock
# deadlocks with gunicorn's fork model.
from config import PRECOMPUTE_ENABLED  # noqa: E402

if PRECOMPUTE_ENABLED:
    import threading as _threading  # noqa: E402

    _precompute_triggered = False
    _precompute_lock = _threading.Lock()

    def _run_dev_scoring() -> None:
        """Invoke the scoring job in a background thread for dev startup."""
        try:
            from jobs.scoring_job import run as scoring_run

            scoring_run()
        except Exception:  # pragma: no cover — dev convenience only
            log.exception("dev_scoring_trigger_failed")

    @server.before_request
    def _trigger_precompute():
        global _precompute_triggered  # noqa: PLW0603
        if _precompute_triggered:
            return
        with _precompute_lock:
            if _precompute_triggered:
                return
            _precompute_triggered = True
        _threading.Thread(
            target=_run_dev_scoring,
            daemon=True,
            name="dev-scoring-trigger",
        ).start()


def _is_internal_caller(flask_request) -> bool:
    """True for a trusted internal caller — dev, or a source IP in
    ``METRICS_ALLOWED_IPS`` (spoof-resistant, rightmost XFF hop; P2-52).
    Entries may be exact IPs or CIDR prefixes (e.g. a ``/64`` for a rotating
    residential IPv6; #253).

    Gates the detailed ``/health`` body and the ``/metrics`` endpoint so an
    unauthenticated caller can't read internal state (#253).
    """
    if os.getenv("ENVIRONMENT", "development") == "development":
        return True
    from observability import ip_in_allowlist, untrusted_client_ip

    allowed = os.getenv("METRICS_ALLOWED_IPS", "127.0.0.1,::1").split(",")
    remote = untrusted_client_ip(
        flask_request.headers.get("X-Forwarded-For"), flask_request.remote_addr
    )
    return ip_in_allowlist(remote, allowed)


# ── Health check for Cloud Run ─────────────────────────────────
@server.route("/health")
def health():
    """Health endpoint (PR-G3 / #147).

    Always HTTP 200 — health is carried in the ``status`` body field so a
    degraded-but-serving instance isn't killed by the load balancer.

    Public callers get **liveness only** (``{"status": ...}``). The detailed
    body — Redis state, last-scored freshness, cache counts — and the ``?deep=1``
    forecast-payload check are gated behind the ``/metrics`` IP allowlist so an
    unauthenticated caller can't fingerprint internals or advertise "Redis is
    cold right now" (#253). The top-level status is still public, so the load
    balancer and the Cloud Monitoring uptime check work unchanged.
    """
    from flask import request as flask_request

    from health import build_health_report

    internal = _is_internal_caller(flask_request)
    deep = internal and flask_request.args.get("deep", "").lower() in ("1", "true", "yes")
    body, code = build_health_report(deep=deep)
    if not internal:
        body = {"status": body["status"]}
    return jsonify(body), code


# ── Performance metrics endpoint (internal only) ───────────────
@server.route("/metrics")
def metrics():
    from flask import request as flask_request

    if not _is_internal_caller(flask_request):
        from observability import untrusted_client_ip

        remote = untrusted_client_ip(
            flask_request.headers.get("X-Forwarded-For"), flask_request.remote_addr
        )
        log.warning("metrics_access_denied", remote_ip=remote)
        return jsonify({"error": "forbidden"}), 403

    from observability import perf

    return jsonify(perf.get_all_stats()), 200


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    debug = os.getenv("DASH_DEBUG", "false").lower() == "true"
    log.info("starting_dashboard", port=port, debug=debug)
    app.run(debug=debug, host="0.0.0.0", port=port)
