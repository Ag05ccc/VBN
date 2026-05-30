"""Static HTML reports for benchmark JSON results."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

_ROUTE_CASE_RE = re.compile(r"^faiss_(raw|verify)\[(.+)\]$")


def load_benchmark_json(path: Path | str) -> dict[str, Any]:
    """Load a benchmark JSON result file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_benchmark_report(
    result_path: Path | str,
    output_path: Path | str | None = None,
) -> Path:
    """Render a benchmark JSON result as a standalone HTML report."""
    result_path = Path(result_path)
    data = load_benchmark_json(result_path)
    if output_path is None:
        output_path = result_path.with_suffix(".html")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_benchmark_html(data, source_path=result_path), encoding="utf-8")
    return output_path


def render_benchmark_html(data: dict[str, Any], *, source_path: Path | None = None) -> str:
    """Return standalone HTML for a benchmark result dictionary."""
    cases = data.get("cases", [])
    passed = bool(data.get("passed"))
    metadata = data.get("metadata", {})
    source = str(source_path) if source_path else ""

    # Group faiss_raw[route] + faiss_verify[route] into ONE comparison table per
    # route (raw vs verify columns); any other case renders as a normal card.
    routes, other = _group_route_cases(cases)
    route_order = [r for r in (metadata.get("routes") or sorted(routes)) if r in routes]
    cards = [_render_route_card(r, routes[r]) for r in route_order]
    cards += [_render_case_card(case) for case in other]
    case_cards = "\n".join(cards)
    metadata_rows = "\n".join(
        f"<tr><th>{_e(str(key))}</th><td>{_e(_format_value(value))}</td></tr>"
        for key, value in sorted(metadata.items())
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>VBN Benchmark Report</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f5f7fb;
      --panel: #ffffff;
      --text: #172033;
      --muted: #667085;
      --line: #d8dee9;
      --ok: #0f8a5f;
      --bad: #b42318;
      --warn: #b54708;
      --accent: #2563eb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    main {{
      width: min(1180px, calc(100vw - 32px));
      margin: 24px auto 56px;
    }}
    header {{
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 18px;
    }}
    h1 {{ margin: 0; font-size: 28px; line-height: 1.15; }}
    h2 {{ margin: 0 0 12px; font-size: 18px; }}
    h3 {{ margin: 0; font-size: 17px; }}
    p {{ color: var(--muted); margin: 6px 0 0; }}
    .badge {{
      border-radius: 999px;
      padding: 8px 12px;
      color: white;
      font-weight: 700;
      white-space: nowrap;
      background: { "var(--ok)" if passed else "var(--bad)" };
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
      margin: 18px 0;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
      box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
    }}
    .case {{
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}
    .case-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }}
    .pill {{
      border-radius: 999px;
      padding: 4px 9px;
      color: white;
      font-size: 12px;
      font-weight: 700;
      background: var(--ok);
    }}
    .pill.fail {{ background: var(--bad); }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }}
    .metric {{
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 9px;
      min-width: 0;
    }}
    .metric span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 3px;
    }}
    .metric strong {{
      display: block;
      font-size: 16px;
      overflow-wrap: anywhere;
    }}
    .bar {{
      height: 8px;
      overflow: hidden;
      display: flex;
      border-radius: 999px;
      background: #e7ebf3;
    }}
    .bar div:nth-child(1) {{ background: var(--ok); }}
    .bar div:nth-child(2) {{ background: var(--warn); }}
    .bar div:nth-child(3) {{ background: var(--bad); }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    th, td {{
      text-align: left;
      border-bottom: 1px solid var(--line);
      padding: 8px 6px;
      vertical-align: top;
    }}
    th {{ color: var(--muted); font-weight: 700; }}
    .records {{
      margin-top: 12px;
      max-height: 240px;
      overflow: auto;
      border: 1px solid var(--line);
      border-radius: 6px;
    }}
    .records table th, .records table td {{ font-size: 12px; }}
    .source {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
      color: var(--muted);
      overflow-wrap: anywhere;
    }}
    @media (max-width: 900px) {{
      header {{ flex-direction: column; }}
      .grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>{_e(str(data.get("name", "benchmark")))}</h1>
        <p>{_e(str(data.get("created_at", "")))}</p>
        <p class="source">Source: {_e(source)}</p>
      </div>
      <div class="badge">{"PASSED" if passed else "FAILED"}</div>
    </header>

    <section class="grid">
      {case_cards}
    </section>

    <section class="panel">
      <h2>Metadata</h2>
      <table>
        <tbody>
          {metadata_rows}
        </tbody>
      </table>
    </section>
  </main>
</body>
</html>
"""


def _group_route_cases(
    cases: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    """Split cases into {route: {"raw": case, "verify": case}} pairs + the rest."""
    routes: dict[str, dict[str, dict[str, Any]]] = {}
    other: list[dict[str, Any]] = []
    for case in cases:
        match = _ROUTE_CASE_RE.match(str(case.get("name", "")))
        if match:
            routes.setdefault(match.group(2), {})[match.group(1)] = case
        else:
            other.append(case)
    return routes, other


def _render_route_card(route: str, pair: dict[str, dict[str, Any]]) -> str:
    """One table per route, raw and verify shown as separate columns."""
    raw_metrics = pair.get("raw", {}).get("metrics", {})
    verify_metrics = pair.get("verify", {}).get("metrics", {})
    passed = bool(pair.get("verify", pair.get("raw", {})).get("passed", True))

    def _int(value: Any) -> str:
        return "n/a" if value is None else str(int(value))

    rows_def = [
        ("CEP90", _format_meters, "cep90_m"),
        ("CEP50", _format_meters, "cep50_m"),
        ("Mean error", _format_meters, "mean_error_m"),
        ("Max error", _format_meters, "max_error_m"),
        ("Accepted", _int, "accepted_frames"),
        ("Held", _int, "held"),
        ("False-lock rate", _format_rate, "false_lock_rate"),
        ("Held rate", _format_rate, "held_rate"),
        ("Evaluated frames", _int, "evaluated_frames"),
    ]
    rows = "\n".join(
        f"<tr><th>{_e(label)}</th><td>{_e(fmt(raw_metrics.get(key)))}</td>"
        f"<td>{_e(fmt(verify_metrics.get(key)))}</td></tr>"
        for label, fmt, key in rows_def
    )
    return f"""
      <article class="panel case">
        <div class="case-head">
          <div>
            <h3>{_e(str(route))}</h3>
            <p>raw FAISS vs FAISS + LightGlue verify</p>
          </div>
          <span class="pill{' fail' if not passed else ''}">{"PASS" if passed else "FAIL"}</span>
        </div>
        <table>
          <thead><tr><th>Metric</th><th>raw</th><th>verify</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>
      </article>
    """


def _render_case_card(case: dict[str, Any]) -> str:
    metrics = case.get("metrics", {})
    passed = bool(case.get("passed"))
    valid = int(metrics.get("valid_frames") or 0)
    held = int(metrics.get("held_frames") or 0)
    skipped = int(metrics.get("skipped_frames") or 0)
    total = max(int(metrics.get("total_frames") or 0), 1)
    records_html = _render_records(case.get("records", []))
    return f"""
      <article class="panel case">
        <div class="case-head">
          <div>
            <h3>{_e(str(case.get("name", "case")))}</h3>
            <p>{_e(str(case.get("description", "")))}</p>
          </div>
          <span class="pill{' fail' if not passed else ''}">{"PASS" if passed else "FAIL"}</span>
        </div>
        <div class="bar" title="valid / held / skipped">
          <div style="width:{valid / total * 100:.2f}%"></div>
          <div style="width:{held / total * 100:.2f}%"></div>
          <div style="width:{skipped / total * 100:.2f}%"></div>
        </div>
        <div class="metrics">
          {_metric("Frames", f"{valid}/{metrics.get('total_frames', 0)} valid")}
          {_metric("Max Error", _format_meters(metrics.get("max_error_m")))}
          {_metric("Mean Error", _format_meters(metrics.get("mean_error_m")))}
          {_metric("CEP90", _format_meters(metrics.get("cep90_m")))}
          {_metric("Held", str(metrics.get("held_frames", 0)))}
          {_metric("FPS", _format_float(metrics.get("fps")))}
        </div>
        {records_html}
      </article>
    """


def _render_records(records: list[dict[str, Any]]) -> str:
    if not records:
        return ""
    rows = []
    for idx, record in enumerate(records[:20]):
        rows.append(
            "<tr>"
            f"<td>{idx}</td>"
            f"<td>{_format_meters(record.get('error_m'))}</td>"
            f"<td>{_e(str(record.get('status', '')))}</td>"
            f"<td>{_e(_format_value(record.get('distance')))}</td>"
            "</tr>"
        )
    return f"""
      <div class="records">
        <table>
          <thead><tr><th>#</th><th>Error</th><th>Status</th><th>Distance</th></tr></thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
      </div>
    """


def _metric(label: str, value: str) -> str:
    return f'<div class="metric"><span>{_e(label)}</span><strong>{_e(value)}</strong></div>'


def _format_meters(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.3f} m"
    except (TypeError, ValueError):
        return "n/a"


def _format_rate(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "n/a"


def _format_float(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "n/a"


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _e(value: str) -> str:
    return html.escape(value, quote=True)
