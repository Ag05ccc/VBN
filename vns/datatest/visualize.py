"""Render a DataTest run as a standalone Leaflet map (no extra dependencies).

Mirrors Atlas's approach (inline Leaflet + Esri World Imagery, no folium) so a
DataTest run can be SEEN: the GT track, where each fix landed, and the error
line connecting them -- making cross-domain divergence/scatter visible at a
glance. Writes a single self-contained HTML file you open in a browser.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

__all__ = ["render_datatest_map"]


# Error color buckets (metres) -> CSS colour for the estimate marker.
def _err_color(err: float | None) -> str:
    if err is None:
        return "#9e9e9e"  # held / no estimate
    if err <= 200:
        return "#00c853"  # green  - good
    if err <= 1000:
        return "#ff9800"  # orange - coarse (tile-ish)
    return "#f44336"      # red    - wrong


def _events_to_points(events: Sequence[Any]) -> list[dict]:
    pts: list[dict] = []
    for ev in events:
        tp = getattr(ev, "true_position", None)
        ep = getattr(ev, "estimated_position", None)
        if tp is None:
            continue
        rec = {
            "i": int(getattr(ev, "frame_index", len(pts))),
            "gt": [float(tp.lat), float(tp.lon)],
            "est": ([float(ep.lat), float(ep.lon)] if ep is not None else None),
            "err": (None if getattr(ev, "error_m", None) is None else float(ev.error_m)),
            "status": str(getattr(ev, "status", "")),
        }
        rec["color"] = _err_color(rec["err"])
        pts.append(rec)
    return pts


_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html,body,#map{height:100%;margin:0}
  .legend{background:#fff;padding:8px 10px;font:12px sans-serif;line-height:1.5;border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.4)}
  .legend b{display:block;margin-bottom:4px}
  .sw{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:5px;vertical-align:middle}
  .hdr{position:absolute;top:8px;left:50px;z-index:1000;background:#fff;padding:6px 12px;font:13px sans-serif;border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.4)}
</style></head><body>
<div id="map"></div>
<div class="hdr" id="hdr">__TITLE__</div>
<script>
const DATA = __DATA__;
const BBOX = __BBOX__;   // [lat_min, lat_max, lon_min, lon_max]
const STATS = __STATS__;
const map = L.map('map');
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom:19, attribution:'Tiles &copy; Esri World Imagery'}).addTo(map);
map.fitBounds([[BBOX[0],BBOX[2]],[BBOX[1],BBOX[3]]]);
// AOI rectangle (reference ortho extent)
L.rectangle([[BBOX[0],BBOX[2]],[BBOX[1],BBOX[3]]],
  {color:'#2196f3',weight:1,fill:false,dashArray:'4'}).addTo(map);
// GT track (green line)
const gt = DATA.map(d=>d.gt);
L.polyline(gt,{color:'#00e676',weight:2,opacity:.9}).addTo(map);
// error lines + estimate markers
DATA.forEach(d=>{
  if(d.est){
    L.polyline([d.gt,d.est],{color:d.color,weight:1,opacity:.5}).addTo(map);
    L.circleMarker(d.est,{radius:4,color:d.color,fillColor:d.color,fillOpacity:.85,weight:1})
      .bindPopup(`#${d.i} ${d.status}<br>err=${d.err==null?'n/a':d.err.toFixed(0)+' m'}`)
      .addTo(map);
  }
});
// GT start marker
if(gt.length){L.circleMarker(gt[0],{radius:6,color:'#fff',fillColor:'#00e676',fillOpacity:1,weight:2})
  .bindPopup('GT start').addTo(map);}
// legend
const lg=L.control({position:'bottomright'});
lg.onAdd=function(){const d=L.DomUtil.create('div','legend');
  d.innerHTML='<b>Estimate error</b>'+
   '<span class="sw" style="background:#00c853"></span>&le;200 m<br>'+
   '<span class="sw" style="background:#ff9800"></span>&le;1 km<br>'+
   '<span class="sw" style="background:#f44336"></span>&gt;1 km<br>'+
   '<span class="sw" style="background:#9e9e9e"></span>held<br>'+
   '<hr style="margin:4px 0"><span style="color:#00e676">&#9473;</span> GT track';
  return d;};
lg.addTo(map);
document.getElementById('hdr').innerHTML = STATS;
</script></body></html>
"""


def render_datatest_map(
    events: Sequence[Any],
    bbox: tuple[float, float, float, float],
    out_html: str | Path,
    *,
    title: str = "DataTest",
    stats: dict | None = None,
) -> Path:
    """Write a standalone Leaflet HTML map of a DataTest run.

    events : the per-frame ``TestFlightEvent`` objects (from
             ``RealDataBenchmarkRunner.events_by_sequence``).
    bbox   : reference ortho extent ``(lat_min, lat_max, lon_min, lon_max)``.
    """
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    pts = _events_to_points(events)

    stat_str = title
    if stats:
        parts = "  ".join(f"{k}={v}" for k, v in stats.items())
        stat_str = f"{title} &mdash; {parts}"

    html = (
        _HTML.replace("__TITLE__", title)
        .replace("__DATA__", json.dumps(pts))
        .replace("__BBOX__", json.dumps([bbox[0], bbox[1], bbox[2], bbox[3]]))
        .replace("__STATS__", json.dumps(stat_str))
    )
    out_html.write_text(html, encoding="utf-8")
    return out_html
