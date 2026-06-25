#!/usr/bin/env python3
"""Verici — a standalone UAV-VisLoc dataset inspector.

A COMPLETELY SELF-CONTAINED little web app for browsing and inspecting the
UAV-VisLoc dataset (drone photos + GPS ground-truth track + per-region
satellite ortho). It has NOTHING to do with the VBN/VNS project: it imports
no project code, touches none of its modules, and only reads the dataset
files from disk by path.

Stack: Python standard library only (http.server) + Leaflet from a CDN.
Pillow is used *if available* for fast photo thumbnails and an optional
satellite-ortho preview; the app works without it too.

Run:
    python3 Verici/verici.py                 # auto-detect the dataset
    python3 Verici/verici.py --port 8900 --data-root /path/to/uav_visloc/extracted

Then open http://127.0.0.1:8900
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

# Pillow is optional. If present we serve downscaled thumbnails (fast scrub)
# and can render the heavy satellite .tif into a small preview overlay.
try:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None  # the orthos are huge; we downscale them
    HAVE_PIL = True
except Exception:  # pragma: no cover - PIL just unavailable
    HAVE_PIL = False

CACHE_DIR = Path("/tmp/verici_cache")  # kept OUT of any repo on purpose
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Candidate dataset roots, tried in order when --data-root is not given.
DEFAULT_ROOTS = [
    "data/datasets/uav_visloc/extracted",
    "data/datasets/uav_visloc_sample/extracted",
]


# --------------------------------------------------------------------------- #
# Dataset model
# --------------------------------------------------------------------------- #
class Region:
    def __init__(self, rid: str, root: Path):
        self.id = rid
        self.dir = root / rid
        self.csv_path = self.dir / f"{rid}.csv"
        self.drone_dir = self.dir / "drone"
        self.name = rid
        self.bbox = None  # [lat_min, lat_max, lon_min, lon_max]
        self.ortho_path = self._find_ortho()
        self.frames: list[dict] = []

    def _find_ortho(self):
        hits = sorted(self.dir.glob("satellite*.tif"))
        return hits[0] if hits else None

    def load(self):
        rows = []
        with open(self.csv_path, newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                try:
                    rows.append({
                        "num": int(float(r.get("num") or 0)),
                        "filename": (r.get("filename") or "").strip(),
                        "date": (r.get("date") or "").strip(),
                        "lat": float(r["lat"]),
                        "lon": float(r["lon"]),
                        "height": _fnum(r.get("height")),
                        "omega": _fnum(r.get("Omega")),
                        "kappa": _fnum(r.get("Kappa")),
                        "phi1": _fnum(r.get("Phi1")),
                        "phi2": _fnum(r.get("Phi2")),
                    })
                except (KeyError, ValueError, TypeError):
                    continue
        rows.sort(key=lambda x: (x["num"], x["filename"]))
        self.frames = rows
        return self

    def photo_path(self, i: int) -> Path | None:
        if 0 <= i < len(self.frames):
            p = self.drone_dir / self.frames[i]["filename"]
            if p.exists():
                return p
        return None


def _fnum(v):
    try:
        return None if v is None or v == "" else float(v)
    except (ValueError, TypeError):
        return None


def _find_range_csv(root: Path):
    for pat in ("satellite*coordinates*range*.csv", "*coordinates*range*.csv", "*range*.csv"):
        hits = glob.glob(str(root / pat))
        if hits:
            return Path(hits[0])
    return None


def _load_bboxes(root: Path) -> dict:
    """region-id -> {bbox, name} parsed from the satellite coordinates-range CSV."""
    out = {}
    rcsv = _find_range_csv(root)
    if not rcsv:
        return out
    with open(rcsv, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            m = re.search(r"(\d+)", r.get("mapname", ""))
            if not m:
                continue
            rid = m.group(1).zfill(2)
            try:
                lt_lat, lt_lon = float(r["LT_lat_map"]), float(r["LT_lon_map"])
                rb_lat, rb_lon = float(r["RB_lat_map"]), float(r["RB_lon_map"])
            except (KeyError, ValueError):
                continue
            out[rid] = {
                "bbox": [min(lt_lat, rb_lat), max(lt_lat, rb_lat),
                         min(lt_lon, rb_lon), max(lt_lon, rb_lon)],
                "name": (r.get("region") or rid).strip(),
            }
    return out


def discover(root: Path) -> dict:
    """Build the in-memory region index for a dataset root."""
    bboxes = _load_bboxes(root)
    regions: dict[str, Region] = {}
    for child in sorted(root.iterdir() if root.exists() else []):
        if not child.is_dir():
            continue
        rid = child.name
        if not re.fullmatch(r"\d+", rid):
            continue
        if not (child / f"{rid}.csv").exists():
            continue
        reg = Region(rid, root).load()
        meta = bboxes.get(rid)
        if meta:
            reg.bbox = meta["bbox"]
            reg.name = meta["name"]
        if reg.bbox is None and reg.frames:  # fall back to the track extent
            lats = [fr["lat"] for fr in reg.frames]
            lons = [fr["lon"] for fr in reg.frames]
            reg.bbox = [min(lats), max(lats), min(lons), max(lons)]
        regions[rid] = reg
    return regions


# --------------------------------------------------------------------------- #
# Image helpers (optional Pillow)
# --------------------------------------------------------------------------- #
_thumb_lock = threading.Lock()
_thumb_cache: dict = {}


def photo_bytes(reg: Region, i: int, width: int):
    """Return (bytes, content_type) for the i-th drone photo, downscaled to
    `width` px if Pillow is available, else the raw JPEG."""
    path = reg.photo_path(i)
    if path is None:
        return None, None
    if not HAVE_PIL:
        return path.read_bytes(), "image/jpeg"
    key = (reg.id, i, width)
    with _thumb_lock:
        if key in _thumb_cache:
            return _thumb_cache[key], "image/jpeg"
    try:
        im = Image.open(path)
        im.draft("RGB", (width, width))
        im = im.convert("RGB")
        if im.width > width:
            h = max(1, round(im.height * width / im.width))
            im = im.resize((width, h), Image.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=82)
        data = buf.getvalue()
    except Exception:
        data = path.read_bytes()
    with _thumb_lock:
        if len(_thumb_cache) > 400:
            _thumb_cache.clear()
        _thumb_cache[key] = data
    return data, "image/jpeg"


_ortho_lock = threading.Lock()


def ortho_png(reg: Region, longest: int = 1600):
    """Lazily render the region's huge satellite .tif into a small cached PNG.
    Returns the cache path or None on failure / no Pillow."""
    if not HAVE_PIL or reg.ortho_path is None or not reg.ortho_path.exists():
        return None
    out = CACHE_DIR / f"ortho_{reg.id}_{longest}.png"
    if out.exists():
        return out
    with _ortho_lock:
        if out.exists():
            return out
        try:
            im = Image.open(reg.ortho_path)
            im.draft("RGB", (longest, longest))
            im = im.convert("RGB")
            scale = longest / max(im.width, im.height)
            if scale < 1:
                im = im.resize((max(1, round(im.width * scale)),
                                max(1, round(im.height * scale))), Image.BILINEAR)
            im.save(out, "PNG")
            return out
        except Exception:
            return None


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
REGIONS: dict[str, Region] = {}
DATA_ROOT = Path(".")


def regions_payload():
    return {"data_root": str(DATA_ROOT), "have_pil": HAVE_PIL, "regions": [
        {"id": r.id, "name": r.name, "n_frames": len(r.frames),
         "bbox": r.bbox, "has_ortho": r.ortho_path is not None}
        for r in REGIONS.values()
    ]}


def track_payload(rid: str):
    reg = REGIONS.get(rid)
    if reg is None:
        return None
    return {
        "id": reg.id, "name": reg.name, "bbox": reg.bbox,
        "n_frames": len(reg.frames), "has_ortho": reg.ortho_path is not None,
        "frames": [
            {"i": i, "filename": fr["filename"], "date": fr["date"],
             "lat": fr["lat"], "lon": fr["lon"], "height": fr["height"],
             "omega": fr["omega"], "kappa": fr["kappa"],
             "phi1": fr["phi1"], "phi2": fr["phi2"]}
            for i, fr in enumerate(reg.frames)
        ],
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet
        pass

    def _send(self, code, body: bytes, ctype: str, cache=False):
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if cache:
                self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        path = u.path

        if path == "/" or path == "/index.html":
            self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path == "/api/regions":
            self._json(regions_payload())
            return

        if path == "/api/track":
            rid = (q.get("region") or [""])[0]
            payload = track_payload(rid)
            if payload is None:
                self._json({"error": f"unknown region {rid!r}"}, 404)
            else:
                self._json(payload)
            return

        if path == "/photo":
            rid = (q.get("region") or [""])[0]
            try:
                i = int((q.get("i") or ["0"])[0])
                w = max(64, min(2200, int((q.get("w") or ["1000"])[0])))
            except ValueError:
                self._send(400, b"bad params", "text/plain")
                return
            reg = REGIONS.get(rid)
            if reg is None:
                self._send(404, b"no region", "text/plain")
                return
            data, ctype = photo_bytes(reg, i, w)
            if data is None:
                self._send(404, b"no photo", "text/plain")
            else:
                self._send(200, data, ctype, cache=True)
            return

        if path == "/ortho":
            rid = (q.get("region") or [""])[0]
            reg = REGIONS.get(rid)
            if reg is None:
                self._send(404, b"no region", "text/plain")
                return
            png = ortho_png(reg)
            if png is None:
                self._send(404, b"ortho unavailable", "text/plain")
            else:
                self._send(200, png.read_bytes(), "image/png", cache=True)
            return

        self._send(404, b"not found", "text/plain")


# --------------------------------------------------------------------------- #
# Frontend (single inline page; no \n inside any JS string literal)
# --------------------------------------------------------------------------- #
INDEX_HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Verici — UAV-VisLoc Inspector</title>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="https://unpkg.com/leaflet-imageoverlay-rotated@0.2.1/Leaflet.ImageOverlay.Rotated.js"></script>
<style>
 html,body{margin:0;height:100%;background:#0b0f14;color:#d7e3ea;
   font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
 #top{height:40px;display:flex;align-items:center;gap:14px;padding:0 14px;
   background:#0e1620;border-bottom:1px solid #1b2a36}
 #top b{color:#5fd0ff;letter-spacing:.5px}
 #top .sub{color:#6f8a99;font-size:12px}
 #wrap{display:flex;height:calc(100vh - 40px)}
 #map{flex:1 1 60%}
 #side{flex:0 0 40%;max-width:620px;display:flex;flex-direction:column;gap:10px;
   padding:12px;overflow:auto;background:#0b0f14}
 select,button{background:#10202c;color:#d7e3ea;border:1px solid #1b2a36;
   border-radius:5px;padding:5px 9px;font:inherit}
 button{cursor:pointer} button:hover{border-color:#2f4a5c}
 .row{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
 .lab{color:#6f8a99;font-size:12px}
 #photo{width:100%;border:1px solid #1b2a36;background:#000;border-radius:6px;min-height:140px}
 #meta{font-size:13px;line-height:1.75;background:#0e1620;border:1px solid #1b2a36;
   border-radius:6px;padding:10px}
 #meta .k{color:#6f8a99;display:inline-block;min-width:78px}
 #scrub{width:100%}
 #alt{width:100%;height:46px;background:#0e1620;border:1px solid #1b2a36;border-radius:6px}
 select#region{flex:1;min-width:160px}
 #campanel{display:none;flex-direction:column;gap:6px;background:#0e1620;
   border:1px solid #1b2a36;border-radius:6px;padding:9px}
 .ctl{display:flex;align-items:center;gap:9px}
 .ctl .clab{width:60px;color:#9db3c0;font-size:12px}
 .ctl input[type=range]{flex:1;accent-color:#5fd0ff;height:22px}
 .ctl input[type=number]{width:60px;background:#10202c;color:#d7e3ea;
   border:1px solid #1b2a36;border-radius:5px;padding:4px 6px;font:inherit}
 .ctl .cunit{width:10px;color:#6f8a99;font-size:12px}
</style></head><body>
<div id="top"><b>VERICI</b><span class="sub">UAV-VisLoc inspector</span>
  <span class="sub" id="rootinfo"></span></div>
<div id="wrap">
  <div id="map"></div>
  <div id="side">
    <div class="row"><span class="lab">Region</span>
      <select id="region"></select>
      <label class="lab"><input type="checkbox" id="orthotoggle"> dataset ortho</label></div>
    <div class="row"><label class="lab">
      <input type="checkbox" id="camtoggle"> camera footprint on map</label></div>
    <div id="campanel">
      <div class="ctl"><span class="clab">opacity</span>
        <input type="range" id="camop" min="0" max="100" step="5" value="80">
        <input type="number" id="camopn" min="0" max="100" step="5" value="80"><span class="cunit">%</span></div>
      <div class="ctl"><span class="clab">FOV</span>
        <input type="range" id="camfov" min="20" max="120" step="1" value="56">
        <input type="number" id="camfovn" min="20" max="120" step="1" value="56"><span class="cunit">&deg;</span></div>
      <div class="ctl"><span class="clab">rotate</span>
        <input type="range" id="camrot" min="-180" max="180" step="1" value="-18">
        <input type="number" id="camrotn" min="-180" max="180" step="1" value="-18"><span class="cunit">&deg;</span></div>
    </div>
    <img id="photo" alt="drone frame"/>
    <div class="row lab" style="justify-content:space-between">
      <span style="color:#00e676">&#9679; track</span>
      <span style="color:#ffd54f">&#9679; current frame</span>
      <span style="color:#2196f3">&#9633; region bbox</span></div>
    <div id="meta">select a region…</div>
    <canvas id="alt" width="600" height="46" title="altitude over frames"></canvas>
    <div class="row">
      <button id="prev">&#9664;</button>
      <button id="play">&#9654; Play</button>
      <button id="next">&#9654;</button>
      <span class="lab">Speed</span>
      <select id="speed" style="flex:0">
        <option value="120">1&times;</option><option value="60">2&times;</option>
        <option value="30">4&times;</option><option value="300">0.4&times;</option></select>
    </div>
    <input id="scrub" type="range" min="0" max="0" value="0"/>
  </div>
</div>
<script>
var F=[], REG=null, map=null, L_={}, idx=0, timer=null, orthoLayer=null;
function $(id){return document.getElementById(id);}
function fmt(v,d){return (v===null||v===undefined)?'n/a':Number(v).toFixed(d===undefined?5:d);}

function drawAlt(cursor){
  var cv=$('alt'), ctx=cv.getContext('2d'), W=cv.width, H=cv.height;
  ctx.clearRect(0,0,W,H);
  if(!F.length){return;}
  var hs=F.map(function(f){return f.height;}).filter(function(h){return h!==null;});
  if(!hs.length){ctx.fillStyle='#6f8a99';ctx.font='11px monospace';
    ctx.fillText('no altitude column',8,26);return;}
  var mn=Math.min.apply(null,hs), mx=Math.max.apply(null,hs), rng=(mx-mn)||1, n=F.length;
  ctx.strokeStyle='#5fd0ff';ctx.lineWidth=1;ctx.beginPath();var started=false;
  for(var i=0;i<n;i++){var h=F[i].height; if(h===null){started=false;continue;}
    var x=n>1?i/(n-1)*(W-2)+1:1, y=H-3-((h-mn)/rng)*(H-12);
    if(!started){ctx.moveTo(x,y);started=true;}else{ctx.lineTo(x,y);}}
  ctx.stroke();
  if(cursor!==null && cursor!==undefined){var cx=n>1?cursor/(n-1)*(W-2)+1:1;
    ctx.strokeStyle='#ffd54f';ctx.beginPath();ctx.moveTo(cx,0);ctx.lineTo(cx,H);ctx.stroke();}
  ctx.fillStyle='#6f8a99';ctx.font='10px monospace';
  ctx.fillText('alt '+Math.round(mn)+'-'+Math.round(mx)+' m',6,11);
}

function setupMap(){
  if(map){map.remove();}
  var b=REG.bbox, rb=L.latLngBounds([[b[0],b[2]],[b[1],b[3]]]);
  map=L.map('map',{preferCanvas:true});
  L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    {maxZoom:19,attribution:'Esri World Imagery'}).addTo(map);
  L.rectangle(rb,{color:'#2196f3',weight:1,fill:false,dashArray:'4'}).addTo(map);
  var pts=F.map(function(f){return [f.lat,f.lon];});
  L.polyline(pts,{color:'#00e676',weight:1.5,opacity:0.35}).addTo(map);
  L_.trail=L.polyline([],{color:'#00e676',weight:3,opacity:0.9}).addTo(map);
  L_.cur=L.circleMarker([b[0],b[2]],{radius:7,color:'#fff',fillColor:'#ffd54f',
    fillOpacity:1,weight:2}).addTo(map);
  L_.ortho=null; L_.cam=null;
  map.fitBounds(rb);
  applyOrtho();
}

function toRad(d){return d*Math.PI/180;}
function bearingDeg(a,b){
  var la1=toRad(a[0]),la2=toRad(b[0]),dlon=toRad(b[1]-a[1]);
  var y=Math.sin(dlon)*Math.cos(la2);
  var x=Math.cos(la1)*Math.sin(la2)-Math.sin(la1)*Math.cos(la2)*Math.cos(dlon);
  return (Math.atan2(y,x)*180/Math.PI+360)%360;
}
function trackHeading(i){
  if(F.length<2){return 0;}
  var a=i<F.length-1?[F[i].lat,F[i].lon]:[F[i-1].lat,F[i-1].lon];
  var b=i<F.length-1?[F[i+1].lat,F[i+1].lon]:[F[i].lat,F[i].lon];
  return bearingDeg(a,b);
}
function camCorners(f,hdg,fov){
  var h=(f.height!==null&&f.height!==undefined)?f.height:400;
  var img=$('photo');
  var aspect=(img.naturalWidth&&img.naturalHeight)?img.naturalWidth/img.naturalHeight:1.5;
  var W=2*h*Math.tan(toRad(fov)/2), H=W/aspect, th=toRad(hdg);
  var fwd=[Math.sin(th),Math.cos(th)], rgt=[Math.cos(th),-Math.sin(th)];
  var mLat=111320, mLon=111320*Math.cos(toRad(f.lat));
  function corner(sf,sr){
    var de=sf*(H/2)*fwd[0]+sr*(W/2)*rgt[0];
    var dn=sf*(H/2)*fwd[1]+sr*(W/2)*rgt[1];
    return [f.lat+dn/mLat, f.lon+de/mLon];
  }
  return {tl:corner(1,-1),tr:corner(1,1),bl:corner(-1,-1)};
}
function applyCam(){
  if(!map||!REG||!F.length){return;}
  var on=$('camtoggle').checked;
  var fov=parseFloat($('camfov').value), rot=parseFloat($('camrot').value);
  if(!on){ if(L_.cam){map.removeLayer(L_.cam);L_.cam=null;} return; }
  var f=F[idx], hdg=(trackHeading(idx)+rot+360)%360;
  var c=camCorners(f,hdg,fov);
  var url='/photo?region='+encodeURIComponent(REG.id)+'&i='+idx+'&w=640';
  var op=parseFloat($('camop').value)/100;
  if(L_.cam&&L_.cam.reposition){ L_.cam.setUrl(url); L_.cam.reposition(c.tl,c.tr,c.bl); L_.cam.setOpacity(op); }
  else { if(L_.cam){map.removeLayer(L_.cam);} L_.cam=L.imageOverlay.rotated(url,c.tl,c.tr,c.bl,{opacity:op,interactive:false}).addTo(map); }
}

function applyOrtho(){
  if(L_.ortho){map.removeLayer(L_.ortho);L_.ortho=null;}
  if($('orthotoggle').checked && REG.has_ortho){
    var b=REG.bbox, rb=L.latLngBounds([[b[0],b[2]],[b[1],b[3]]]);
    L_.ortho=L.imageOverlay('/ortho?region='+encodeURIComponent(REG.id),rb,{opacity:0.85}).addTo(map);
  }
}

function seek(i){
  if(!F.length){return;}
  idx=Math.max(0,Math.min(F.length-1,i));
  var f=F[idx];
  L_.cur.setLatLng([f.lat,f.lon]);
  L_.trail.setLatLngs(F.slice(0,idx+1).map(function(q){return [q.lat,q.lon];}));
  applyCam();
  $('photo').src='/photo?region='+encodeURIComponent(REG.id)+'&i='+idx+'&w=1000';
  $('scrub').value=idx;
  drawAlt(idx);
  var h='';
  h+='<span class="k">frame</span> <b>'+(idx+1)+' / '+F.length+'</b><br>';
  h+='<span class="k">file</span> '+f.filename+'<br>';
  h+='<span class="k">time</span> '+(f.date||'n/a')+'<br>';
  h+='<span class="k">lat</span> '+fmt(f.lat)+'<br>';
  h+='<span class="k">lon</span> '+fmt(f.lon)+'<br>';
  h+='<span class="k">alt</span> '+fmt(f.height,1)+' m<br>';
  h+='<span class="k">angles</span> &omega;'+fmt(f.omega,2)+' &kappa;'+fmt(f.kappa,2)
     +' &phi;1 '+fmt(f.phi1,2)+' &phi;2 '+fmt(f.phi2,2);
  $('meta').innerHTML=h;
}
function step(){if(idx>=F.length-1){stop();return;}seek(idx+1);}
function play(){if(timer){return;}var ms=parseInt($('speed').value,10);
  timer=setInterval(step,ms);$('play').innerHTML='&#10073;&#10073; Pause';}
function stop(){if(timer){clearInterval(timer);timer=null;}$('play').innerHTML='&#9654; Play';}

function loadRegion(id){
  stop();
  fetch('/api/track?region='+encodeURIComponent(id)).then(function(r){return r.json();})
   .then(function(d){
     if(d.error){$('meta').textContent=d.error;return;}
     REG=d; F=d.frames||[];
     $('scrub').max=Math.max(0,F.length-1); $('scrub').value=0;
     setupMap(); seek(0);
   });
}

function loadRegions(){
  fetch('/api/regions').then(function(r){return r.json();}).then(function(d){
    $('rootinfo').textContent=d.data_root+(d.have_pil?'':'  (no Pillow: full-size photos)');
    var sel=$('region'); sel.innerHTML='';
    (d.regions||[]).forEach(function(r){
      var o=document.createElement('option'); o.value=r.id;
      o.textContent=r.id+' · '+r.name+'  ('+r.n_frames+'f'+(r.has_ortho?'':', no ortho')+')';
      sel.appendChild(o);});
    if(sel.options.length){ loadRegion(sel.options[0].value); }
    else { $('meta').textContent='No UAV-VisLoc regions found under '+d.data_root; }
  });
}

$('region').onchange=function(){loadRegion(this.value);};
$('orthotoggle').onchange=applyOrtho;
function linkCtl(rid,nid){var r=$(rid),n=$(nid);
  r.oninput=function(){n.value=r.value;applyCam();};
  n.oninput=function(){r.value=n.value;applyCam();};}
linkCtl('camop','camopn'); linkCtl('camfov','camfovn'); linkCtl('camrot','camrotn');
$('camtoggle').onchange=function(){$('campanel').style.display=this.checked?'flex':'none';applyCam();};
$('scrub').oninput=function(){seek(parseInt(this.value,10));};
$('prev').onclick=function(){stop();seek(idx-1);};
$('next').onclick=function(){stop();seek(idx+1);};
$('play').onclick=function(){timer?stop():play();};
$('speed').onchange=function(){if(timer){stop();play();}};
loadRegions();
</script></body></html>"""


# --------------------------------------------------------------------------- #
def resolve_root(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    for cand in DEFAULT_ROOTS:
        if Path(cand).exists():
            return Path(cand)
    return Path(DEFAULT_ROOTS[0])


def main():
    ap = argparse.ArgumentParser(description="Verici — standalone UAV-VisLoc inspector")
    ap.add_argument("--port", type=int, default=8900)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--data-root", default=None,
                    help="UAV-VisLoc extracted root (dir containing 01/ 02/ ...)")
    args = ap.parse_args()

    global REGIONS, DATA_ROOT
    DATA_ROOT = resolve_root(args.data_root)
    REGIONS = discover(DATA_ROOT)

    n_frames = sum(len(r.frames) for r in REGIONS.values())
    print(f"Verici — UAV-VisLoc inspector")
    print(f"  data root : {DATA_ROOT}")
    print(f"  regions   : {len(REGIONS)}  ({', '.join(REGIONS) or 'none found'})")
    print(f"  frames    : {n_frames}")
    print(f"  Pillow    : {'yes' if HAVE_PIL else 'no (serving full-size photos)'}")
    if not REGIONS:
        print("  !! no regions found — pass --data-root to the UAV-VisLoc 'extracted' dir")
    print(f"  open      : http://{args.host}:{args.port}")

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
