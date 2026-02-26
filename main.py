"""
main.py
FastAPI backend for CANTrac OMR processing.

START THE SERVER:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000

MAIN ENDPOINT:
    POST /api/process-page
        Form field: image  (the photo taken by the mobile app)
    Returns: JSON with detected answers for all fields on that diary page.

OTHER ENDPOINTS:
    GET  /api/health                   – server + calibration status
    GET  /api/pages                    – list all pages from cantrac-json.json
    GET  /api/pages/{page_no}          – full schema for a single page
    GET  /api/coordinates/{page_no}    – stored bubble coordinates for a page
    PUT  /api/coordinates/{page_no}    – overwrite bubble coordinates for a page
    GET  /api/debug-page-region?...    – visualise the OCR region (debugging)
"""

import json
import logging
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from omr_processor import OMRProcessor

# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR           = Path(__file__).parent
CANTRAC_JSON_PATH  = BASE_DIR / "cantrac-json.json"
BUBBLE_COORDS_PATH = BASE_DIR / "bubble_coordinates.json"

# ---------------------------------------------------------------------------
# Load data files
# ---------------------------------------------------------------------------

with open(CANTRAC_JSON_PATH, "r", encoding="utf-8") as _f:
    CANTRAC_DATA: dict = json.load(_f)


def _load_bubble_coords() -> dict:
    if BUBBLE_COORDS_PATH.exists():
        with open(BUBBLE_COORDS_PATH, "r", encoding="utf-8") as _f:
            return json.load(_f)
    return {"global_config": {}, "pages": {}}


BUBBLE_COORDS: dict = _load_bubble_coords()
_COORDS_MTIME: float = BUBBLE_COORDS_PATH.stat().st_mtime if BUBBLE_COORDS_PATH.exists() else 0


def _get_bubble_coords() -> dict:
    """Auto-reload bubble_coordinates.json if the file changed on disk."""
    global BUBBLE_COORDS, _COORDS_MTIME
    if BUBBLE_COORDS_PATH.exists():
        mtime = BUBBLE_COORDS_PATH.stat().st_mtime
        if mtime > _COORDS_MTIME:
            logger.info("bubble_coordinates.json changed on disk — reloading")
            BUBBLE_COORDS = _load_bubble_coords()
            _COORDS_MTIME = mtime
            processor.reload_coords(BUBBLE_COORDS)
    return BUBBLE_COORDS


processor = OMRProcessor(CANTRAC_DATA, BUBBLE_COORDS)

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="CANTrac OMR Backend",
    description=(
        "Processes photos of filled CANTrac diary pages using OMR "
        "(Optical Mark Recognition) and returns structured JSON answers."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _decode_image(contents: bytes) -> np.ndarray:
    arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Cannot decode image. Send a valid JPEG/PNG.")
    return img


# ===========================================================================
# ENDPOINTS
# ===========================================================================

@app.get("/api/health", tags=["Info"])
def health_check():
    """Return server status and calibration progress."""
    total_pages      = len(CANTRAC_DATA.get("pages", []))
    calibrated_pages = sum(
        1 for v in BUBBLE_COORDS.get("pages", {}).values()
        if v.get("_calibrated", False)
    )
    return {
        "status":              "ok",
        "total_pages":         total_pages,
        "calibrated_pages":    calibrated_pages,
        "pending_calibration": total_pages - calibrated_pages,
        "document_title":      CANTRAC_DATA.get("document_title"),
        "code":                CANTRAC_DATA.get("code"),
    }


# ---------------------------------------------------------------------------
# Core processing endpoint
# ---------------------------------------------------------------------------

@app.post("/api/process-page", tags=["OMR"])
async def process_page(image: UploadFile = File(..., description="Photo of the filled diary page")):
    """
    Upload a photo of a filled CANTrac diary page.
    Returns the detected field answers as structured JSON.

    Steps performed internally:
      1. OCR the page-number region to identify which page this is.
      2. Load the page schema (fields + options) from cantrac-json.json.
      3. Load the bubble pixel coordinates for this page.
      4. (If corner markers are calibrated) perspective-correct the photo.
      5. For every bubble, measure the fill ratio.
      6. Return answers.
    """
    _get_bubble_coords()  # auto-reload if JSON changed on disk
    contents = await image.read()
    img      = _decode_image(contents)
    result   = processor.process(img)
    return result


# ---------------------------------------------------------------------------
# Page schema endpoints
# ---------------------------------------------------------------------------

@app.get("/api/pages", tags=["Schema"])
def list_pages():
    """List all diary pages with their headings."""
    return {
        "document_title": CANTRAC_DATA.get("document_title"),
        "code":           CANTRAC_DATA.get("code"),
        "pages": [
            {
                "page_no":      p["page_no"],
                "main_heading": p["main_heading"],
                "page_type":    p.get("page_type", ""),
            }
            for p in CANTRAC_DATA.get("pages", [])
        ],
    }


@app.get("/api/pages/{page_no}", tags=["Schema"])
def get_page_schema(page_no: str):
    """Return the full schema (fields + options) for one diary page."""
    pn = page_no.zfill(2)
    for page in CANTRAC_DATA.get("pages", []):
        if str(page["page_no"]).zfill(2) == pn:
            return page
    raise HTTPException(status_code=404, detail=f"Page '{page_no}' not found in cantrac-json.json")


# ---------------------------------------------------------------------------
# Bubble coordinate endpoints
# ---------------------------------------------------------------------------

@app.get("/api/coordinates/{page_no}", tags=["Calibration"])
def get_page_coordinates(page_no: str):
    """Return the calibrated bubble coordinates for a page."""
    pn = page_no.zfill(2)
    coords = BUBBLE_COORDS.get("pages", {}).get(pn)
    if coords is None:
        raise HTTPException(
            status_code=404,
            detail=f"Bubble coordinates for page '{pn}' are not yet calibrated. Run calibrate.py."
        )
    return coords


@app.put("/api/coordinates/{page_no}", tags=["Calibration"])
def update_page_coordinates(page_no: str, coords: dict):
    """
    Overwrite the bubble coordinates for a page.
    Used by calibrate.py to save clicked positions.
    """
    pn = page_no.zfill(2)
    if "pages" not in BUBBLE_COORDS:
        BUBBLE_COORDS["pages"] = {}
    BUBBLE_COORDS["pages"][pn] = coords

    with open(BUBBLE_COORDS_PATH, "w", encoding="utf-8") as f:
        json.dump(BUBBLE_COORDS, f, ensure_ascii=False, indent=2)

    processor.reload_coords(BUBBLE_COORDS)
    return {"status": "updated", "page_no": pn}


@app.put("/api/config", tags=["Calibration"])
def update_global_config(config: dict):
    """
    Update the global config (e.g. page_number_region percentages).
    """
    BUBBLE_COORDS["global_config"] = config
    with open(BUBBLE_COORDS_PATH, "w", encoding="utf-8") as f:
        json.dump(BUBBLE_COORDS, f, ensure_ascii=False, indent=2)
    processor.reload_coords(BUBBLE_COORDS)
    return {"status": "updated", "global_config": config}


# ---------------------------------------------------------------------------
# Debug endpoint – visualise the OCR crop
# ---------------------------------------------------------------------------

@app.post("/api/debug/page-region", tags=["Debug"])
async def debug_page_region(image: UploadFile = File(...)):
    """
    Returns the image with the page-number OCR region drawn as a red rectangle.
    Useful for verifying/adjusting global_config.page_number_region.
    """
    contents = await image.read()
    img      = _decode_image(contents)
    vis      = img.copy()

    cfg = BUBBLE_COORDS.get("global_config", {})
    pn  = cfg.get("page_number_region", {
        "x_pct": 82, "y_pct": 1.5, "w_pct": 12, "h_pct": 5
    })

    h, w  = vis.shape[:2]
    x     = int(w * pn["x_pct"]  / 100)
    y     = int(h * pn["y_pct"]  / 100)
    rw    = int(w * pn["w_pct"]  / 100)
    rh    = int(h * pn["h_pct"]  / 100)

    cv2.rectangle(vis, (x, y), (x + rw, y + rh), (0, 0, 255), 3)

    # Scale down to max 800px wide for preview
    scale  = min(1.0, 800 / w)
    thumb  = cv2.resize(vis, None, fx=scale, fy=scale)

    _, buf = cv2.imencode(".jpg", thumb)
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.post("/api/debug/bubbles/{page_no}", tags=["Debug"])
async def debug_bubbles(page_no: str, image: UploadFile = File(...)):
    """
    Returns the image with every calibrated bubble drawn on it
    (green = empty, red = filled).  Great for verifying coordinates.
    """
    _get_bubble_coords()  # auto-reload if JSON changed on disk
    contents = await image.read()
    img      = _decode_image(contents)
    pn       = page_no.zfill(2)

    coords = BUBBLE_COORDS.get("pages", {}).get(pn)
    if not coords:
        raise HTTPException(status_code=404, detail=f"No coordinates for page {pn}")

    gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ref_w    = coords.get("ref_width",  img.shape[1])
    ref_h    = coords.get("ref_height", img.shape[0])
    sx       = img.shape[1] / ref_w
    sy       = img.shape[0] / ref_h
    vis      = img.copy()

    def draw_bubbles(bubbles):
        for b in bubbles:
            if b.get("x", 0) == 0 and b.get("y", 0) == 0:
                continue
            cx = int(b["x"] * sx)
            cy = int(b["y"] * sy)
            r  = max(3, int(b.get("r", 20) * min(sx, sy)))
            filled = processor._is_filled(gray, cx, cy, r)
            color  = (0, 0, 255) if filled else (0, 200, 0)
            cv2.circle(vis, (cx, cy), r, color, 2)
            cv2.circle(vis, (cx, cy), 2, color, -1)

    def recurse(obj):
        if isinstance(obj, list):
            for item in obj:
                recurse(item)
        elif isinstance(obj, dict):
            if "bubbles" in obj:
                draw_bubbles(obj["bubbles"])
            for v in obj.values():
                if isinstance(v, (list, dict)):
                    recurse(v)

    recurse(coords)

    scale = min(1.0, 900 / img.shape[1])
    thumb = cv2.resize(vis, None, fx=scale, fy=scale)
    _, buf = cv2.imencode(".jpg", thumb)
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.post("/api/debug/fill-ratios/{page_no}", tags=["Debug"])
async def debug_fill_ratios(page_no: str, image: UploadFile = File(...)):
    """
    Returns per-bubble fill ratios for debugging OMR detection.
    Upload the same image you'd send to /api/process-page.
    """
    _get_bubble_coords()  # auto-reload if JSON changed on disk
    contents = await image.read()
    img      = _decode_image(contents)
    pn       = page_no.zfill(2)

    coords = BUBBLE_COORDS.get("pages", {}).get(pn)
    if not coords:
        raise HTTPException(status_code=404, detail=f"No coordinates for page {pn}")

    gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ref_w    = coords.get("ref_width",  img.shape[1])
    ref_h    = coords.get("ref_height", img.shape[0])
    sx       = img.shape[1] / ref_w
    sy       = img.shape[0] / ref_h

    debug_info = {
        "page_no": pn,
        "image_size": {"width": img.shape[1], "height": img.shape[0]},
        "ref_size": {"width": ref_w, "height": ref_h},
        "scale": {"sx": round(sx, 4), "sy": round(sy, 4)},
        "fill_threshold": processor.fill_threshold,
        "fields": []
    }

    # Gather all bubbles from the coords
    def process_bubbles(name, bubbles):
        details = processor._read_bubbles_debug(gray, bubbles, sx, sy)
        debug_info["fields"].append({
            "field_name": name,
            "bubbles": details
        })

    if "fields" in coords:
        for fld in coords["fields"]:
            process_bubbles(fld.get("field_name", "?"), fld.get("bubbles", []))
    elif "sections" in coords:
        for sec in coords["sections"]:
            if "fields" in sec:
                for fld in sec["fields"]:
                    if "sub_fields" in fld:
                        for part, blist in fld["sub_fields"].items():
                            process_bubbles(f"{fld.get('field_name','?')} -> {part}", blist)
                    else:
                        process_bubbles(fld.get("field_name", "?"), fld.get("bubbles", []))
            elif "bubbles" in sec:
                process_bubbles(sec.get("field_name", "?"), sec.get("bubbles", []))

    return debug_info
