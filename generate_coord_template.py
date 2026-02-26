"""
generate_coord_template.py
Reads cantrac-json.json and generates a blank bubble_coordinates.json
with the correct structure (but all bubble coordinates set to 0,0).

Run this ONCE after getting the project, before calibration:
    python generate_coord_template.py

After running, open bubble_coordinates.json to see the structure,
then run calibrate.py to fill in the actual pixel coordinates.

COORDINATE SYSTEM
-----------------
All x, y, r values are in pixels relative to a reference image of
  ref_width × ref_height  (default: 2480 × 3508 = A4 at 300 DPI).

When a real photo is processed, coordinates are scaled proportionally
to the actual image dimensions  (sx = actual_w / ref_w,  etc.).

CORNER MARKERS
--------------
The diary PDF should have small black-filled squares printed at the
4 corners of each page.  Their positions in the reference coordinate
system are stored under "corner_markers".  The OMR engine uses these
to perspective-correct phone photos before reading bubbles.

If your printed pages do NOT have corner markers, just leave the
corner_markers list empty and disable alignment.
"""

import json
from pathlib import Path

BASE_DIR          = Path(__file__).parent
CANTRAC_JSON_PATH = BASE_DIR / "cantrac-json.json"
OUTPUT_PATH       = BASE_DIR / "bubble_coordinates.json"

# Reference page size in pixels (A4 @ 300 DPI)
REF_W = 2480
REF_H = 3508

# Default bubble radius in pixels (at 300 DPI, ~2mm bubble ≈ 24px)
DEFAULT_R = 24

# ---------------------------------------------------------------------------
# Helpers to build blank bubble lists
# ---------------------------------------------------------------------------

def blank_bubbles(options: list) -> list:
    return [{"option": opt, "x": 0, "y": 0, "r": DEFAULT_R} for opt in options]


def blank_date_sub_fields(sub_fields: dict) -> dict:
    result = {}
    for part, options in sub_fields.items():
        result[part] = blank_bubbles(options)
    return result


def build_flat_fields(schema_fields: list) -> list:
    coords = []
    for f in schema_fields:
        entry = {"field_name": f["field_name"]}
        if "options" in f:
            entry["bubbles"] = blank_bubbles(f["options"])
        elif "sub_fields" in f:
            # Date field
            entry["sub_fields"] = blank_date_sub_fields(f["sub_fields"])
        coords.append(entry)
    return coords


def build_sections(schema_sections: list) -> list:
    coords = []
    for sec in schema_sections:
        if "section_name" in sec:
            entry = {
                "section_name": sec["section_name"],
                "fields": build_flat_fields(sec.get("fields", []))
            }
            coords.append(entry)
        elif "field_name" in sec:
            entry = {"field_name": sec["field_name"]}
            if "options" in sec:
                entry["bubbles"] = blank_bubbles(sec["options"])
            coords.append(entry)
    return coords


# ---------------------------------------------------------------------------
# Corner markers (placeholder – place at the 4 corners of the reference page)
# The actual values must be adjusted to match the printed diary layout.
# ---------------------------------------------------------------------------

DEFAULT_CORNER_MARKERS = [
    {"id": "TL", "x": 60,  "y": 60,  "size": 50},
    {"id": "TR", "x": 2420, "y": 60,  "size": 50},
    {"id": "BR", "x": 2420, "y": 3448, "size": 50},
    {"id": "BL", "x": 60,  "y": 3448, "size": 50},
]

# Page-number region – top-right area (percentages of page dimensions)
DEFAULT_PAGE_NUMBER_REGION = {
    "x_pct": 82,    # start X as % of image width
    "y_pct": 1.5,   # start Y as % of image height
    "w_pct": 12,    # width as % of image width
    "h_pct": 5      # height as % of image height
}

# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_coord_template(cantrac_data: dict) -> dict:
    template = {
        "global_config": {
            "_comment": (
                "page_number_region: the rectangle (in % of image size) where the "
                "printed page number is located.  Adjust if OCR misses the number."
            ),
            "page_number_region": DEFAULT_PAGE_NUMBER_REGION
        },
        "pages": {}
    }

    for page in cantrac_data.get("pages", []):
        pno       = str(page["page_no"]).zfill(2)
        page_type = page.get("page_type", "")

        page_entry = {
            "_calibrated": False,
            "_comment": (
                f"Set _calibrated to true once you have filled in real x,y values. "
                f"Use calibrate.py or set coordinates manually."
            ),
            "page_no":    pno,
            "ref_width":  REF_W,
            "ref_height": REF_H,
            "corner_markers": DEFAULT_CORNER_MARKERS,
            "page_number_region": {
                "_comment": "Override global_config here if this page has a different layout.",
            }
        }

        if page_type in ("summary_checklist", "done_and_report"):
            page_entry["fields"] = build_flat_fields(page.get("fields", []))

        elif page_type == "schedule":
            page_entry["sections"] = build_sections(page.get("sections", []))

        else:
            # Fallback: try both
            if "fields" in page:
                page_entry["fields"] = build_flat_fields(page.get("fields", []))
            if "sections" in page:
                page_entry["sections"] = build_sections(page.get("sections", []))

        template["pages"][pno] = page_entry

    return template


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    with open(CANTRAC_JSON_PATH, "r", encoding="utf-8") as f:
        cantrac_data = json.load(f)

    if OUTPUT_PATH.exists():
        print(f"[WARN] {OUTPUT_PATH.name} already exists.")
        answer = input("Overwrite? This will erase existing coordinates! (y/N): ").strip().lower()
        if answer != "y":
            print("Aborted. No changes made.")
            exit(0)

    template = build_coord_template(cantrac_data)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(template, f, ensure_ascii=False, indent=2)

    total = len(template["pages"])
    print(f"\n[OK] Generated {OUTPUT_PATH.name}")
    print(f"     {total} pages scaffolded with blank (x=0, y=0) coordinates.")
    print()
    print("NEXT STEPS:")
    print("  1. Open bubble_coordinates.json and inspect the structure.")
    print("  2. Run  python calibrate.py --page 02  (for each page) to set real coordinates.")
    print("  3. Start the server:  uvicorn main:app --reload")
    print("  4. Test with:  POST http://localhost:8000/api/process-page  (upload a photo)")
