# -*- coding: utf-8 -*-
"""
One-time script: writes auto-detected coordinates for page 02
into bubble_coordinates.json and pushes them live to the running server.
"""
import json, requests
from pathlib import Path

BASE = Path(__file__).parent
COORDS_FILE = BASE / "bubble_coordinates.json"

# ── Detected from Screenshot 2026-02-26 050208.png (1413 × 1000 px) ──────────
REF_W, REF_H = 1413, 1000

YES_X = 991
NO_X  = 1244
YES_YS = [296, 393, 489, 587, 683, 778, 877]
NO_YS  = [296, 393, 489, 584, 680, 776, 873]
R = 16

FIELDS = [
    "Mammogram",
    "USG Breast(s)",
    "Biopsy Breast Lump",
    "FNAC Axillary Node",
    "PET CT Scan",
    "MRI Breasts",
    "Genetic Testing",
]

YES_LABEL = "Yes(\u0939\u093e\u0901)"   # Yes(हाँ)
NO_LABEL  = "No(\u0928\u0939\u0940\u0902)"  # No(नहीं)

# ── Build page 02 entry ────────────────────────────────────────────────────────
page02 = {
    "_calibrated": True,
    "page_no": "02",
    "ref_width":  REF_W,
    "ref_height": REF_H,
    "corner_markers": [],          # no corner markers on this screenshot
    "page_number_region": {},
    "fields": []
}

for i, fname in enumerate(FIELDS):
    page02["fields"].append({
        "field_name": fname,
        "bubbles": [
            {"option": YES_LABEL, "x": YES_X, "y": YES_YS[i], "r": R},
            {"option": NO_LABEL,  "x": NO_X,  "y": NO_YS[i],  "r": R},
        ]
    })

# ── Updated global config (correct OCR region) ────────────────────────────────
new_global_config = {
    "page_number_region": {
        "x_pct": 38,
        "y_pct": 0.5,
        "w_pct": 16,
        "h_pct": 9
    }
}

# ── Write to file ─────────────────────────────────────────────────────────────
with open(COORDS_FILE, "r", encoding="utf-8") as f:
    coords = json.load(f)

coords["global_config"] = new_global_config
coords["pages"]["02"]   = page02

with open(COORDS_FILE, "w", encoding="utf-8") as f:
    json.dump(coords, f, ensure_ascii=False, indent=2)

print("[OK] bubble_coordinates.json written")

# ── Push live to running server ────────────────────────────────────────────────
BASE_URL = "http://localhost:8000"

r1 = requests.put(f"{BASE_URL}/api/config", json=new_global_config)
print(f"[CONFIG]  {r1.status_code} {r1.json().get('status')}")

r2 = requests.put(f"{BASE_URL}/api/coordinates/02", json=page02)
print(f"[PAGE 02] {r2.status_code} {r2.json().get('status')}")

# ── Full end-to-end test ───────────────────────────────────────────────────────
print("\n--- TESTING END-TO-END ---")
with open(BASE / "Screenshot 2026-02-26 050208.png", "rb") as img:
    resp = requests.post(
        f"{BASE_URL}/api/process-page",
        files={"image": ("page02.png", img, "image/png")}
    )

data = resp.json()
print(f"status      : {data.get('status')}")
print(f"page_no     : {data.get('page_no')}")
print(f"main_heading: {data.get('main_heading')}")
print(f"page_type   : {data.get('page_type')}")
print()
print(f"{'FIELD':<30}  SELECTED")
print("-" * 50)
for a in data.get("answers", []):
    sel = a.get("selected", [])
    # decode unicode option labels for display
    sel_clean = [s.split("(")[0] for s in sel]   # just "Yes" or "No"
    print(f"  {a['field_name']:<28}  {sel_clean}")
