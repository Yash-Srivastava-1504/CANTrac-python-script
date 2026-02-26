#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
auto_calibrate_all.py
Automatically detects OMR bubble coordinates from Diary-pages screenshots
and writes them to bubble_coordinates.json.

Usage:
    python auto_calibrate_all.py            # detect + save
    python auto_calibrate_all.py --debug    # also save annotated images to debug/
    python auto_calibrate_all.py --page 03  # process only one page
"""

import argparse
import cv2
import json
import numpy as np
from pathlib import Path

BASE         = Path(__file__).parent
DIARY_DIR    = BASE / "Diary-pages"
CANTRAC_JSON = BASE / "cantrac-json.json"
COORDS_JSON  = BASE / "bubble_coordinates.json"
DEBUG_DIR    = BASE / "debug"

# -----------------------------------------------------------------------------
# I/O helpers
# -----------------------------------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def build_image_map():
    """Map page_no strings '02'..'36' to sorted screenshot paths."""
    files = sorted(DIARY_DIR.glob("*.png"))
    pages = [str(i).zfill(2) for i in range(2, 37)]      # 02..36 = 35 pages
    if len(files) != len(pages):
        print(f"  WARNING: expected 35 images, found {len(files)}")
    return {pg: fp for pg, fp in zip(pages, files)}

# -----------------------------------------------------------------------------
# Preprocessing
# -----------------------------------------------------------------------------

def mask_pink(img):
    """Replace pink/magenta decorative elements with white to reduce false circles."""
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m1   = cv2.inRange(hsv, (0,   80, 80), (15,  255, 255))
    m2   = cv2.inRange(hsv, (140, 80, 80), (180, 255, 255))
    pink = cv2.bitwise_or(m1, m2)
    pink = cv2.dilate(pink, np.ones((5, 5), np.uint8), iterations=3)
    out  = img.copy()
    out[pink > 0] = [255, 255, 255]
    return out

# -----------------------------------------------------------------------------
# Circle detection primitives
# -----------------------------------------------------------------------------

def hough(img, min_r, max_r, param2=18, min_dist=15, param1=80, dp=1.2):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.5)
    raw  = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT,
        dp=dp, minDist=min_dist,
        param1=param1, param2=param2,
        minRadius=min_r, maxRadius=max_r
    )
    if raw is None:
        return []
    return [(int(c[0]), int(c[1]), int(c[2])) for c in raw[0]]

def crop_region(circles, h, w, top=0.10, bot=0.92, left=0.02, right=0.98):
    y0, y1 = int(h * top),  int(h * bot)
    x0, x1 = int(w * left), int(w * right)
    return [(x, y, r) for x, y, r in circles
            if y0 <= y <= y1 and x0 <= x <= x1]

def row_group(circles, tol=12):
    """Cluster circles into rows by Y proximity; each row sorted by X."""
    if not circles:
        return []
    by_y = sorted(circles, key=lambda c: c[1])
    rows, cur = [], [by_y[0]]
    for c in by_y[1:]:
        if abs(c[1] - cur[-1][1]) <= tol:
            cur.append(c)
        else:
            rows.append(sorted(cur, key=lambda c: c[0]))
            cur = [c]
    rows.append(sorted(cur, key=lambda c: c[0]))
    return rows

# -----------------------------------------------------------------------------
# Column-based detection (for flat Yes/No pages)
# -----------------------------------------------------------------------------

def col_cluster(circles, tol=35):
    """
    Cluster circles by X into columns.
    Returns list of (x_centroid, [circles_sorted_by_y]) sorted by x_centroid.
    """
    if not circles:
        return []
    by_x = sorted(circles, key=lambda c: c[0])
    cols, cur = [], [by_x[0]]
    for c in by_x[1:]:
        cur_cx = sum(cc[0] for cc in cur) / len(cur)
        if c[0] - cur_cx <= tol:
            cur.append(c)
        else:
            cx = int(sum(cc[0] for cc in cur) / len(cur))
            cols.append((cx, sorted(cur, key=lambda cc: cc[1])))
            cur = [c]
    cx = int(sum(cc[0] for cc in cur) / len(cur))
    cols.append((cx, sorted(cur, key=lambda cc: cc[1])))
    return sorted(cols, key=lambda c: c[0])


def pick_yn_columns(cols, n_fields, max_x_sep=450):
    """
    From all detected X-columns, pick the pair whose counts are closest to
    n_fields and whose X positions are within max_x_sep of each other.
    Returns (yes_circles, no_circles) — left column first.
    """
    if len(cols) < 2:
        return [], []

    min_count = max(1, n_fields // 2)
    valid = [(cx, cs) for cx, cs in cols if len(cs) >= min_count]
    if len(valid) < 2:
        return [], []

    best_score = float('inf')
    best_pair  = (valid[0], valid[1])

    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            cx_i, cs_i = valid[i]
            cx_j, cs_j = valid[j]
            if abs(cx_i - cx_j) > max_x_sep:
                continue
            score = abs(len(cs_i) - n_fields) + abs(len(cs_j) - n_fields)
            if score < best_score:
                best_score = score
                best_pair  = (valid[i], valid[j])

    # Left column = YES, right column = NO
    pair = sorted(best_pair, key=lambda c: c[0])
    yes_col = trim_column(pair[0][1], n_fields)
    no_col  = trim_column(pair[1][1], n_fields)
    return yes_col, no_col


def trim_column(circles, n_fields):
    """
    If there are more circles than n_fields, select the best subset of
    n_fields circles with the most uniform vertical spacing.
    This filters out noise circles from header/footer areas.
    """
    if len(circles) <= n_fields:
        return circles
    
    # Circles are already sorted by Y
    # Try every contiguous window of n_fields circles
    # Pick the one with the lowest variance in vertical gaps
    best_score = float('inf')
    best_start = 0
    
    for start in range(len(circles) - n_fields + 1):
        window = circles[start:start + n_fields]
        if n_fields < 2:
            best_start = start
            break
        gaps = [window[k+1][1] - window[k][1] for k in range(len(window) - 1)]
        mean_gap = sum(gaps) / len(gaps)
        if mean_gap < 10:
            continue  # gaps too small — likely noise cluster
        variance = sum((g - mean_gap) ** 2 for g in gaps) / len(gaps)
        if variance < best_score:
            best_score = variance
            best_start = start
    
    return circles[best_start:best_start + n_fields]

# -----------------------------------------------------------------------------
# Flat Yes/No page handler  (column-based)
# -----------------------------------------------------------------------------

def handle_flat(img, schema):
    """
    Handles all non-schedule pages:
      summary_checklist, done_and_report, next_steps, query,
      chemotherapy_status, treatment_plan, start_new_tracker
    Returns list of {field_name, bubbles}.
    """
    h, w = img.shape[:2]

    fields   = [f for f in schema.get("fields", []) if f.get("options")]
    n_fields = len(fields)
    if n_fields == 0:
        return []

    yes_col, no_col = [], []

    # Strategy 1: Use HSV saturation channel to isolate pink circles
    # Pink OMR bubbles have high saturation on white background (low saturation)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]  # Saturation channel: pink areas are bright, white areas are dark

    # Threshold saturation to get pink regions, then find circles
    _, sat_bin = cv2.threshold(sat, 40, 255, cv2.THRESH_BINARY)
    # Erode to separate connected pink blobs, then dilate to restore size
    kernel = np.ones((3, 3), np.uint8)
    sat_clean = cv2.erode(sat_bin, kernel, iterations=1)
    sat_clean = cv2.dilate(sat_clean, kernel, iterations=1)

    # Use Hough on the saturation-thresholded image
    sat_blur = cv2.GaussianBlur(sat_clean, (5, 5), 1.5)
    raw = cv2.HoughCircles(
        sat_blur, cv2.HOUGH_GRADIENT,
        dp=1.2, minDist=20,
        param1=80, param2=14,
        minRadius=12, maxRadius=26
    )
    circles_sat = []
    if raw is not None:
        circles_sat = [(int(c[0]), int(c[1]), int(c[2])) for c in raw[0]]

    cropped_sat = crop_region(circles_sat, h, w, top=0.15, bot=0.92, left=0.15, right=0.99)
    if len(cropped_sat) >= 2:
        cols = col_cluster(cropped_sat, tol=35)
        yes_col, no_col = pick_yn_columns(cols, n_fields)

    # Strategy 2: Detect on original grayscale (no pink masking)
    if not yes_col or not no_col or len(yes_col) < n_fields or len(no_col) < n_fields:
        circles_orig = hough(img, min_r=12, max_r=26, param2=16, min_dist=20, param1=70, dp=1.2)
        cropped_orig = crop_region(circles_orig, h, w, top=0.15, bot=0.92, left=0.15, right=0.99)
        if len(cropped_orig) >= 2:
            cols2 = col_cluster(cropped_orig, tol=35)
            y2, n2 = pick_yn_columns(cols2, n_fields)
            if (len(y2) + len(n2)) > (len(yes_col) + len(no_col)):
                yes_col, no_col = y2, n2
                print(f"    ~ original-image pass improved: {len(yes_col)} YES, {len(no_col)} NO")

    # Strategy 3: Pink-masked detection (good for pages with lots of decorative elements)
    if not yes_col or not no_col or len(yes_col) < n_fields or len(no_col) < n_fields:
        clean = mask_pink(img)
        circles_mask = hough(clean, min_r=12, max_r=26, param2=17, min_dist=20)
        cropped_mask = crop_region(circles_mask, h, w, top=0.15, bot=0.92, left=0.15, right=0.99)
        if len(cropped_mask) >= 2:
            cols3 = col_cluster(cropped_mask, tol=35)
            y3, n3 = pick_yn_columns(cols3, n_fields)
            if (len(y3) + len(n3)) > (len(yes_col) + len(no_col)):
                yes_col, no_col = y3, n3
                print(f"    ~ pink-masked pass improved: {len(yes_col)} YES, {len(no_col)} NO")

    # Strategy 4: Fallback with very loose params
    if not yes_col and not no_col:
        print(f"    ! all passes failed, trying fallback")
        circles4 = hough(img, min_r=10, max_r=30, param2=12, min_dist=18, param1=60, dp=1.0)
        cropped4 = crop_region(circles4, h, w, top=0.08, bot=0.94, left=0.10, right=0.99)
        cols4 = col_cluster(cropped4, tol=40)
        yes_col, no_col = pick_yn_columns(cols4, n_fields)
        if yes_col or no_col:
            print(f"    ~ fallback succeeded: {len(yes_col)} YES, {len(no_col)} NO")
        else:
            print(f"    ! all detection failed: {len(circles4)} circles, {len(cols4)} cols")
    else:
        print(f"    columns: YES x={yes_col[0][0] if yes_col else '?'} ({len(yes_col)} circles), "
              f"NO ({len(no_col)} circles)")

    # Build output — one bubble per field from each column, sorted by Y
    result = []
    for i, fld in enumerate(fields):
        opts    = fld.get("options", [])
        bubbles = []
        if i < len(yes_col):
            b = yes_col[i]
            bubbles.append({"option": opts[0], "x": b[0], "y": b[1], "r": b[2]})
        elif opts:
            print(f"    ! no YES bubble for '{fld['field_name']}'")

        if len(opts) > 1:
            if i < len(no_col):
                b = no_col[i]
                bubbles.append({"option": opts[1], "x": b[0], "y": b[1], "r": b[2]})
            else:
                print(f"    ! no NO bubble for '{fld['field_name']}'")

        result.append({"field_name": fld["field_name"], "bubbles": bubbles})
    return result

# -----------------------------------------------------------------------------
# Schedule page handler
# -----------------------------------------------------------------------------

def handle_schedule(img, schema):
    """
    Handles schedule pages with DD/MM/YY date fields + Status + Yes/No.
    Returns list of section/field dicts matching bubble_coordinates format.
    """
    h, w = img.shape[:2]

    # Pass 1: small circles = date bubbles (DD / MM / YY)
    small  = hough(img, min_r=5, max_r=12, param2=22, min_dist=9, param1=70, dp=1.0)
    small  = crop_region(small, h, w, top=0.20)   # skip header noise
    s_rows = row_group(small, tol=8)

    # Classify each row by width/count:
    #   DD: wide (x_range >= 40% of width) and many circles (n >= 14)
    #   MM: medium width (15% <= x_range < 55%) and 9-13 circles
    #   YY: narrow (x_range < 15%) and 2-5 circles
    date_rows = []
    i = 0
    while i < len(s_rows):
        n   = len(s_rows[i])
        row = s_rows[i]
        if n == 0:
            i += 1
            continue
        x_range = max(c[0] for c in row) - min(c[0] for c in row)
        x_pct   = x_range / w
        y_avg   = sum(c[1] for c in row) // n

        if n >= 14 and x_pct >= 0.40:
            # Possibly two sub-rows for DD; try to merge with next
            if i + 1 < len(s_rows):
                nxt = s_rows[i + 1]
                n2  = len(nxt)
                x2  = max(c[0] for c in nxt) - min(c[0] for c in nxt)
                if n2 >= 10 and x2 / w >= 0.40:
                    merged = sorted(row + nxt, key=lambda c: c[0])
                    date_rows.append(("DD", merged, y_avg))
                    i += 2
                    continue
            date_rows.append(("DD", row, y_avg))
            i += 1
        elif 9 <= n <= 13 and 0.15 <= x_pct < 0.55:
            date_rows.append(("MM", row, y_avg))
            i += 1
        elif 2 <= n <= 5 and x_pct < 0.15:
            date_rows.append(("YY", row, y_avg))
            i += 1
        else:
            i += 1   # noise

    # Split date_rows into section groups by Y-position gaps.
    # Each schedule page has 1-2 date grids stacked vertically.
    # We detect the gap between them to split into separate groups.
    # Within each group, sort by type (YY, DD, MM) for proper consumption.
    def split_into_section_groups(rows):
        """Split date rows into groups based on Y-position gaps."""
        if not rows:
            return []

        # Sort by Y position (physical order on page)
        rows_by_y = sorted(rows, key=lambda r: r[2])
        
        # Find the largest Y gap to split sections
        groups = []
        current_group = [rows_by_y[0]]
        
        for j in range(1, len(rows_by_y)):
            y_gap = rows_by_y[j][2] - rows_by_y[j-1][2]
            # A gap > 100px indicates a new section
            if y_gap > 100:
                groups.append(current_group)
                current_group = [rows_by_y[j]]
            else:
                current_group.append(rows_by_y[j])
        groups.append(current_group)
        
        # Within each group, sort by type order: DD first, then MM, then YY
        _TYPE_ORDER = {"DD": 0, "MM": 1, "YY": 2}
        for g in groups:
            g.sort(key=lambda x: _TYPE_ORDER.get(x[0], 9))
        
        return groups

    section_groups = split_into_section_groups(date_rows)
    
    print(f"  date_rows: {[(t, len(c)) for t, c, _ in date_rows]}")
    print(f"  section_groups: {len(section_groups)} groups with {[len(g) for g in section_groups]} rows each")

    # Pass 2: medium circles = Status (4) / Yes-No (2)
    # Apply pink masking so decorative boxes don't create false circles
    clean  = mask_pink(img)
    medium = hough(clean, min_r=13, max_r=26, param2=18, min_dist=18)
    # top=0.20 skips header noise; right=0.86 skips page-number column on far right
    medium = crop_region(medium, h, w, top=0.20, bot=0.92, left=0.02, right=0.86)
    m_rows = row_group(medium, tol=14)

    med_cls = []
    for row in m_rows:
        n = len(row)
        if 3 <= n <= 6:        # Status: accept 3-6 (one circle may be missed)
            med_cls.append(("Status", row[:4]))
        elif n == 2:
            med_cls.append(("YesNo", row))

    print(f"  schedule: {len(date_rows)} date-rows, {len(med_cls)} med-rows")

    # Build output from schema
    sections_schema = schema.get("sections", [])
    result = []
    gi, mi = 0, 0   # gi = section group index, mi = medium row index

    def get_date_from_group(group, part_type):
        """Find and remove a date row of the given type from the group."""
        for j, entry in enumerate(group):
            if entry[0] == part_type:
                circles = sorted(entry[1], key=lambda c: c[0])
                group.pop(j)
                return circles
        return []

    def next_med(expected_type):
        nonlocal mi
        if mi < len(med_cls):
            entry = med_cls[mi]; mi += 1
            return entry[1]
        return []

    for sec in sections_schema:
        if "section_name" in sec:
            sname = sec["section_name"]
            s_out = {"section_name": sname, "fields": []}

            # Determine which section group to use
            has_date = any(f.get("format") == "DD/MM/YY" for f in sec.get("fields", []))
            current_group = section_groups[gi] if gi < len(section_groups) else []
            if has_date and current_group:
                gi += 1  # advance to next group for next section

            for fld in sec.get("fields", []):
                fname = fld["field_name"]
                fmt   = fld.get("format", "")
                opts  = fld.get("options", [])

                if fmt == "DD/MM/YY":
                    sub_schema = fld.get("sub_fields", {})
                    fc = {"field_name": fname, "format": fmt, "sub_fields": {}}
                    for part in ("DD", "MM", "YY"):
                        part_opts    = sub_schema.get(part, [])
                        part_circles = get_date_from_group(current_group, part)
                        fc["sub_fields"][part] = [
                            {"option": part_opts[k],
                             "x": part_circles[k][0],
                             "y": part_circles[k][1],
                             "r": part_circles[k][2]}
                            for k in range(min(len(part_opts), len(part_circles)))
                        ]
                    s_out["fields"].append(fc)
                else:
                    fc  = {"field_name": fname, "bubbles": []}
                    row = next_med("Status" if len(opts) == 4 else "YesNo")
                    fc["bubbles"] = [
                        {"option": opts[k], "x": row[k][0],
                         "y": row[k][1], "r": row[k][2]}
                        for k in range(min(len(opts), len(row)))
                    ]
                    s_out["fields"].append(fc)

            result.append(s_out)

        elif "field_name" in sec:
            fname = sec["field_name"]
            opts  = sec.get("options", [])
            row   = next_med("YesNo")
            fc    = {
                "field_name": fname,
                "bubbles": [
                    {"option": opts[k], "x": row[k][0],
                     "y": row[k][1], "r": row[k][2]}
                    for k in range(min(len(opts), len(row)))
                ]
            }
            result.append(fc)

    return result

# -----------------------------------------------------------------------------
# Debug: draw detected circles on a copy of the image
# -----------------------------------------------------------------------------

def save_debug_image(img, page_no, page_entry):
    DEBUG_DIR.mkdir(exist_ok=True)
    vis = img.copy()

    def dot(x, y, r, color):
        cv2.circle(vis, (x, y), r, color, 2)
        cv2.circle(vis, (x, y), 2, color, -1)

    if "fields" in page_entry:
        for fld in page_entry["fields"]:
            for b in fld.get("bubbles", []):
                dot(b["x"], b["y"], b["r"], (0, 200, 0))

    elif "sections" in page_entry:
        for sec in page_entry["sections"]:
            if "fields" in sec:
                for fld in sec["fields"]:
                    if "sub_fields" in fld:
                        for blist in fld["sub_fields"].values():
                            for b in blist:
                                dot(b["x"], b["y"], b.get("r", 9), (255, 120, 0))
                    else:
                        for b in fld.get("bubbles", []):
                            dot(b["x"], b["y"], b["r"], (0, 200, 0))
            else:
                for b in sec.get("bubbles", []):
                    dot(b["x"], b["y"], b["r"], (0, 200, 255))

    path = DEBUG_DIR / f"page_{page_no}.png"
    cv2.imwrite(str(path), vis)
    print(f"    debug -> {path.name}")

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main(debug=False, only_page=None):
    cantrac = load_json(CANTRAC_JSON)
    coords  = load_json(COORDS_JSON)
    if "pages" not in coords:
        coords["pages"] = {}

    schema_map = {p["page_no"]: p for p in cantrac["pages"]}
    image_map  = build_image_map()

    for page_no, img_path in sorted(image_map.items()):

        if only_page and page_no != only_page:
            continue

        # Page 02 is already manually calibrated — keep it
        if page_no == "02" and only_page is None:
            print(f"Page 02: already calibrated, skipping")
            continue

        schema = schema_map.get(page_no)
        if schema is None:
            print(f"Page {page_no}: no schema entry, skipping")
            continue

        page_type = schema.get("page_type", "")

        # end_tracker has no bubbles
        if page_type == "end_tracker":
            print(f"Page {page_no} [end_tracker]: no bubbles")
            coords["pages"][page_no] = {
                "page_no": page_no, "_calibrated": True,
                "ref_width": 0, "ref_height": 0,
                "corner_markers": [], "page_number_region": {},
                "fields": []
            }
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Page {page_no}: ERROR - cannot read {img_path.name}")
            continue

        h, w = img.shape[:2]
        print(f"Page {page_no} [{page_type}]  {w}x{h}  <-  {img_path.name}")

        page_entry = {
            "page_no": page_no,
            "_calibrated": True,
            "ref_width":  w,
            "ref_height": h,
            "corner_markers": [],
            "page_number_region": {}
        }

        if page_type == "schedule":
            sections = handle_schedule(img, schema)
            page_entry["sections"] = sections
            n_sec = len([s for s in sections if "section_name" in s])
            n_fld = len([s for s in sections if "field_name" in s])
            print(f"  -> {n_sec} sections  +  {n_fld} top-level fields")
        else:
            fields = handle_flat(img, schema)
            page_entry["fields"] = fields
            n_ok = sum(1 for f in fields if f.get("bubbles"))
            print(f"  -> {len(fields)} fields ({n_ok} with bubbles)")

        if debug:
            save_debug_image(img, page_no, page_entry)

        coords["pages"][page_no] = page_entry

    save_json(COORDS_JSON, coords)
    print("\nDone - bubble_coordinates.json updated.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true",
                    help="Save annotated debug images to debug/")
    ap.add_argument("--page", type=str, default=None,
                    help="Process only this page number (e.g. 03)")
    args = ap.parse_args()
    only = args.page.zfill(2) if args.page else None
    main(debug=args.debug, only_page=only)
