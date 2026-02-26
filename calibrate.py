"""
calibrate.py
Interactive GUI tool to calibrate bubble coordinates for CANTrac diary pages.

USAGE
-----
1. Print the diary page, fill it lightly with a pen (or use a blank printed copy).
2. Take a flat, well-lit photo.  Save it as e.g. page02.jpg
3. Run:
       python calibrate.py --page 02 --image page02.jpg

4. An OpenCV window opens.  For each bubble you are prompted to click,
   LEFT-CLICK on the centre of the bubble.  Press SPACE/ENTER to confirm,
   'r' to redo the last click, 'q' to abort.

5. When done the coordinates are saved to bubble_coordinates.json
   and the server (if running) auto-reloads them.

TIP: Use the  --radius  flag to set the bubble radius in pixels
     (default 24 for a 300-DPI reference image).

DATE ROWS (DD / MM / YY)
------------------------
For date fields you are prompted to click on the FIRST bubble and the LAST
bubble in each row.  The script linearly interpolates all intermediate positions.
This avoids clicking 31 + 12 + 3 = 46 bubbles per date field.

KEYBOARD SHORTCUTS IN THE WINDOW
----------------------------------
  LEFT-CLICK  – place a bubble marker
  SPACE/ENTER – confirm the current click and advance
  r           – redo (remove the last marker and re-click)
  q           – quit without saving
  s           – save progress so far and quit
  +  /  -     – zoom in / out
  scroll      – scroll the image
"""

import argparse
import json
import sys
import copy
from pathlib import Path

import cv2
import numpy as np

BASE_DIR          = Path(__file__).parent
CANTRAC_JSON_PATH = BASE_DIR / "cantrac-json.json"
BUBBLE_COORDS_PATH = BASE_DIR / "bubble_coordinates.json"

# ---------------------------------------------------------------------------
# Globals shared with the OpenCV mouse callback
# ---------------------------------------------------------------------------

_last_click: tuple[int, int] | None = None   # (x, y) in reference coordinates
_click_confirmed = False


def _mouse_cb(event, x, y, flags, param):
    global _last_click, _click_confirmed
    if event == cv2.EVENT_LBUTTONDOWN:
        _last_click      = (x, y)
        _click_confirmed = False


# ---------------------------------------------------------------------------
# Helper: draw state on canvas
# ---------------------------------------------------------------------------

def _draw_state(canvas: np.ndarray, markers: list[tuple], current_prompt: str,
                pending: tuple | None, radius: int):
    vis = canvas.copy()
    # Already confirmed markers
    for (mx, my) in markers:
        cv2.circle(vis, (mx, my), radius, (0, 200, 0), 2)
        cv2.circle(vis, (mx, my), 3, (0, 200, 0), -1)
    # Pending (not yet confirmed)
    if pending:
        cv2.circle(vis, pending, radius, (0, 100, 255), 2)
        cv2.circle(vis, pending, 3, (0, 100, 255), -1)

    # Prompt text
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 56), (0, 0, 0), -1)
    cv2.putText(vis, current_prompt, (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(vis, "SPACE/ENTER=confirm  r=redo  s=save&quit  q=abort",
                (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    return vis


def _wait_for_click(window: str, canvas: np.ndarray,
                    markers: list, prompt: str, radius: int) -> tuple[int, int] | None:
    """
    Block until the user LEFT-CLICKs and confirms with SPACE/ENTER.
    Returns the (x, y) in display pixels, or None if aborted.
    """
    global _last_click, _click_confirmed

    while True:
        vis = _draw_state(canvas, markers, prompt, _last_click, radius)
        cv2.imshow(window, vis)
        key = cv2.waitKey(30) & 0xFF

        if key in (ord(' '), 13):           # SPACE or ENTER
            if _last_click is not None:
                pt = _last_click
                _last_click = None
                return pt
        elif key == ord('r'):
            _last_click = None              # redo
        elif key == ord('q'):
            return None                     # abort
        elif key == ord('s'):
            return "SAVE_AND_QUIT"


# ---------------------------------------------------------------------------
# Interpolate a row of bubbles between first and last
# ---------------------------------------------------------------------------

def _interpolate_row(first: tuple, last: tuple, count: int, r: int, options: list) -> list:
    bubbles = []
    x0, y0 = first
    x1, y1 = last
    for i, opt in enumerate(options):
        if count == 1:
            bx, by = x0, y0
        else:
            t = i / (count - 1)
            bx = int(x0 + t * (x1 - x0))
            by = int(y0 + t * (y1 - y0))
        bubbles.append({"option": opt, "x": bx, "y": by, "r": r})
    return bubbles


# ---------------------------------------------------------------------------
# Main calibration session for one page
# ---------------------------------------------------------------------------

class CalibrationSession:
    def __init__(self, page_no: str, page_schema: dict, existing_coords: dict,
                 image_path: str, radius: int, display_scale: float):
        self.page_no       = page_no.zfill(2)
        self.page_schema   = page_schema
        self.coords        = copy.deepcopy(existing_coords)
        self.image_path    = image_path
        self.radius        = radius
        self.display_scale = display_scale
        self.window        = f"CANTrac Calibrate – Page {self.page_no}"

    # -----------------------------------------------------------------------

    def run(self) -> dict | None:
        """
        Walk through every bubble in the page schema and prompt the user
        to click it.  Returns the completed coords dict, or None if aborted.
        """
        raw = cv2.imread(self.image_path)
        if raw is None:
            print(f"[ERROR] Cannot open image: {self.image_path}")
            return None

        # Scale for display
        s      = self.display_scale
        canvas = cv2.resize(raw, None, fx=s, fy=s) if s != 1.0 else raw.copy()

        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window, _mouse_cb)

        # Dimensions for coordinate mapping (display → reference)
        disp_h, disp_w = canvas.shape[:2]
        ref_w = self.coords.get("ref_width",  raw.shape[1])
        ref_h = self.coords.get("ref_height", raw.shape[0])
        sx    = ref_w / disp_w
        sy    = ref_h / disp_h

        confirmed_markers: list[tuple] = []   # display coords, for drawing

        def click_one(prompt: str) -> tuple[int, int] | None | str:
            result = _wait_for_click(self.window, canvas, confirmed_markers, prompt, self.radius)
            return result

        def to_ref(pt: tuple) -> tuple[int, int]:
            return (int(pt[0] * sx), int(pt[1] * sy))

        # ---- Dispatch by page_type ----
        page_type = self.page_schema.get("page_type", "")
        aborted   = False
        save_and_quit = False

        if page_type in ("summary_checklist", "done_and_report"):
            aborted, save_and_quit = self._calibrate_flat_fields(
                click_one, to_ref, confirmed_markers)

        elif page_type == "schedule":
            aborted, save_and_quit = self._calibrate_sections(
                click_one, to_ref, confirmed_markers)

        else:
            # Fallback
            if "fields" in self.page_schema:
                aborted, save_and_quit = self._calibrate_flat_fields(
                    click_one, to_ref, confirmed_markers)

        cv2.destroyWindow(self.window)

        if aborted:
            print("\n[ABORT] No changes saved.")
            return None

        self.coords["_calibrated"] = True
        return self.coords

    # -----------------------------------------------------------------------
    # Flat fields
    # -----------------------------------------------------------------------

    def _calibrate_flat_fields(self, click_one, to_ref, confirmed):
        coords_fields = self.coords.setdefault("fields", [])
        coords_by_name = {c["field_name"]: c for c in coords_fields}

        for field in self.page_schema.get("fields", []):
            fname   = field["field_name"]
            fc      = coords_by_name.setdefault(fname, {"field_name": fname, "bubbles": []})
            options = field.get("options", [])

            new_bubbles = []
            for opt in options:
                prompt = f"[{fname}]  Click bubble for: {opt}"
                result = click_one(prompt)
                if result is None:
                    return True, False
                if result == "SAVE_AND_QUIT":
                    return False, True
                pt_disp = result
                confirmed.append(pt_disp)
                rx, ry = to_ref(pt_disp)
                new_bubbles.append({"option": opt, "x": rx, "y": ry, "r": self.radius})

            fc["bubbles"] = new_bubbles
            if fc not in coords_fields:
                coords_fields.append(fc)
            else:
                for i, c in enumerate(coords_fields):
                    if c["field_name"] == fname:
                        coords_fields[i] = fc
                        break

        return False, False

    # -----------------------------------------------------------------------
    # Schedule sections
    # -----------------------------------------------------------------------

    def _calibrate_sections(self, click_one, to_ref, confirmed):
        coords_sections = self.coords.setdefault("sections", [])
        sec_by_key = {}
        for s in coords_sections:
            k = s.get("section_name") or s.get("field_name")
            sec_by_key[k] = s

        for section in self.page_schema.get("sections", []):
            if "section_name" in section:
                sname = section["section_name"]
                sc = sec_by_key.setdefault(sname, {"section_name": sname, "fields": []})
                sc_fields = sc.setdefault("fields", [])
                sc_by_name = {c["field_name"]: c for c in sc_fields}

                for field in section.get("fields", []):
                    fname = field["field_name"]
                    fc = sc_by_name.setdefault(fname, {"field_name": fname})

                    if field.get("format") == "DD/MM/YY":
                        aborted, squit = self._calibrate_date_field(
                            field, fc, sname, click_one, to_ref, confirmed)
                    else:
                        aborted, squit = self._calibrate_option_field(
                            field, fc, sname, click_one, to_ref, confirmed)

                    if aborted:
                        return True, False
                    if squit:
                        return False, True

                    if fc not in sc_fields:
                        sc_fields.append(fc)
                    else:
                        for i, c in enumerate(sc_fields):
                            if c["field_name"] == fname:
                                sc_fields[i] = fc
                                break

                if sc not in coords_sections:
                    coords_sections.append(sc)
                else:
                    for i, s in enumerate(coords_sections):
                        if s.get("section_name") == sname:
                            coords_sections[i] = sc
                            break

            elif "field_name" in section:
                fname = section["field_name"]
                fc = sec_by_key.setdefault(fname, {"field_name": fname})
                aborted, squit = self._calibrate_option_field(
                    section, fc, "", click_one, to_ref, confirmed)
                if aborted:
                    return True, False
                if squit:
                    return False, True
                if fc not in coords_sections:
                    coords_sections.append(fc)

        return False, False

    # -----------------------------------------------------------------------
    # Date field – click FIRST + LAST of each row, interpolate rest
    # -----------------------------------------------------------------------

    def _calibrate_date_field(self, field, fc, section_label, click_one, to_ref, confirmed):
        sub_fields_schema = field.get("sub_fields", {})
        sub_coords = fc.setdefault("sub_fields", {})

        for part, options in sub_fields_schema.items():
            count = len(options)
            prefix = f"[{section_label} > {field['field_name']} > {part}]"

            # Click first
            r1 = click_one(f"{prefix}  Click FIRST bubble  ({options[0]})")
            if r1 is None:   return True, False
            if r1 == "SAVE_AND_QUIT": return False, True
            confirmed.append(r1)

            if count == 1:
                rx, ry = to_ref(r1)
                sub_coords[part] = [{"option": options[0], "x": rx, "y": ry, "r": self.radius}]
                continue

            # Click last
            r2 = click_one(f"{prefix}  Click LAST bubble  ({options[-1]})")
            if r2 is None:   return True, False
            if r2 == "SAVE_AND_QUIT": return False, True
            confirmed.append(r2)

            first_ref = to_ref(r1)
            last_ref  = to_ref(r2)
            sub_coords[part] = _interpolate_row(first_ref, last_ref, count, self.radius, options)

        return False, False

    # -----------------------------------------------------------------------
    # Generic option field (Yes/No, or Status with 4 options)
    # -----------------------------------------------------------------------

    def _calibrate_option_field(self, field, fc, section_label, click_one, to_ref, confirmed):
        options = field.get("options", [])
        fname   = field["field_name"]
        prefix  = f"[{section_label + ' > ' if section_label else ''}{fname}]"
        bubbles = []

        for opt in options:
            result = click_one(f"{prefix}  Click bubble for: {opt}")
            if result is None:   return True, False
            if result == "SAVE_AND_QUIT": return False, True
            confirmed.append(result)
            rx, ry = to_ref(result)
            bubbles.append({"option": opt, "x": rx, "y": ry, "r": self.radius})

        fc["bubbles"] = bubbles
        return False, False


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="CANTrac bubble coordinate calibration tool")
    parser.add_argument("--page",   required=True,  help="Page number to calibrate (e.g. 02)")
    parser.add_argument("--image",  required=True,  help="Path to reference photo of the page")
    parser.add_argument("--radius", type=int, default=24,
                        help="Bubble radius in reference pixels (default 24 ≈ 2mm at 300 DPI)")
    parser.add_argument("--scale",  type=float, default=0.35,
                        help="Display scale factor (default 0.35 fits A4 on most screens)")
    args = parser.parse_args()

    page_no = args.page.zfill(2)

    # Load cantrac schema
    with open(CANTRAC_JSON_PATH, "r", encoding="utf-8") as f:
        cantrac_data = json.load(f)

    page_schema = None
    for p in cantrac_data.get("pages", []):
        if str(p["page_no"]).zfill(2) == page_no:
            page_schema = p
            break

    if page_schema is None:
        print(f"[ERROR] Page {page_no} not found in cantrac-json.json")
        sys.exit(1)

    # Load existing bubble_coordinates.json
    if BUBBLE_COORDS_PATH.exists():
        with open(BUBBLE_COORDS_PATH, "r", encoding="utf-8") as f:
            bubble_coords = json.load(f)
    else:
        print("[ERROR] bubble_coordinates.json not found.")
        print("        Run  python generate_coord_template.py  first.")
        sys.exit(1)

    existing_page_coords = bubble_coords.get("pages", {}).get(page_no, {
        "page_no": page_no, "ref_width": 2480, "ref_height": 3508
    })

    print(f"\nCANTrac Calibration – Page {page_no}: {page_schema.get('main_heading')}")
    print(f"Image: {args.image}")
    print(f"Radius: {args.radius}px | Display scale: {args.scale}")
    print("="*60)
    print("  LEFT-CLICK  to place a bubble centre")
    print("  SPACE/ENTER to confirm and move to next")
    print("  r           to redo the current click")
    print("  s           to save progress and quit")
    print("  q           to quit without saving")
    print("="*60)

    session = CalibrationSession(
        page_no       = page_no,
        page_schema   = page_schema,
        existing_coords = existing_page_coords,
        image_path    = args.image,
        radius        = args.radius,
        display_scale = args.scale,
    )

    result_coords = session.run()

    if result_coords is None:
        print("Calibration aborted.")
        sys.exit(0)

    # Save
    if "pages" not in bubble_coords:
        bubble_coords["pages"] = {}
    bubble_coords["pages"][page_no] = result_coords

    with open(BUBBLE_COORDS_PATH, "w", encoding="utf-8") as f:
        json.dump(bubble_coords, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] Coordinates for page {page_no} saved to {BUBBLE_COORDS_PATH.name}")
    print("     Restart (or hot-reload) the FastAPI server to use new coordinates.")


if __name__ == "__main__":
    main()
