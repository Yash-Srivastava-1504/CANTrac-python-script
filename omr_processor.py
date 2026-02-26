"""
omr_processor.py
Core OMR (Optical Mark Recognition) engine for CANTrac diary pages.

PIPELINE:
  1. Preprocess image  (grayscale + denoise + threshold)
  2. Detect page number (OCR on a configurable region)
  3. Look up page schema from cantrac-json.json
  4. Look up bubble coordinates from bubble_coordinates.json
  5. (Optional) Perspective-correct the photo using printed corner markers
  6. For every bubble coordinate → check fill ratio
  7. Build and return a structured JSON answer object
"""

import cv2
import numpy as np
import json
import re
import logging
from pathlib import Path
from typing import Optional

try:
    import pytesseract
    import sys
    # On Windows, Tesseract is typically installed here by the UB-Mannheim installer
    if sys.platform == "win32":
        import os
        _tess_paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ]
        for _p in _tess_paths:
            if os.path.isfile(_p):
                pytesseract.pytesseract.tesseract_cmd = _p
                break
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    logging.warning("pytesseract not installed. Page-number OCR will be disabled.")

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# OMRProcessor
# ---------------------------------------------------------------------------

class OMRProcessor:
    """
    Parameters
    ----------
    cantrac_data  : parsed cantrac-json.json  (dict)
    bubble_coords : parsed bubble_coordinates.json  (dict)
    fill_threshold: fraction of dark pixels that counts as "filled" (0-1)
    """

    def __init__(self, cantrac_data: dict, bubble_coords: dict, fill_threshold: float = 0.38):
        self.cantrac_data   = cantrac_data
        self.bubble_coords  = bubble_coords
        self.fill_threshold = fill_threshold
        self._build_page_index()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reload_coords(self, bubble_coords: dict):
        self.bubble_coords = bubble_coords

    def process(self, img: np.ndarray) -> dict:
        """
        Main entry point.  img is a BGR numpy array (from cv2.imdecode).
        Returns a dict that is JSON-serialisable.
        """
        # 1. Preprocess
        gray = self._to_gray(img)

        # 2. Detect page number
        page_no = self._detect_page_number(gray, img)
        if page_no is None:
            return {
                "status": "error",
                "error": "Could not detect page number from image. "
                         "Check that the page-number region is legible and "
                         "the global_config.page_number_region in bubble_coordinates.json is correct."
            }

        # 3. Fetch page schema
        page_data = self.page_index.get(page_no)
        if page_data is None:
            return {
                "status": "error",
                "error": f"Page '{page_no}' not found in cantrac-json.json.",
                "detected_page_no": page_no
            }

        # 4. Fetch coordinates
        page_coords = self.bubble_coords.get("pages", {}).get(page_no)
        if not page_coords:
            return {
                "status": "coordinates_missing",
                "error": f"Bubble coordinates for page '{page_no}' have not been calibrated yet. "
                          "Run calibrate.py for this page first.",
                "page_no": page_no,
                "main_heading": page_data.get("main_heading"),
                "main_heading_hindi": page_data.get("main_heading_hindi"),
                "page_type": page_data.get("page_type")
            }

        # 5. Perspective correction
        aligned = self._align_image(img, page_coords)
        aligned_gray = self._to_gray(aligned)

        # 6 & 7. Detect answers and build response
        page_type = page_data.get("page_type", "")
        answers   = self._detect_answers(aligned_gray, page_data, page_coords)

        return {
            "status": "success",
            "document_title":        self.cantrac_data.get("document_title"),
            "document_title_hindi":  self.cantrac_data.get("document_title_hindi"),
            "code":                  self.cantrac_data.get("code"),
            "page_no":               page_no,
            "main_heading":          page_data.get("main_heading"),
            "main_heading_hindi":    page_data.get("main_heading_hindi"),
            "page_type":             page_type,
            "answers":               answers
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_page_index(self):
        self.page_index = {}
        for page in self.cantrac_data.get("pages", []):
            self.page_index[str(page["page_no"]).zfill(2)] = page

    def _to_gray(self, img: np.ndarray) -> np.ndarray:
        if len(img.shape) == 2:
            return img
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ------------------------------------------------------------------
    # Page-number detection  (OCR)
    # ------------------------------------------------------------------

    def _detect_page_number(self, gray: np.ndarray, original: np.ndarray) -> Optional[str]:
        """
        Crop the page-number region, run Tesseract, return zero-padded 2-digit string.
        Falls back to None if nothing legible found.

        The region is taken from global_config.page_number_region which stores
        x_pct, y_pct, w_pct, h_pct (percentage of image dimensions).
        """
        if not TESSERACT_AVAILABLE:
            logger.error("pytesseract not available – cannot detect page number.")
            return None

        cfg = self.bubble_coords.get("global_config", {})
        pn = cfg.get("page_number_region", {
            "x_pct": 82, "y_pct": 1.5, "w_pct": 12, "h_pct": 5
        })

        h, w = gray.shape[:2]
        x  = int(w * pn["x_pct"]  / 100)
        y  = int(h * pn["y_pct"]  / 100)
        rw = int(w * pn["w_pct"]  / 100)
        rh = int(h * pn["h_pct"]  / 100)

        # Clamp to image bounds
        x  = max(0, min(x,  w - 1))
        y  = max(0, min(y,  h - 1))
        rw = max(1, min(rw, w - x))
        rh = max(1, min(rh, h - y))

        roi = gray[y: y + rh, x: x + rw]

        # Upscale 3× for better OCR accuracy
        roi_up = cv2.resize(roi, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

        # Binarise
        _, roi_bin = cv2.threshold(roi_up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # OCR – digits only, single-word mode
        text = pytesseract.image_to_string(
            roi_bin,
            config="--psm 7 -c tessedit_char_whitelist=0123456789"
        ).strip()

        nums = re.findall(r'\d+', text)
        if nums:
            page_no = nums[0].zfill(2)[:2]
            logger.info(f"Detected page number: {page_no}")
            return page_no

        logger.warning(f"OCR returned no digits in page-number region. Raw OCR text: '{text}'")
        return None

    # ------------------------------------------------------------------
    # Perspective correction
    # ------------------------------------------------------------------

    def _align_image(self, img: np.ndarray, page_coords: dict) -> np.ndarray:
        """
        If 'corner_markers' are defined in page_coords, detect them and warp
        the image to the reference dimensions.  Otherwise return img unchanged.

        Corner markers are small black-filled squares/circles printed at
        (nearly) the 4 corners of the physical diary page.
        """
        markers = page_coords.get("corner_markers")
        if not markers or len(markers) < 4:
            return img

        ref_w = page_coords.get("ref_width",  2480)
        ref_h = page_coords.get("ref_height", 3508)

        # Build destination points (from stored ideal coordinates)
        marker_by_id = {m["id"]: m for m in markers}
        try:
            dst_pts = np.float32([
                [marker_by_id["TL"]["x"], marker_by_id["TL"]["y"]],
                [marker_by_id["TR"]["x"], marker_by_id["TR"]["y"]],
                [marker_by_id["BR"]["x"], marker_by_id["BR"]["y"]],
                [marker_by_id["BL"]["x"], marker_by_id["BL"]["y"]],
            ])
        except KeyError:
            logger.warning("Corner markers missing TL/TR/BL/BR ids – skipping alignment.")
            return img

        # Detect actual marker positions in the photo
        src_pts = self._find_corner_markers(img, dst_pts, ref_w, ref_h)
        if src_pts is None:
            logger.warning("Could not detect corner markers in image – using unaligned image.")
            return img

        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(img, M, (ref_w, ref_h))
        return warped

    def _find_corner_markers(
        self,
        img: np.ndarray,
        dst_pts: np.ndarray,
        ref_w: int,
        ref_h: int
    ) -> Optional[np.ndarray]:
        """
        Detect the 4 corner fiducial squares.
        Search in the 4 quadrants of the image – find the largest dark contour
        in each quadrant (which should be the printed black square marker).
        Returns a (4, 2) float32 array [TL, TR, BR, BL] in image pixel coords,
        or None if detection fails.
        """
        gray = self._to_gray(img)
        h, w = gray.shape[:2]

        # Binarise
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        quadrants = {
            "TL": (0,     0,     w // 4, h // 4),
            "TR": (3*w//4, 0,    w,      h // 4),
            "BR": (3*w//4, 3*h//4, w,    h),
            "BL": (0,     3*h//4, w // 4, h),
        }

        centers = {}
        for qid, (x1, y1, x2, y2) in quadrants.items():
            roi = binary[y1:y2, x1:x2]
            cnts, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                return None
            largest = max(cnts, key=cv2.contourArea)
            M_c = cv2.moments(largest)
            if M_c["m00"] == 0:
                return None
            cx = int(M_c["m10"] / M_c["m00"]) + x1
            cy = int(M_c["m01"] / M_c["m00"]) + y1
            centers[qid] = (cx, cy)

        try:
            src_pts = np.float32([
                centers["TL"], centers["TR"],
                centers["BR"], centers["BL"],
            ])
        except KeyError:
            return None

        return src_pts

    # ------------------------------------------------------------------
    # Answer detection  (dispatch by page_type)
    # ------------------------------------------------------------------

    def _detect_answers(self, gray: np.ndarray, page_data: dict, page_coords: dict) -> list:
        page_type = page_data.get("page_type", "")

        ref_w = page_coords.get("ref_width",  gray.shape[1])
        ref_h = page_coords.get("ref_height", gray.shape[0])
        sx = gray.shape[1] / ref_w
        sy = gray.shape[0] / ref_h

        if page_type in ("summary_checklist", "done_and_report"):
            return self._detect_flat_fields(
                gray,
                page_data.get("fields", []),
                page_coords.get("fields", []),
                sx, sy
            )

        if page_type == "schedule":
            return self._detect_schedule(
                gray,
                page_data.get("sections", []),
                page_coords.get("sections", []),
                sx, sy
            )

        # Unknown type – try flat fields as best effort
        return self._detect_flat_fields(
            gray,
            page_data.get("fields", []),
            page_coords.get("fields", []),
            sx, sy
        )

    # ------------------------------------------------------------------
    # Flat fields  (summary_checklist / done_and_report)
    # ------------------------------------------------------------------

    def _detect_flat_fields(self, gray, schema_fields, coord_fields, sx, sy):
        coords_by_name = {c["field_name"]: c for c in coord_fields}
        results = []

        for field in schema_fields:
            fname = field["field_name"]
            fc    = coords_by_name.get(fname)

            if not fc:
                results.append({
                    "field_name":        fname,
                    "field_name_hindi":  field.get("field_name_hindi"),
                    "options":           field.get("options", []),
                    "selected":          None,
                    "note":              "coordinates_missing"
                })
                continue

            selected = self._read_bubbles(gray, fc.get("bubbles", []), sx, sy)

            results.append({
                "field_name":       fname,
                "field_name_hindi": field.get("field_name_hindi"),
                "options":          field.get("options", []),
                "selected":         selected
            })

        return results

    # ------------------------------------------------------------------
    # Schedule pages  (sections with Date + Status sub-fields)
    # ------------------------------------------------------------------

    def _detect_schedule(self, gray, schema_sections, coord_sections, sx, sy):
        coords_by_key = {}
        for c in coord_sections:
            key = c.get("section_name") or c.get("field_name")
            coords_by_key[key] = c

        results = []

        for section in schema_sections:
            if "section_name" in section:
                sname = section["section_name"]
                sc = coords_by_key.get(sname, {})

                section_result = {
                    "section_name":        sname,
                    "section_name_hindi":  section.get("section_name_hindi"),
                    "fields": []
                }

                s_coord_fields = sc.get("fields", [])
                s_coords_by_name = {c["field_name"]: c for c in s_coord_fields}

                for field in section.get("fields", []):
                    fname = field["field_name"]
                    fc = s_coords_by_name.get(fname)

                    if field.get("format") == "DD/MM/YY":
                        # Date field with sub-bubbles
                        field_result = self._detect_date_field(gray, field, fc, sx, sy)
                    else:
                        # Regular option field (e.g. Status)
                        if not fc:
                            field_result = {
                                "field_name":       fname,
                                "field_name_hindi": field.get("field_name_hindi"),
                                "options":          field.get("options", []),
                                "selected":         None,
                                "note":             "coordinates_missing"
                            }
                        else:
                            selected = self._read_bubbles(gray, fc.get("bubbles", []), sx, sy)
                            field_result = {
                                "field_name":       fname,
                                "field_name_hindi": field.get("field_name_hindi"),
                                "options":          field.get("options", []),
                                "selected":         selected
                            }

                    section_result["fields"].append(field_result)

                results.append(section_result)

            elif "field_name" in section:
                # Top-level standalone field in a schedule (e.g. "Next Appointment Required")
                fname = section["field_name"]
                fc = coords_by_key.get(fname)

                if not fc:
                    results.append({
                        "field_name":       fname,
                        "field_name_hindi": section.get("field_name_hindi"),
                        "options":          section.get("options", []),
                        "selected":         None,
                        "note":             "coordinates_missing"
                    })
                else:
                    selected = self._read_bubbles(gray, fc.get("bubbles", []), sx, sy)
                    results.append({
                        "field_name":       fname,
                        "field_name_hindi": section.get("field_name_hindi"),
                        "options":          section.get("options", []),
                        "selected":         selected
                    })

        return results

    # ------------------------------------------------------------------
    # Date field  (DD / MM / YY each have their own bubble rows)
    # ------------------------------------------------------------------

    def _detect_date_field(self, gray, field_schema, field_coords, sx, sy) -> dict:
        fname = field_schema["field_name"]
        sub_schema = field_schema.get("sub_fields", {})

        if not field_coords:
            return {
                "field_name":       fname,
                "field_name_hindi": field_schema.get("field_name_hindi"),
                "format":           "DD/MM/YY",
                "value":            None,
                "note":             "coordinates_missing"
            }

        date_parts = {}
        sub_coord = field_coords.get("sub_fields", {})

        for part in ("DD", "MM", "YY"):
            bubbles   = sub_coord.get(part, [])
            options   = sub_schema.get(part, [])
            selected  = self._read_bubbles(gray, bubbles, sx, sy)
            date_parts[part] = {
                "options":  options,
                "selected": selected
            }

        # Try to assemble a date string from first selected in each part
        dd = (date_parts["DD"]["selected"] or [None])[0]
        mm = (date_parts["MM"]["selected"] or [None])[0]
        yy = (date_parts["YY"]["selected"] or [None])[0]

        assembled = None
        if dd and mm and yy:
            assembled = f"{dd}/{mm}/{yy}"

        return {
            "field_name":       fname,
            "field_name_hindi": field_schema.get("field_name_hindi"),
            "format":           "DD/MM/YY",
            "value":            assembled,
            "sub_fields":       date_parts
        }

    # ------------------------------------------------------------------
    # Single bubble check
    # ------------------------------------------------------------------

    def _read_bubbles(self, gray: np.ndarray, bubbles: list, sx: float, sy: float) -> list:
        """
        Returns a list of option labels whose bubbles are filled.
        """
        selected = []
        for b in bubbles:
            if b.get("x", 0) == 0 and b.get("y", 0) == 0:
                # Placeholder coordinate – skip
                continue
            cx = int(b["x"] * sx)
            cy = int(b["y"] * sy)
            r  = max(3, int(b.get("r", 20) * min(sx, sy)))
            fill_ratio = self._get_fill_ratio(gray, cx, cy, r)
            logger.debug(f"  bubble '{b.get('option','')}' at ({cx},{cy}) r={r}: "
                         f"fill_ratio={fill_ratio:.3f} (threshold={self.fill_threshold})")
            if fill_ratio > self.fill_threshold:
                selected.append(b["option"])
        return selected

    def _read_bubbles_debug(self, gray: np.ndarray, bubbles: list, sx: float, sy: float) -> list:
        """
        Returns detailed info for each bubble including fill ratio (for debugging).
        """
        details = []
        for b in bubbles:
            if b.get("x", 0) == 0 and b.get("y", 0) == 0:
                continue
            cx = int(b["x"] * sx)
            cy = int(b["y"] * sy)
            r  = max(3, int(b.get("r", 20) * min(sx, sy)))
            fill_ratio = self._get_fill_ratio(gray, cx, cy, r)
            details.append({
                "option": b.get("option", ""),
                "cx": cx, "cy": cy, "r": r,
                "fill_ratio": round(fill_ratio, 4),
                "filled": fill_ratio > self.fill_threshold
            })
        return details

    def _get_fill_ratio(self, gray: np.ndarray, cx: int, cy: int, r: int) -> float:
        """
        Returns the fraction of dark pixels in the circular region.
        """
        h, w = gray.shape[:2]
        # Safety clamp
        x1, y1 = max(0, cx - r), max(0, cy - r)
        x2, y2 = min(w, cx + r), min(h, cy + r)
        if x1 >= x2 or y1 >= y2:
            return 0.0

        mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        cv2.circle(mask, (cx - x1, cy - y1), r, 255, -1)

        roi        = gray[y1:y2, x1:x2]
        total_px   = int(np.sum(mask > 0))
        if total_px == 0:
            return 0.0

        # Dark pixel = pixel value < 128  (filled bubble on white paper)
        dark_px    = int(np.sum((roi < 128) & (mask > 0)))
        return dark_px / total_px

    def _is_filled(self, gray: np.ndarray, cx: int, cy: int, r: int) -> bool:
        """
        Returns True if the circular region centred at (cx, cy) with radius r
        contains more than fill_threshold dark pixels.
        """
        return self._get_fill_ratio(gray, cx, cy, r) > self.fill_threshold
