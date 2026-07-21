# =============================================================================
#  diagnose.py  —  Run this first to see what OpenCV actually detects
#  in each photo before running calibrate.py
#
#  python diagnose.py
# =============================================================================

import os, glob
import cv2
import numpy as np

BOARD_COLS = 5
BOARD_ROWS = 7
SQUARE_M   = 0.040
MARKER_M   = 0.030

PANEL_DICT = cv2.aruco.DICT_4X4_50
FLOOR_DICT = cv2.aruco.DICT_5X5_50

IMAGES_FOLDER = "images_folder"


def make_board(dictionary_id):
    d = cv2.aruco.getPredefinedDictionary(dictionary_id)
    b = cv2.aruco.CharucoBoard((BOARD_COLS, BOARD_ROWS), SQUARE_M, MARKER_M, d)
    return b, cv2.aruco.CharucoDetector(b)


def main():
    paths = sorted(
        glob.glob(os.path.join(IMAGES_FOLDER, "*.jpg")) +
        glob.glob(os.path.join(IMAGES_FOLDER, "*.png"))
    )

    if not paths:
        print("No images found in images_folder/")
        return

    panel_board, panel_detector = make_board(PANEL_DICT)
    floor_board,  floor_detector  = make_board(FLOOR_DICT)

    print()
    print(f"  {'FILE':<30}  PANEL CORNERS   FLOOR CORNERS")
    print(f"  {'-'*30}  -------------   -------------")

    for path in paths:
        fname = os.path.basename(path)
        grey  = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)

        _, panel_ids, _, _ = panel_detector.detectBoard(grey)
        _, floor_ids, _, _ = floor_detector.detectBoard(grey)

        panel_n = len(panel_ids) if panel_ids is not None else 0
        floor_n = len(floor_ids)  if floor_ids  is not None else 0

        panel_str = f"{panel_n} corners" if panel_n else "NOT DETECTED"
        floor_str = f"{floor_n} corners" if floor_n else "NOT DETECTED"

        print(f"  {fname:<30}  {panel_str:<15} {floor_str}")

    print()


if __name__ == "__main__":
    main()