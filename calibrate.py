
import os, sys, glob
import cv2
import numpy as np
 
 
BOARD_COLS        = 5
BOARD_ROWS        = 7
SQUARE_M          = 0.040          # 40 mm
MARKER_M          = 0.030          # 30 mm
 
PANEL_DICT        = cv2.aruco.DICT_4X4_50   # board being measured
FLOOR_DICT        = cv2.aruco.DICT_5X5_50   # floor reference board
 
IMAGES_FOLDER       = "images_folder"
CALIB_IMAGES_FOLDER = "calib_images"   # <-- separate, varied-angle calibration set
MIN_CALIB_IMAGES    = 4
AZIMUTH_OFFSET      = 0.0
MAX_EXPECTED_TILT   = 10.0           # readings above this are flagged and excluded
MAX_ACCEPTABLE_REPROJ_ERR = 1.0      # px; calibration reprojection error above this is suspect
 
 
def make_board(dictionary_id):
    d = cv2.aruco.getPredefinedDictionary(dictionary_id)
    b = cv2.aruco.CharucoBoard((BOARD_COLS, BOARD_ROWS), SQUARE_M, MARKER_M, d)
    return b, cv2.aruco.CharucoDetector(b)
 
 
def load_image_paths(folder):
    paths = sorted(
        glob.glob(os.path.join(folder, "*.jpg")) +
        glob.glob(os.path.join(folder, "*.png"))
    )
    if not paths:
        sys.exit(f"No images found in '{folder}/'")
    return paths
 
 
def calibrate(paths, panel_board, panel_detector):
    """
    IMPORTANT: paths here should come from a DEDICATED calibration image set,
    photographed with the board at many different angles/positions/distances
    (not the same flat, near-identical measurement shots). Calibration quality
    directly limits how small a tilt you can reliably measure.
    """
    obj_pts, img_pts, img_size = [], [], None
 
    for path in paths:
        grey     = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)
        img_size = img_size or (grey.shape[1], grey.shape[0])
 
        corners, ids, _, _ = panel_detector.detectBoard(grey)
        if ids is None or len(ids) < 4:
            continue
 
        op, ip = panel_board.matchImagePoints(corners, ids)
        if op is not None and len(op) >= 4:
            obj_pts.append(op)
            img_pts.append(ip)
 
    if len(obj_pts) < MIN_CALIB_IMAGES:
        sys.exit(f"Only {len(obj_pts)} usable calibration photos (need {MIN_CALIB_IMAGES}).")
 
    err, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
        obj_pts, img_pts, img_size, None, None
    )
 
    print(f"\n[Calibration] Used {len(obj_pts)} images. "
          f"Reprojection error: {err:.4f} px")
    if err > MAX_ACCEPTABLE_REPROJ_ERR:
        print(f"  WARNING: reprojection error above {MAX_ACCEPTABLE_REPROJ_ERR} px threshold. "
              f"Calibration quality is likely too poor to trust small-tilt readings.\n"
              f"  Recommend re-shooting calibration images at more varied angles/positions.")
 
    return camera_matrix, dist_coeffs, err
 
 
def get_rotation_matrix_ippe(grey, board, detector, camera_matrix, dist_coeffs, label=""):
    """
    Uses solvePnPGeneric with SOLVEPNP_IPPE, which is designed for planar
    targets and explicitly handles the pose ambiguity that plain solvePnP
    can fall into for near-flat boards. Returns the lowest-reprojection-error
    solution, plus diagnostic info about how ambiguous the pose was.
    """
    corners, ids, _, _ = detector.detectBoard(grey)
    if ids is None or len(ids) < 4:
        return None, None
 
    op, ip = board.matchImagePoints(corners, ids)
    if op is None or len(op) < 4:
        return None, None
 
    ok, rvecs, tvecs, reproj_errors = cv2.solvePnPGeneric(
        op, ip, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_IPPE
    )
    if not ok or rvecs is None or len(rvecs) == 0:
        return None, None
 
    reproj_errors = np.array(reproj_errors).flatten()
    best_idx = int(np.argmin(reproj_errors))
 
    # Diagnostic: if there are 2 candidate solutions and their reprojection
    # errors are close, the pose is genuinely ambiguous from this view alone.
    ambiguous = False
    if len(reproj_errors) > 1:
        err_gap = abs(reproj_errors[0] - reproj_errors[1])
        ambiguous = err_gap < 0.5  # heuristic threshold, tune as needed
        if ambiguous:
            print(f"  [{label}] WARNING: pose ambiguity detected "
                  f"(candidate errors {reproj_errors[0]:.3f} vs {reproj_errors[1]:.3f} px)")
 
    R, _ = cv2.Rodrigues(rvecs[best_idx])
    return R, reproj_errors[best_idx]
 
 
def measure_tilt_for_each_image(paths, panel_board, panel_detector, floor_board, floor_detector,
                                 camera_matrix, dist_coeffs):
    """
    Measure the tilt of the top panel for each image in the folder,
    using IPPE-based pose solving and reporting reprojection error
    alongside each tilt so bad frames are easy to spot.
    """
    print("\nCalculating tilt for each image...\n")
    print(f"{'FILE':<36}  {'TILT':>8}  {'PANEL_ERR':>10}  {'FLOOR_ERR':>10}")
    print(f"{'-' * 36}  {'-'*8}  {'-'*10}  {'-'*10}")
 
    tilts = []
 
    for path in paths:
        grey = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)
        fname = os.path.basename(path)
 
        panel_R, panel_err = get_rotation_matrix_ippe(
            grey, panel_board, panel_detector, camera_matrix, dist_coeffs, label=f"{fname} panel"
        )
        floor_R, floor_err = get_rotation_matrix_ippe(
            grey, floor_board, floor_detector, camera_matrix, dist_coeffs, label=f"{fname} floor"
        )
 
        if panel_R is None or floor_R is None:
            print(f"{fname:<36}  {'--':>8}  {'--':>10}  {'--':>10}  (board not detected)")
            continue
 
        panel_normal = floor_R.T @ panel_R[:, 2]
        tilt = float(np.degrees(np.arccos(np.clip(panel_normal[2], -1.0, 1.0))))
 
        flag = "  <-- SUSPECT (>MAX_EXPECTED_TILT)" if tilt > MAX_EXPECTED_TILT else ""
        print(f"{fname:<36}  {tilt:>7.2f}°  {panel_err:>10.3f}  {floor_err:>10.3f}{flag}")
 
        if tilt <= MAX_EXPECTED_TILT:
            tilts.append(tilt)
 
    if tilts:
        print(f"\nMean tilt (excluding flagged readings): {np.mean(tilts):.2f}°  "
              f"(n={len(tilts)}, std={np.std(tilts):.2f}°)")
    else:
        print("\nNo valid (non-flagged) tilt readings.")
 
 
def main():
    # Calibration now uses its own dedicated, varied-angle image set.
    calib_paths = load_image_paths(CALIB_IMAGES_FOLDER)
    measure_paths = load_image_paths(IMAGES_FOLDER)
 
    panel_board, panel_detector = make_board(PANEL_DICT)
    floor_board, floor_detector = make_board(FLOOR_DICT)
 
    camera_matrix, dist_coeffs, calib_err = calibrate(calib_paths, panel_board, panel_detector)
 
    measure_tilt_for_each_image(
        measure_paths, panel_board, panel_detector,
        floor_board, floor_detector,
        camera_matrix, dist_coeffs
    )
 
 
if __name__ == "__main__":
    main()
 
c