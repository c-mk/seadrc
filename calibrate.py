 
import os, sys, glob
import cv2
import numpy as np
 
 
 
BOARD_COLS        = 5
BOARD_ROWS        = 7
SQUARE_M          = 0.040          # 40 mm
MARKER_M          = 0.030          # 30 mm
 
PANEL_DICT        = cv2.aruco.DICT_4X4_50   # board being measured
FLOOR_DICT        = cv2.aruco.DICT_5X5_50   # floor reference board
 
IMAGES_FOLDER     = "images_folder"
MIN_CALIB_IMAGES  = 6
AZIMUTH_OFFSET    = 0.0
MAX_EXPECTED_TILT = 10.0           # readings above this are flagged and excluded
 
 

 
def make_board(dictionary_id):
    d = cv2.aruco.getPredefinedDictionary(dictionary_id)
    b = cv2.aruco.CharucoBoard((BOARD_COLS, BOARD_ROWS), SQUARE_M, MARKER_M, d)
    return b, cv2.aruco.CharucoDetector(b)
 
 
def load_image_paths():
    paths = sorted(
        glob.glob(os.path.join(IMAGES_FOLDER, "*.jpg")) +
        glob.glob(os.path.join(IMAGES_FOLDER, "*.png"))
    )
    if not paths:
        sys.exit(f"No images found in '{IMAGES_FOLDER}/'")
    return paths
 
 
def calibrate(paths, panel_board, panel_detector):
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

    # another set of images for camera calibration
    
 
    return camera_matrix, dist_coeffs, err
 
 
 
def get_rotation_matrix(grey, board, detector, camera_matrix, dist_coeffs):
    corners, ids, _, _ = detector.detectBoard(grey)
    if ids is None or len(ids) < 4:
        return None
 
    op, ip = board.matchImagePoints(corners, ids)
    if op is None or len(op) < 4:
        return None
 
    ok, rvec, _ = cv2.solvePnP(op, ip, camera_matrix, dist_coeffs)
    if not ok:
        return None
 
    R, _ = cv2.Rodrigues(rvec)
    return R
 
 
# --- MEASUREMENT -------------------------------------------------------------
 
def measure(paths, panel_board, panel_detector, floor_board, floor_detector,
            camera_matrix, dist_coeffs):
    readings = []   # (filename, tilt, azimuth, suspicious)
    az_sin, az_cos, tilts = [], [], []
 
    for path in paths:
        grey  = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)
        fname = os.path.basename(path)
 
        panel_R = get_rotation_matrix(grey, panel_board, panel_detector, camera_matrix, dist_coeffs)
        floor_R = get_rotation_matrix(grey, floor_board, floor_detector, camera_matrix, dist_coeffs)
 
        if panel_R is None or floor_R is None:
            readings.append((fname, None, None, False))
            continue
 
        panel_normal = floor_R.T @ panel_R[:, 2]
 
        tilt    = float(np.degrees(np.arccos(np.clip(panel_normal[2], -1.0, 1.0))))
        azimuth = float(np.degrees(np.arctan2(panel_normal[1], panel_normal[0])) % 360)
 
        suspicious = tilt > MAX_EXPECTED_TILT
        readings.append((fname, tilt, azimuth, suspicious))
 
        if not suspicious:
            tilts.append(tilt)            
    
def measure_tilt_for_each_image(paths, panel_board, panel_detector, floor_board, floor_detector,
                                camera_matrix, dist_coeffs):
    """
    Measure the tilt of the top panel for each image in the folder.
    """
    print("\nCalculating tilt for each image...\n")
    print(f"{'FILE':<36}  TILT")
    print(f"{'-' * 36}  ------")

    for path in paths:
        grey = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)
        fname = os.path.basename(path)

        # Get rotation matrices for the panel and floor boards
        panel_R = get_rotation_matrix(grey, panel_board, panel_detector, camera_matrix, dist_coeffs)
        floor_R = get_rotation_matrix(grey, floor_board, floor_detector, camera_matrix, dist_coeffs)

        if panel_R is None or floor_R is None:
            print(f"{fname:<36}  -- (board not detected)")
            continue

        # Calculate the panel's normal vector in the floor's reference frame
        panel_normal = floor_R.T @ panel_R[:, 2]

        # Calculate tilt
        tilt = float(np.degrees(np.arccos(np.clip(panel_normal[2], -1.0, 1.0))))

        print(f"{fname:<36}  {tilt:>6.2f}°")



def main():
    paths = load_image_paths()

    panel_board, panel_detector = make_board(PANEL_DICT)
    floor_board, floor_detector = make_board(FLOOR_DICT)

    camera_matrix, dist_coeffs, calib_err = calibrate(paths, panel_board, panel_detector)

    # Call the new function to measure tilt for each image
    measure_tilt_for_each_image(
        paths, panel_board, panel_detector,
        floor_board, floor_detector,
        camera_matrix, dist_coeffs
    )


if __name__ == "__main__":
    main()