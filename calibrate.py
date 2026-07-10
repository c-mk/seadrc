import os
import sys
import glob
import cv2
import numpy as np

BOARD_COLUMNS = 5
BOARD_ROWS = 7
SQUARE_SIZE_METERS = 0.040
MARKER_SIZE_METERS = 0.030

PANEL_BOARD_DICTIONARY = cv2.aruco.DICT_4X4_50
TABLE_BOARD_DICTIONARY = cv2.aruco.DICT_5X5_50

IMAGES_FOLDER = "images_folder"
MINIMUM_GOOD_IMAGES = 6

AZIMUTH_OFFSET_DEGREES = 0.0


def make_board(dictionary_id):
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    board = cv2.aruco.CharucoBoard(
        (BOARD_COLUMNS, BOARD_ROWS), SQUARE_SIZE_METERS, MARKER_SIZE_METERS, dictionary
    )
    detector = cv2.aruco.CharucoDetector(board)
    return board, detector


def load_images():
    paths = sorted(
        glob.glob(os.path.join(IMAGES_FOLDER, "*.jpg"))
        + glob.glob(os.path.join(IMAGES_FOLDER, "*.png"))
    )
    if not paths:
        print(f"No photos found in '{IMAGES_FOLDER}/'")
        sys.exit(1)
    return paths


def calibrate_camera_from_panel_board(image_paths, panel_board, panel_detector):
    object_point_sets = []
    image_point_sets = []
    image_size = None

    for path in image_paths:
        photo = cv2.imread(path)
        grey_photo = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)

        if image_size is None:
            height, width = grey_photo.shape
            image_size = (width, height)

        corners, ids, _, _ = panel_detector.detectBoard(grey_photo)
        if ids is None or len(ids) < 4:
            print(f"  skipped for calibration: {os.path.basename(path)}")
            continue

        object_points, image_points = panel_board.matchImagePoints(corners, ids)
        if object_points is None or len(object_points) < 4:
            print(f"  skipped for calibration: {os.path.basename(path)}")
            continue

        object_point_sets.append(object_points)
        image_point_sets.append(image_points)

    if len(object_point_sets) < MINIMUM_GOOD_IMAGES:
        print(f"Only {len(object_point_sets)} usable photos for calibration, need at least {MINIMUM_GOOD_IMAGES}.")
        sys.exit(1)

    reprojection_error, camera_matrix, distortion_coefficients, _, _ = cv2.calibrateCamera(
        object_point_sets, image_point_sets, image_size, None, None
    )
    print(f"Calibration accuracy: {reprojection_error:.3f} px reprojection error")
    return camera_matrix, distortion_coefficients


def get_board_rotation(photo_grey, board, detector, camera_matrix, distortion_coefficients):
    corners, ids, _, _ = detector.detectBoard(photo_grey)
    if ids is None or len(ids) < 4:
        return None

    object_points, image_points = board.matchImagePoints(corners, ids)
    if object_points is None or len(object_points) < 4:
        return None

    found_pose, rotation_vector, _ = cv2.solvePnP(
        object_points, image_points, camera_matrix, distortion_coefficients
    )
    if not found_pose:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    return rotation_matrix


def measure_azimuth_and_tilt(image_paths, panel_board, panel_detector, table_board, table_detector,
                              camera_matrix, distortion_coefficients):
    tilt_readings = []
    azimuth_sines = []
    azimuth_cosines = []
    used_count = 0

    for path in image_paths:
        photo = cv2.imread(path)
        photo_grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)

        panel_rotation = get_board_rotation(photo_grey, panel_board, panel_detector, camera_matrix, distortion_coefficients)
        table_rotation = get_board_rotation(photo_grey, table_board, table_detector, camera_matrix, distortion_coefficients)

        if panel_rotation is None or table_rotation is None:
            print(f"  skipped for measurement: {os.path.basename(path)} (one or both boards not found)")
            continue

        panel_normal_camera_frame = panel_rotation[:, 2]
        panel_normal_table_frame = table_rotation.T @ panel_normal_camera_frame

        tilt_degrees = np.degrees(np.arccos(np.clip(panel_normal_table_frame[2], -1.0, 1.0)))
        azimuth_degrees = np.degrees(np.arctan2(panel_normal_table_frame[1], panel_normal_table_frame[0])) % 360

        tilt_readings.append(tilt_degrees)
        azimuth_sines.append(np.sin(np.radians(azimuth_degrees)))
        azimuth_cosines.append(np.cos(np.radians(azimuth_degrees)))
        used_count += 1

    if used_count == 0:
        print("Could not measure any photos — check that both boards are visible and unobstructed.")
        sys.exit(1)

    average_tilt = float(np.mean(tilt_readings))
    tilt_spread = float(np.std(tilt_readings))

    average_azimuth = np.degrees(np.arctan2(np.mean(azimuth_sines), np.mean(azimuth_cosines))) % 360
    average_azimuth = (average_azimuth - AZIMUTH_OFFSET_DEGREES) % 360

    return average_azimuth, average_tilt, tilt_spread, used_count


def main():
    print(f"Reading photos from '{IMAGES_FOLDER}/'...")
    image_paths = load_images()

    panel_board, panel_detector = make_board(PANEL_BOARD_DICTIONARY)
    table_board, table_detector = make_board(TABLE_BOARD_DICTIONARY)

    print("Calibrating camera from the panel board across all photos...")
    camera_matrix, distortion_coefficients = calibrate_camera_from_panel_board(
        image_paths, panel_board, panel_detector
    )

    print("Measuring panel angle in each photo...")
    average_azimuth, average_tilt, tilt_spread, used_count = measure_azimuth_and_tilt(
        image_paths, panel_board, panel_detector, table_board, table_detector,
        camera_matrix, distortion_coefficients
    )

    print()
    print("=" * 40)
    print(f"  Photos used: {used_count} of {len(image_paths)}")
    print(f"  Azimuth: {average_azimuth:.1f} degrees")
    print(f"  Tilt:    {average_tilt:.1f} degrees  (+/- {tilt_spread:.1f} spread across photos)")
    print("=" * 40)

    if tilt_spread > 2.0:
        print()
        print("NOTE: tilt spread is high (>2 deg) across photos — check that the")
        print("panel and table board did not move between shots, and that lighting")
        print("and focus were consistent.")


if __name__ == "__main__":
    main()
