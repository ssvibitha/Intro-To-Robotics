import cv2
import numpy as np
import csv
from pathlib import Path

# --------------------------------------------------
# FILES AND SETTINGS

BASE_DIR = Path(__file__).resolve().parent

CALIBRATION_DIR = BASE_DIR / "calibration_images"
REFERENCE_PATH = BASE_DIR / "reference.jpg"
QUERY_DIR = BASE_DIR / "query_images"

QUERY_PATHS = [
    QUERY_DIR / "query_image1.jpg",
    QUERY_DIR / "query_image2.jpg",
    QUERY_DIR / "query_image3.jpg",
    QUERY_DIR / "query_image4.jpg"
]

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Number of INTERNAL chessboard corners: (columns, rows)
# This example expects 9 internal corners across and 6 down.
CHESSBOARD_SIZE = (9, 6)

RATIO_THRESHOLD = 0.75
MIN_GOOD_MATCHES = 15
MIN_RANSAC_INLIERS = 8
RANSAC_THRESHOLD = 5.0


# --------------------------------------------------
# TASK 1: CALIBRATE THE CAMERA USING CHESSBOARD IMAGES
# --------------------------------------------------

def calibrate_camera():
    print("\n========== CAMERA CALIBRATION ==========")

    extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    calibration_images = []

    for extension in extensions:
        calibration_images.extend(CALIBRATION_DIR.glob(extension))

    calibration_images = sorted(calibration_images)

    if not calibration_images:
        raise FileNotFoundError(
            f"No chessboard images found in: {CALIBRATION_DIR}"
        )

    # Refine detected corner positions
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001
    )

    # Chessboard corner coordinates in the board's coordinate system.
    # Unit spacing is sufficient for estimating the camera matrix.
    object_template = np.zeros(
        (CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3),
        np.float32
    )
    object_template[:, :2] = np.mgrid[
        0:CHESSBOARD_SIZE[0],
        0:CHESSBOARD_SIZE[1]
    ].T.reshape(-1, 2)

    object_points = []
    image_points = []
    image_size = None

    for image_path in calibration_images:
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path.name}")
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        current_size = (gray.shape[1], gray.shape[0])

        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            print(f"Skipping {image_path.name}: image size differs.")
            continue

        found, corners = cv2.findChessboardCorners(
            gray, CHESSBOARD_SIZE, None
        )

        if found:
            corners = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1), criteria
            )
            object_points.append(object_template.copy())
            image_points.append(corners)
            print(f"Chessboard detected: {image_path.name}")
        else:
            print(f"Chessboard not detected: {image_path.name}")

    if len(object_points) < 3:
        raise RuntimeError(
            "At least 3 usable chessboard images are required. "
            "Try 10-20 images for better calibration."
        )

    rms_error, camera_matrix, distortion_coefficients, _, _ = (
        cv2.calibrateCamera(
            object_points,
            image_points,
            image_size,
            None,
            None
        )
    )

    np.savez(
        OUTPUT_DIR / "camera_calibration.npz",
        camera_matrix=camera_matrix,
        distortion_coefficients=distortion_coefficients,
        image_size=np.array(image_size)
    )

    print("\nCalibration completed.")
    print(f"Usable chessboard images: {len(object_points)}")
    print(f"RMS reprojection error: {rms_error:.4f}")
    print("\nCamera matrix K:\n", camera_matrix)
    print("\nDistortion coefficients:\n", distortion_coefficients)

    return camera_matrix, distortion_coefficients, image_size


# --------------------------------------------------
# HELPER: SCALE THE CAMERA MATRIX IF IMAGE SIZE CHANGES
# --------------------------------------------------

def scale_camera_matrix(camera_matrix, calibration_size, query_size):
    calibration_width, calibration_height = calibration_size
    query_width, query_height = query_size

    scaled_matrix = camera_matrix.copy()
    scale_x = query_width / calibration_width
    scale_y = query_height / calibration_height

    scaled_matrix[0, 0] *= scale_x  # fx
    scaled_matrix[0, 2] *= scale_x  # cx
    scaled_matrix[1, 1] *= scale_y  # fy
    scaled_matrix[1, 2] *= scale_y  # cy

    return scaled_matrix


# --------------------------------------------------
# HELPER: DETECT AND MATCH SIFT FEATURES
# --------------------------------------------------

def match_features(reference_gray, query_gray):
    sift = cv2.SIFT_create()

    reference_keypoints, reference_descriptors = (
        sift.detectAndCompute(reference_gray, None)
    )
    query_keypoints, query_descriptors = (
        sift.detectAndCompute(query_gray, None)
    )

    good_matches = []
    homography = None
    inlier_mask = None
    inlier_count = 0

    if (
        reference_descriptors is not None
        and query_descriptors is not None
        and len(reference_descriptors) >= 2
        and len(query_descriptors) >= 2
    ):
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        pairs = matcher.knnMatch(
            reference_descriptors, query_descriptors, k=2
        )

        # Lowe's ratio test removes ambiguous matches.
        for pair in pairs:
            if len(pair) == 2:
                first, second = pair
                if first.distance < RATIO_THRESHOLD * second.distance:
                    good_matches.append(first)

        # Homography needs at least four matching point pairs.
        if len(good_matches) >= 4:
            reference_points = np.float32([
                reference_keypoints[m.queryIdx].pt for m in good_matches
            ]).reshape(-1, 1, 2)

            query_points = np.float32([
                query_keypoints[m.trainIdx].pt for m in good_matches
            ]).reshape(-1, 1, 2)

            homography, inlier_mask = cv2.findHomography(
                reference_points,
                query_points,
                cv2.RANSAC,
                RANSAC_THRESHOLD
            )

            if homography is not None and inlier_mask is not None:
                inlier_mask = inlier_mask.ravel().astype(bool)
                inlier_count = int(np.sum(inlier_mask))

    recognized = (
        len(good_matches) >= MIN_GOOD_MATCHES
        and inlier_count >= MIN_RANSAC_INLIERS
        and homography is not None
    )

    return (
        reference_keypoints,
        query_keypoints,
        good_matches,
        homography,
        inlier_mask,
        inlier_count,
        recognized
    )


# --------------------------------------------------
# HELPER: SAVE MATCHING AND RECOGNITION OUTPUTS
# --------------------------------------------------

def save_results(query_name, reference_image, query_image,
                 reference_gray, query_gray, result):
    (reference_keypoints, query_keypoints, good_matches,
     homography, inlier_mask, inlier_count, recognized) = result

    # Draw only RANSAC inlier matches when a homography was found.
    if homography is not None and inlier_mask is not None:
        match_mask = inlier_mask.astype(np.uint8).tolist()
    else:
        match_mask = None

    match_image = cv2.drawMatches(
        reference_gray,
        reference_keypoints,
        query_gray,
        query_keypoints,
        good_matches,
        None,
        matchesMask=match_mask,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    cv2.imwrite(
        str(OUTPUT_DIR / f"landmark_matches_{query_name}.jpg"),
        match_image
    )

    result_image = query_image.copy()

    if recognized:
        height, width = reference_image.shape[:2]
        corners = np.float32([
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ]).reshape(-1, 1, 2)

        projected_corners = cv2.perspectiveTransform(corners, homography)
        cv2.polylines(
            result_image,
            [np.int32(projected_corners)],
            True,
            (0, 255, 0),
            3
        )
        label = "OBJECT RECOGNIZED"
        color = (0, 180, 0)
    else:
        label = "OBJECT NOT RECOGNIZED"
        color = (0, 0, 255)

    cv2.putText(
        result_image, label, (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
    )
    cv2.imwrite(
        str(OUTPUT_DIR / f"recognition_{query_name}.jpg"),
        result_image
    )

    return match_image, result_image


# --------------------------------------------------
# TASKS 2-5: PROCESS EACH QUERY BEFORE AND AFTER UNDISTORTION
# --------------------------------------------------

def process_query(reference_image, camera_matrix,
                  distortion_coefficients, calibration_size, query_path):
    query_image = cv2.imread(str(query_path))

    if query_image is None:
        print(f"\nSkipping missing/unreadable image: {query_path.name}")
        return None

    query_name = query_path.stem
    print(f"\n========== {query_name} ==========")

    # Convert reference and original query to grayscale.
    reference_gray = cv2.cvtColor(reference_image, cv2.COLOR_BGR2GRAY)
    original_gray = cv2.cvtColor(query_image, cv2.COLOR_BGR2GRAY)

    # Scale the camera matrix if the query resolution differs.
    query_size = (query_image.shape[1], query_image.shape[0])
    adjusted_matrix = scale_camera_matrix(
        camera_matrix, calibration_size, query_size
    )

    # Correct lens distortion.
    undistorted_image = cv2.undistort(
        query_image, adjusted_matrix, distortion_coefficients
    )
    undistorted_gray = cv2.cvtColor(
        undistorted_image, cv2.COLOR_BGR2GRAY
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"undistorted_{query_name}.jpg"),
        undistorted_image
    )

    # Run feature matching on BOTH original and undistorted images.
    before_result = match_features(reference_gray, original_gray)
    after_result = match_features(reference_gray, undistorted_gray)

    before_kp = len(before_result[1])
    before_good = len(before_result[2])
    before_inliers = before_result[5]
    before_recognized = before_result[6]

    after_kp = len(after_result[1])
    after_good = len(after_result[2])
    after_inliers = after_result[5]
    after_recognized = after_result[6]

    print(f"Reference keypoints: {len(before_result[0])}")
    print(f"Query keypoints before undistortion: {before_kp}")
    print(f"Good matches before undistortion: {before_good}")
    print(f"RANSAC inliers before undistortion: {before_inliers}")
    print(f"Recognition before undistortion: {before_recognized}")
    print(f"Query keypoints after undistortion: {after_kp}")
    print(f"Good matches after undistortion: {after_good}")
    print(f"RANSAC inliers after undistortion: {after_inliers}")
    print(f"Recognition after undistortion: {after_recognized}")

    # Save matching and recognition pictures for the undistorted image.
    match_image, result_image = save_results(
        query_name,
        reference_image,
        undistorted_image,
        reference_gray,
        undistorted_gray,
        after_result
    )

    # Keep the assignment's generic filenames for query1.
    if query_name == "query1":
        cv2.imwrite(
            str(OUTPUT_DIR / "undistorted_query.jpg"),
            undistorted_image
        )
        cv2.imwrite(
            str(OUTPUT_DIR / "landmark_matches.jpg"),
            match_image
        )

    # Display the undistorted query and final result.
    cv2.imshow(f"Undistorted {query_name}", undistorted_image)
    cv2.imshow(f"Recognition result {query_name}", result_image)
    cv2.imshow(f"Landmark matches {query_name}", match_image)
    cv2.waitKey(1)

    return [
        query_name,
        len(before_result[0]),
        before_kp,
        before_good,
        before_inliers,
        "RECOGNIZED" if before_recognized else "NOT RECOGNIZED",
        after_kp,
        after_good,
        after_inliers,
        "RECOGNIZED" if after_recognized else "NOT RECOGNIZED"
    ]


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():
    # Step 1: Calibrate the camera using chessboard images.
    camera_matrix, distortion_coefficients, calibration_size = (
        calibrate_camera()
    )

    # Step 2: Load the reference object image.
    reference_image = cv2.imread(str(REFERENCE_PATH))
    if reference_image is None:
        raise FileNotFoundError(
            f"Could not load reference image: {REFERENCE_PATH}"
        )

    print("\nReference object image loaded.")

    # Step 3: Process all query images.
    observation_rows = []

    for query_path in QUERY_PATHS:
        row = process_query(
            reference_image,
            camera_matrix,
            distortion_coefficients,
            calibration_size,
            query_path
        )
        if row is not None:
            observation_rows.append(row)

    # Step 4: Save the measurements for the observation report.
    csv_path = OUTPUT_DIR / "observation_table.csv"
    headers = [
        "Query image",
        "Reference keypoints",
        "Query keypoints before",
        "Good matches before",
        "RANSAC inliers before",
        "Result before",
        "Query keypoints after",
        "Good matches after",
        "RANSAC inliers after",
        "Result after"
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(headers)
        writer.writerows(observation_rows)

    print("\nAll available query images have been processed.")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Observation table saved to: {csv_path}")
    print("Press any key in an image window to close the windows.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, cv2.error) as error:
        print(f"\nERROR: {error}")
