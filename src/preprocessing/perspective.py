
import cv2
import numpy as np


def order_points(points: np.ndarray) -> np.ndarray:
    """Arrange four points as top-left, top-right,
    bottom-right and bottom-left."""

    points = np.asarray(points, dtype=np.float32)

    if points.shape != (4, 2):
        raise ValueError("Exactly four 2D points are required.")

    ordered = np.zeros((4, 2), dtype=np.float32)

    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(-1)

    ordered[0] = points[np.argmin(sums)]        # Top-left
    ordered[2] = points[np.argmax(sums)]        # Bottom-right
    ordered[1] = points[np.argmin(differences)] # Top-right
    ordered[3] = points[np.argmax(differences)] # Bottom-left

    if len(np.unique(ordered, axis=0)) != 4:
        raise ValueError("The four corner points must be distinct.")

    return ordered


def four_point_transform(image: np.ndarray,
                         points: np.ndarray) -> np.ndarray:
    """Transform a four-corner document region into a rectangle."""

    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    if len(image.shape) not in (2, 3):
        raise ValueError("Unsupported image dimensions.")

    height, width = image.shape[:2]

    ordered = order_points(points)

    if (
        np.any(ordered[:, 0] < 0)
        or np.any(ordered[:, 0] >= width)
        or np.any(ordered[:, 1] < 0)
        or np.any(ordered[:, 1] >= height)
    ):
        raise ValueError("Corner points must be inside the image.")

    tl, tr, br, bl = ordered

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)

    max_width = int(max(width_a, width_b))
    max_height = int(max(height_a, height_b))

    if max_width < 2 or max_height < 2:
        raise ValueError("Document dimensions are too small.")

    destination = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(
        ordered,
        destination
    )

    corrected = cv2.warpPerspective(
        image,
        matrix,
        (max_width, max_height)
    )

    return corrected


def detect_document(image: np.ndarray):
    """
    Attempt to detect a four-corner document boundary.

    Returns four ordered corners or None if detection fails.
    """

    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif len(image.shape) == 2:
        gray = image.copy()
    else:
        raise ValueError("Unsupported image dimensions.")

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    image_area = image.shape[0] * image.shape[1]

    for contour in contours[:20]:
        perimeter = cv2.arcLength(contour, True)

        approximation = cv2.approxPolyDP(
            contour,
            0.02 * perimeter,
            True
        )

        if len(approximation) == 4:
            area = cv2.contourArea(approximation)

            if area < image_area * 0.10:
                continue

            if not cv2.isContourConvex(approximation):
                continue

            points = approximation.reshape(4, 2)

            try:
                return order_points(points)
            except ValueError:
                continue

    return None


def correct_perspective(image: np.ndarray):
    """
    Automatically detect and correct document perspective.

    Returns:
        (corrected_image, success)
    """

    corners = detect_document(image)

    if corners is None:
        return image.copy(), False

    try:
        corrected = four_point_transform(image, corners)
        return corrected, True

    except (ValueError, cv2.error):
        return image.copy(), False
