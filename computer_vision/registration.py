"""Register each camera frame directly to calibration so drift cannot accumulate."""

import cv2
import numpy as np


def features(image, max_side=960, limit=1400):
    h, w = image.shape[:2]
    scale = min(1, max_side / max(h, w))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    keys, descriptors = cv2.SIFT_create(nfeatures=limit).detectAndCompute(gray, None)
    points = np.float32([k.pt for k in keys]).reshape(-1, 2) / scale
    return points, descriptors


def register(reference, image, joints, current_features=None, surfaces=None, inliers=None):
    """Return wall-to-camera homography or None when support is unreliable."""
    source, descriptors = reference
    target, current = current_features if current_features is not None else features(image)
    if len(source) < 12 or len(target) < 12:
        return None
    # Ignore features on the moving climber where possible.
    if len(joints) >= 5:
        body = np.array(list(joints.values()))
        keep = np.any((target < body.min(0) - 10) | (target > body.max(0) + 10), axis=1)
        target, current = target[keep], current[keep]
        if len(target) < 12:
            return None
    pairs = cv2.BFMatcher().knnMatch(descriptors, current, k=2)
    unique = {}
    for a, b in pairs:
        if a.distance >= 0.72 * b.distance:
            continue
        if a.trainIdx not in unique or a.distance < unique[a.trainIdx].distance:
            unique[a.trainIdx] = a
    if len(unique) < 12:
        return None
    src = source[[m.queryIdx for m in unique.values()]]
    dst = target[list(unique)]
    h, w = image.shape[:2]
    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, max(3, max(w, h) * 0.003))
    if (
        matrix is None
        or not np.isfinite(matrix).all()
        or mask.sum() < 12
        or mask.mean() < 0.45
    ):
        return None
    for points in (src, dst):
        hull = cv2.convexHull(points[mask.ravel().astype(bool)])
        if cv2.contourArea(hull) < 0.035 * w * h:
            return None
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    depth = corners @ matrix[2, :2] + matrix[2, 2]
    if depth.min() <= 0 or depth.max() > 4 * depth.min():
        return None
    projected = cv2.perspectiveTransform(corners[None], matrix)[0]
    area = cv2.contourArea(projected, oriented=True)
    if not cv2.isContourConvex(projected) or not 0.1 * w * h < area < 10 * w * h:
        return None
    if surfaces is not None:
        primary = mask.ravel().astype(bool)
        remaining = ~primary
        if remaining.sum() >= 16:
            alternate, support = cv2.findHomography(
                src[remaining], dst[remaining], cv2.RANSAC, max(3, max(w, h) * 0.003)
            )
            if alternate is not None and np.isfinite(alternate).all() and support.sum() >= 14:
                secondary = src[remaining][support.ravel().astype(bool)]
                hull = cv2.convexHull(secondary)
                if cv2.contourArea(hull) >= 0.018 * w * h:
                    surfaces.append((alternate, hull, src[primary], secondary))
    if inliers is not None:
        inliers.append(int(mask.sum()))
    return matrix


def surface_ids(polygons, wall_to_view, surface):
    """Only apply the second plane inside its supporting feature region."""
    alternate, hull, primary, secondary = surface
    ids = []
    for hold_id, polygon in polygons.items():
        centre = cv2.perspectiveTransform(
            np.float32([[polygon.mean(axis=0)]]), wall_to_view
        )[0, 0]
        if cv2.pointPolygonTest(hull, tuple(centre), False) < 0:
            continue
        a = np.linalg.norm(primary - centre, axis=1)
        b = np.linalg.norm(secondary - centre, axis=1)
        if np.partition(b, 3)[:4].mean() < 0.8 * np.partition(a, 3)[:4].mean():
            projected = cv2.perspectiveTransform(np.float32([polygon]), alternate @ wall_to_view)[0]
            original_area = cv2.contourArea(cv2.perspectiveTransform(
                np.float32([polygon]), wall_to_view
            )[0])
            if (np.isfinite(projected).all() and np.abs(projected).max() < 8192
                and 0.15 * original_area < cv2.contourArea(projected) < 6 * original_area):
                ids.append(hold_id)
    return ids


def wall_joints(matrix, joints):
    if matrix is None or not joints:
        return {}
    points = np.array(list(joints.values()), dtype=float)
    mapped = cv2.perspectiveTransform(points[None], np.linalg.inv(matrix))[0]
    return dict(zip(joints, mapped))
