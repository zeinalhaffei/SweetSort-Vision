"""Conservative, track-guided separation of touching foreground instances.

The foreground mask remains unchanged. Only the grouping of its pixels into
bounding boxes changes, and only when multiple plausible prior tracks support
a split. This is a geometric heuristic, not instance segmentation.
"""

import numpy as np


def split_touching_component(component, origin, track_boxes, min_area):
    """Return separated global boxes, or [] if a split is not justified.

    component: Boolean mask of one connected component, cropped to its bounding
        rectangle.
    origin: (x, y) of that rectangle in the original image.
    track_boxes: Previous-frame boxes (x, y, width, height) of confirmed tracks.
    min_area: Minimum foreground pixels per resulting instance.
    """
    component = np.asarray(component, dtype=bool)
    height, width = component.shape
    origin_x, origin_y = origin
    seeds = []

    for x, y, w, h in track_boxes:
        if w <= 0 or h <= 0:
            continue

        cx = x + w / 2 - origin_x
        cy = y + h / 2 - origin_y
        ix, iy = int(round(cx)), int(round(cy))
        if not (0 <= ix < width and 0 <= iy < height):
            continue
        if not component[iy, ix]:
            continue

        # The preceding detection must have meaningful foreground support
        # inside this component, not merely a nearby center.
        left = max(0, int(np.floor(x - origin_x)))
        top = max(0, int(np.floor(y - origin_y)))
        right = min(width, int(np.ceil(x + w - origin_x)))
        bottom = min(height, int(np.ceil(y + h - origin_y)))
        support = np.count_nonzero(component[top:bottom, left:right])
        if support < max(min_area, 0.15 * w * h):
            continue
        seeds.append((cx, cy, w, h))

    if len(seeds) < 2:
        return []

    # Reject ambiguous duplicate/near-identical centers rather than create
    # multiple detections from the same uncertain seed.
    for i, (cx, cy, w, h) in enumerate(seeds):
        for other_x, other_y, other_w, other_h in seeds[:i]:
            separation = np.hypot(cx - other_x, cy - other_y)
            if separation < max(2.0, 0.25 * min(w, h, other_w, other_h)):
                return []

    ys, xs = np.nonzero(component)
    owners = np.full(xs.shape, -1, dtype=np.int32)
    best_cost = np.full(xs.shape, np.inf, dtype=np.float64)

    # Partition only foreground pixels using normalized elliptical distance.
    # A thin, elongated potato and a shorter, wider one consequently do not
    # compete as if they were identical circular objects.
    for index, (cx, cy, w, h) in enumerate(seeds):
        cost = ((xs - cx) / max(w / 2, 1.0)) ** 2
        cost += ((ys - cy) / max(h / 2, 1.0)) ** 2
        closer = cost < best_cost
        owners[closer] = index
        best_cost[closer] = cost[closer]

    boxes = []
    for index, (_, _, old_w, old_h) in enumerate(seeds):
        selected = owners == index
        area = int(np.count_nonzero(selected))
        if area < max(min_area, 0.20 * old_w * old_h):
            return []

        instance_x = xs[selected]
        instance_y = ys[selected]
        x1, x2 = int(instance_x.min()), int(instance_x.max())
        y1, y2 = int(instance_y.min()), int(instance_y.max())
        box_w, box_h = x2 - x1 + 1, y2 - y1 + 1

        # A proposed split should not grow a tracked instance dramatically
        # between consecutive frames. Fall back instead of forcing a split.
        if box_w > 1.8 * old_w or box_h > 1.8 * old_h:
            return []
        boxes.append((origin_x + x1, origin_y + y1, box_w, box_h))

    return boxes


def assign_priors_to_components(labels, priors, min_area):
    """Associate each motion prior with at most one foreground component.

    priors contains (track_id, predicted_box). Prefer the component at the
    predicted center when it has sufficient support; otherwise use the
    strongest overlap. Unlike the stage-one rule, a center in a small
    background gap does not immediately remove a valid prior.
    """
    height, width = labels.shape
    groups = {}
    for track_id, (x, y, w, h) in priors:
        if w <= 0 or h <= 0:
            continue
        x1 = max(0, int(np.floor(x)))
        y1 = max(0, int(np.floor(y)))
        x2 = min(width, int(np.ceil(x + w)))
        y2 = min(height, int(np.ceil(y + h)))
        if x1 >= x2 or y1 >= y2:
            continue

        values, counts = np.unique(
            labels[y1:y2, x1:x2], return_counts=True
        )
        support = {
            int(label): int(count)
            for label, count in zip(values, counts)
            if label > 0 and count >= max(min_area, 0.12 * w * h)
        }
        if not support:
            continue

        cx, cy = int(round(x + w / 2)), int(round(y + h / 2))
        center_label = (
            int(labels[cy, cx]) if 0 <= cx < width and 0 <= cy < height
            else 0
        )
        # Prefer a strongly supported center, not a tiny accidental overlap.
        best = max(support, key=support.get)
        if support.get(center_label, 0) >= 0.60 * support[best]:
            best = center_label
        groups.setdefault(best, []).append((track_id, (x, y, w, h)))

    return groups


def partition_tracked_component(component, origin, priors, min_area):
    """Partition a merged region, returning [(track_id, box), ...] or [].

    Use motion-predicted centers and last reliable object sizes rather than
    feeding distorted split boxes back as size priors. The caller must not
    turn a failed split into a normal single-object detection.
    """
    if len(priors) < 2:
        return []
    ox, oy = origin
    ys, xs = np.nonzero(component)
    if not len(xs):
        return []

    seeds = []
    for track_id, (x, y, w, h) in priors:
        if w <= 0 or h <= 0:
            return []
        cx, cy = x + w / 2 - ox, y + h / 2 - oy
        # A prediction may be in a gap in the foreground. Require nearby
        # support, but do not snap different priors to the same pixel.
        normalized_distance = (
            ((xs - cx) / max(w / 2, 1)) ** 2
            + ((ys - cy) / max(h / 2, 1)) ** 2
        )
        if normalized_distance.min() > 0.75 ** 2:
            return []
        for _, px, py, pw, ph in seeds:
            if np.hypot(cx - px, cy - py) < 0.25 * min(w, h, pw, ph):
                return []
        seeds.append((track_id, cx, cy, w, h))

    owners = np.full(xs.shape, -1, dtype=np.int32)
    best = np.full(xs.shape, np.inf)
    for index, (_, cx, cy, w, h) in enumerate(seeds):
        # Blend normalized and isotropic distance. The latter limits the
        # attraction of a large prior far outside its predicted center.
        scale = np.sqrt(w * h)
        cost = (
            0.7 * (((xs - cx) / max(w / 2, 1)) ** 2
                   + ((ys - cy) / max(h / 2, 1)) ** 2)
            + 0.3 * (((xs - cx) ** 2 + (ys - cy) ** 2) / max(scale / 2, 1) ** 2)
        )
        closer = cost < best
        owners[closer] = index
        best[closer] = cost[closer]

    result = []
    for index, (track_id, cx, cy, w, h) in enumerate(seeds):
        selected = owners == index
        if selected.sum() < max(min_area, 0.15 * w * h):
            return []
        xi, yi = xs[selected], ys[selected]
        left, top = int(xi.min()), int(yi.min())
        bw, bh = int(xi.max()) - left + 1, int(yi.max()) - top + 1
        if bw > 2.2 * w or bh > 2.2 * h:
            return []
        if abs(left + bw / 2 - cx) > 0.65 * w:
            return []
        if abs(top + bh / 2 - cy) > 0.65 * h:
            return []
        result.append((track_id, (ox + left, oy + top, bw, bh)))

    return result
