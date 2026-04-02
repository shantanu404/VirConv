#####################
# Based on https://github.com/hongzhenwang/RRPN-revise
# Licensed under The MIT License
# Author: yanyan, scrin@foxmail.com
#####################
import numpy as np
import torch


def _cross_2d(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _signed_area(points: torch.Tensor) -> torch.Tensor:
    if points.shape[0] < 3:
        return points.new_tensor(0.0)
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * torch.sum(x * torch.roll(y, shifts=-1) - y * torch.roll(x, shifts=-1))


def _polygon_area(points: torch.Tensor) -> torch.Tensor:
    return torch.abs(_signed_area(points))


def _line_intersection(p1, p2, q1, q2, eps=1e-8):
    r = p2 - p1
    s = q2 - q1
    denom = _cross_2d(r, s)
    if torch.abs(denom) <= eps:
        return (p1 + p2) * 0.5
    t = _cross_2d(q1 - p1, s) / denom
    return p1 + t * r


def _clip_polygon(subject: torch.Tensor, clip: torch.Tensor, eps=1e-8) -> torch.Tensor:
    if subject.shape[0] == 0:
        return subject

    clip_orientation = _signed_area(clip)

    def inside(point, edge_start, edge_end):
        cross = _cross_2d(edge_end - edge_start, point - edge_start)
        if clip_orientation >= 0:
            return cross >= -eps
        return cross <= eps

    output = subject
    for edge_idx in range(clip.shape[0]):
        input_vertices = output
        if input_vertices.shape[0] == 0:
            break

        edge_start = clip[edge_idx]
        edge_end = clip[(edge_idx + 1) % clip.shape[0]]
        clipped_vertices = []

        prev_vertex = input_vertices[-1]
        prev_inside = inside(prev_vertex, edge_start, edge_end)

        for curr_vertex in input_vertices:
            curr_inside = inside(curr_vertex, edge_start, edge_end)
            if curr_inside:
                if not prev_inside:
                    clipped_vertices.append(
                        _line_intersection(prev_vertex, curr_vertex, edge_start, edge_end, eps)
                    )
                clipped_vertices.append(curr_vertex)
            elif prev_inside:
                clipped_vertices.append(
                    _line_intersection(prev_vertex, curr_vertex, edge_start, edge_end, eps)
                )
            prev_vertex = curr_vertex
            prev_inside = curr_inside

        if clipped_vertices:
            output = torch.stack(clipped_vertices, dim=0)
        else:
            output = input_vertices.new_zeros((0, 2))

    return output


def _rbbox_to_corners(boxes: torch.Tensor) -> torch.Tensor:
    half_dims = boxes[:, 2:4] * 0.5
    base = boxes.new_tensor(
        [[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]]
    )
    corners = base.unsqueeze(0) * half_dims.unsqueeze(1)

    angles = boxes[:, 4]
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    rot = torch.stack(
        (
            torch.stack((cos, -sin), dim=-1),
            torch.stack((sin, cos), dim=-1),
        ),
        dim=1,
    )
    corners = torch.matmul(corners, rot)
    corners += boxes[:, None, :2]
    return corners


def rotate_iou_gpu_eval(boxes, query_boxes, criterion=-1, device_id=0):
    """Compute rotated IoU without numba.

    The interface is kept compatible with the original implementation.
    """
    boxes = np.asarray(boxes)
    query_boxes = np.asarray(query_boxes)
    output_dtype = boxes.dtype if boxes.size else query_boxes.dtype

    num_boxes = boxes.shape[0]
    num_queries = query_boxes.shape[0]
    overlaps = np.zeros((num_boxes, num_queries), dtype=np.float32)
    if num_boxes == 0 or num_queries == 0:
        return overlaps.astype(output_dtype, copy=False)

    del device_id  # Kept for API compatibility with the original numba version.

    with torch.no_grad():
        boxes_t = torch.as_tensor(boxes, dtype=torch.float64)
        query_boxes_t = torch.as_tensor(query_boxes, dtype=torch.float64)

        box_corners = _rbbox_to_corners(boxes_t)
        query_corners = _rbbox_to_corners(query_boxes_t)
        box_areas = boxes_t[:, 2] * boxes_t[:, 3]
        query_areas = query_boxes_t[:, 2] * query_boxes_t[:, 3]

        for box_idx in range(num_boxes):
            subject = box_corners[box_idx]
            area1 = box_areas[box_idx]
            for query_idx in range(num_queries):
                inter_poly = _clip_polygon(subject, query_corners[query_idx])
                if inter_poly.shape[0] < 3:
                    inter_area = subject.new_tensor(0.0)
                else:
                    inter_area = _polygon_area(inter_poly)

                area2 = query_areas[query_idx]
                if criterion == -1:
                    denom = area1 + area2 - inter_area
                elif criterion == 0:
                    denom = area1
                elif criterion == 1:
                    denom = area2
                else:
                    denom = None

                if criterion in (-1, 0, 1):
                    overlaps[box_idx, query_idx] = (
                        0.0 if denom <= 0 else float(inter_area / denom)
                    )
                else:
                    overlaps[box_idx, query_idx] = float(inter_area)

    return overlaps.astype(output_dtype, copy=False)
