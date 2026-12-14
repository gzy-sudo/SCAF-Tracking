import json
import os
import numpy as np
from .geometry_safety import valid_xyxy_rows
from loguru import logger

def _normalize_cost_matrix(cost_matrix, eps=1e-12):
    """Normalize finite costs globally to [0, 1]; lower remains better."""
    cost_matrix = np.asarray(cost_matrix, dtype=np.float32)
    if cost_matrix.size == 0:
        return cost_matrix

    finite_mask = np.isfinite(cost_matrix)
    if not np.any(finite_mask):
        raise ValueError("cost_matrix must contain at least one finite cost")

    finite_values = cost_matrix[finite_mask]
    c_min = np.min(finite_values)
    c_max = np.max(finite_values)
    # Invalid pairs must remain forbidden even when finite costs are constant.
    normalized = np.full_like(cost_matrix, np.inf, dtype=np.float32)
    if c_max - c_min < eps:
        normalized[finite_mask] = 0.0
    else:
        normalized[finite_mask] = (finite_values - c_min) / (c_max - c_min + eps)
    return normalized


def _get_detection_confidences(detections):
    """Extract clipped confidence from [x1, y1, x2, y2, score, ...]."""
    detections = np.asarray(detections)
    if detections.ndim != 2 or detections.shape[1] < 5:
        raise ValueError(
            "detections must have shape [N, >=5], "
            "with confidence stored in column 4."
        )
    scores = detections[:, 4].astype(np.float32)
    if not np.all(np.isfinite(scores)):
        raise ValueError("detection confidences must be finite")
    return np.clip(scores, 0.0, 1.0)



def _diag_cost_distribution(cost_matrix):
    """Return a compact raw cost distribution for diagnostics."""
    values = np.asarray(cost_matrix, dtype=np.float64)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return "empty"

    p0, p25, p50, p75, p100 = np.percentile(
        values, [0, 25, 50, 75, 100]
    )

    return (
        "min={:.6f}, p25={:.6f}, median={:.6f}, "
        "p75={:.6f}, max={:.6f}, mean={:.6f}, n={}"
    ).format(
        float(p0),
        float(p25),
        float(p50),
        float(p75),
        float(p100),
        float(np.mean(values)),
        int(values.size),
    )


def _diag_normalize_cost_matrix(cost_matrix, eps=1e-12):
    """
    Normalize one cost matrix globally to [0, 1].
    Lower cost remains better.
    """
    cost_matrix = np.asarray(cost_matrix, dtype=np.float32)

    if cost_matrix.size == 0:
        return cost_matrix

    finite_mask = np.isfinite(cost_matrix)

    if not np.any(finite_mask):
        return cost_matrix

    finite_values = cost_matrix[finite_mask]
    c_min = np.min(finite_values)
    c_max = np.max(finite_values)

    normalized = np.full_like(
        cost_matrix,
        np.inf,
        dtype=np.float32,
    )

    if c_max - c_min < eps:
        normalized[finite_mask] = 0.0
    else:
        normalized[finite_mask] = (
            finite_values - c_min
        ) / (c_max - c_min + eps)

    return normalized


def _report_seq02_raw_costs(args, geometry_cost, emb_cost):
    """Print raw distributions once per process."""
    if getattr(args, "_seq02_diag_reported", False):
        return

    logger.info(
        "[DIAG] geometry_cost raw distribution: {}",
        _diag_cost_distribution(geometry_cost),
    )

    logger.info(
        "[DIAG] emb_cost raw distribution: {}",
        _diag_cost_distribution(emb_cost),
    )

    args._seq02_diag_reported = True


def intersection_batch(bboxes1, bboxes2):
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)

    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    intersections = w * h
    return intersections

def box_area(bbox):
    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    return area

def iou_batch(bboxes1, bboxes2):
    """
    From SORT: Computes IOU between two bboxes in the form [x1,y1,x2,y2]
    """
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)
    
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    o = wh / ((bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])                                      
        + (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1]) - wh)                                              
    return(o)


def cal_score_dif_batch(bboxes1, bboxes2):
    """
    From SORT: Computes IOU between two bboxes in the form [x1,y1,x2,y2]
    """
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)

    score2 = bboxes2[..., 4]
    score1 = bboxes1[..., 4]

    return (abs(score2 - score1))

def cal_score_dif_batch_two_score(bboxes1, bboxes2):
    """
    From SORT: Computes IOU between two bboxes in the form [x1,y1,x2,y2]
    """
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)

    score2 = bboxes2[..., 5]
    score1 = bboxes1[..., 4]

    return (abs(score2 - score1))

def hmiou(bboxes1, bboxes2):
    """
    Height_Modulated_IoU
    """
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)

    yy11 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    yy12 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])

    yy21 = np.minimum(bboxes1[..., 1], bboxes2[..., 1])
    yy22 = np.maximum(bboxes1[..., 3], bboxes2[..., 3])
    o = (yy12 - yy11) / (yy22 - yy21)

    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    o *= wh / ((bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
        + (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1]) - wh)
    return (o)

def giou_batch(bboxes1, bboxes2):
    """
    :param bbox_p: predict of bbox(N,4)(x1,y1,x2,y2)
    :param bbox_g: groundtruth of bbox(N,4)(x1,y1,x2,y2)
    :return:
    """
    # for details should go to https://arxiv.org/pdf/1902.09630.pdf
    # ensure predict's bbox form
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)

    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    iou = wh / ((bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
        + (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1]) - wh)  

    xxc1 = np.minimum(bboxes1[..., 0], bboxes2[..., 0])
    yyc1 = np.minimum(bboxes1[..., 1], bboxes2[..., 1])
    xxc2 = np.maximum(bboxes1[..., 2], bboxes2[..., 2])
    yyc2 = np.maximum(bboxes1[..., 3], bboxes2[..., 3])
    wc = xxc2 - xxc1 
    hc = yyc2 - yyc1 
    assert((wc > 0).all() and (hc > 0).all())
    area_enclose = wc * hc 
    giou = iou - (area_enclose - wh) / area_enclose
    giou = (giou + 1.)/2.0 # resize from (-1,1) to (0,1)
    return giou

def giou_batch_true(bboxes1, bboxes2):
    """
    :param bbox_p: predict of bbox(N,4)(x1,y1,x2,y2)
    :param bbox_g: groundtruth of bbox(N,4)(x1,y1,x2,y2)
    :return:
    """
    # for details should go to https://arxiv.org/pdf/1902.09630.pdf
    # ensure predict's bbox form
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)

    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    union = ((bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
        + (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1]) - wh)
    iou = wh / union

    xxc1 = np.minimum(bboxes1[..., 0], bboxes2[..., 0])
    yyc1 = np.minimum(bboxes1[..., 1], bboxes2[..., 1])
    xxc2 = np.maximum(bboxes1[..., 2], bboxes2[..., 2])
    yyc2 = np.maximum(bboxes1[..., 3], bboxes2[..., 3])
    wc = xxc2 - xxc1
    hc = yyc2 - yyc1
    assert((wc > 0).all() and (hc > 0).all())
    area_enclose = wc * hc
    giou = iou - (area_enclose - union) / area_enclose
    giou = (giou + 1.)/2.0 # resize from (-1,1) to (0,1)
    return giou

def diou_batch(bboxes1, bboxes2):
    """
    :param bbox_p: predict of bbox(N,4)(x1,y1,x2,y2)
    :param bbox_g: groundtruth of bbox(N,4)(x1,y1,x2,y2)
    :return:
    """
    # for details should go to https://arxiv.org/pdf/1902.09630.pdf
    # ensure predict's bbox form
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)

    # calculate the intersection box
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    iou = wh / ((bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])                                      
        + (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1]) - wh) 

    centerx1 = (bboxes1[..., 0] + bboxes1[..., 2]) / 2.0
    centery1 = (bboxes1[..., 1] + bboxes1[..., 3]) / 2.0
    centerx2 = (bboxes2[..., 0] + bboxes2[..., 2]) / 2.0
    centery2 = (bboxes2[..., 1] + bboxes2[..., 3]) / 2.0

    inner_diag = (centerx1 - centerx2) ** 2 + (centery1 - centery2) ** 2

    xxc1 = np.minimum(bboxes1[..., 0], bboxes2[..., 0])
    yyc1 = np.minimum(bboxes1[..., 1], bboxes2[..., 1])
    xxc2 = np.maximum(bboxes1[..., 2], bboxes2[..., 2])
    yyc2 = np.maximum(bboxes1[..., 3], bboxes2[..., 3])

    outer_diag = (xxc2 - xxc1) ** 2 + (yyc2 - yyc1) ** 2
    diou = iou - inner_diag / outer_diag

    return (diou + 1) / 2.0 # resize from (-1,1) to (0,1)

def ciou_batch(bboxes1, bboxes2):
    """
    :param bbox_p: predict of bbox(N,4)(x1,y1,x2,y2)
    :param bbox_g: groundtruth of bbox(N,4)(x1,y1,x2,y2)
    :return:
    """
    # for details should go to https://arxiv.org/pdf/1902.09630.pdf
    # ensure predict's bbox form
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)

    # calculate the intersection box
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    iou = wh / ((bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])                                      
        + (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1]) - wh) 

    centerx1 = (bboxes1[..., 0] + bboxes1[..., 2]) / 2.0
    centery1 = (bboxes1[..., 1] + bboxes1[..., 3]) / 2.0
    centerx2 = (bboxes2[..., 0] + bboxes2[..., 2]) / 2.0
    centery2 = (bboxes2[..., 1] + bboxes2[..., 3]) / 2.0

    inner_diag = (centerx1 - centerx2) ** 2 + (centery1 - centery2) ** 2

    xxc1 = np.minimum(bboxes1[..., 0], bboxes2[..., 0])
    yyc1 = np.minimum(bboxes1[..., 1], bboxes2[..., 1])
    xxc2 = np.maximum(bboxes1[..., 2], bboxes2[..., 2])
    yyc2 = np.maximum(bboxes1[..., 3], bboxes2[..., 3])

    outer_diag = (xxc2 - xxc1) ** 2 + (yyc2 - yyc1) ** 2
    
    w1 = bboxes1[..., 2] - bboxes1[..., 0]
    h1 = bboxes1[..., 3] - bboxes1[..., 1]
    w2 = bboxes2[..., 2] - bboxes2[..., 0]
    h2 = bboxes2[..., 3] - bboxes2[..., 1]

    # prevent dividing over zero. add one pixel shift
    h2 = h2 + 1.
    h1 = h1 + 1.
    arctan = np.arctan(w2/h2) - np.arctan(w1/h1)
    v = (4 / (np.pi ** 2)) * (arctan ** 2)
    S = 1 - iou 
    alpha = v / (S+v)
    ciou = iou - inner_diag / outer_diag - alpha * v
    
    return (ciou + 1) / 2.0 # resize from (-1,1) to (0,1)


def ct_dist(bboxes1, bboxes2):
    """
        Measure the center distance between two sets of bounding boxes,
        this is a coarse implementation, we don't recommend using it only
        for association, which can be unstable and sensitive to frame rate
        and object speed.
    """
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)

    centerx1 = (bboxes1[..., 0] + bboxes1[..., 2]) / 2.0
    centery1 = (bboxes1[..., 1] + bboxes1[..., 3]) / 2.0
    centerx2 = (bboxes2[..., 0] + bboxes2[..., 2]) / 2.0
    centery2 = (bboxes2[..., 1] + bboxes2[..., 3]) / 2.0

    ct_dist2 = (centerx1 - centerx2) ** 2 + (centery1 - centery2) ** 2

    ct_dist = np.sqrt(ct_dist2)

    # The linear rescaling is a naive version and needs more study
    ct_dist = ct_dist / ct_dist.max()
    return ct_dist.max() - ct_dist # resize to (0,1)


def speed_direction_batch(dets, tracks):
    """
    batch formulation of function 'speed_direction', compute normalized speed from batch bboxes
    @param dets:
    @param tracks:
    @return: normalized speed in batch
    """
    tracks = tracks[..., np.newaxis]
    CX1, CY1 = (dets[:,0] + dets[:,2])/2.0, (dets[:,1]+dets[:,3])/2.0
    CX2, CY2 = (tracks[:,0] + tracks[:,2]) /2.0, (tracks[:,1]+tracks[:,3])/2.0
    dx = CX1 - CX2 
    dy = CY1 - CY2 
    norm = np.sqrt(dx**2 + dy**2) + 1e-6
    dx = dx / norm 
    dy = dy / norm
    return dy, dx # size: num_track x num_det


def linear_assignment(cost_matrix, thresh=0.):
    try:        # [hgx0411] goes here!
        import lap
        if thresh != 0:
            _, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
        else:
            _, x, y = lap.lapjv(cost_matrix, extend_cost=True)
        return np.array([[y[i], i] for i in x if i >= 0])
    except ImportError:
        from scipy.optimize import linear_sum_assignment
        x, y = linear_sum_assignment(cost_matrix)
        return np.array(list(zip(x, y)))


def associate_detections_to_trackers(detections,trackers,iou_threshold = 0.3):
    """
    Assigns detections to tracked object (both represented as bounding boxes)
    Returns 3 lists of matches, unmatched_detections and unmatched_trackers
    """
    if(len(trackers)==0):
        return np.empty((0,2),dtype=int), np.arange(len(detections)), np.empty((0,5),dtype=int)

    iou_matrix = iou_batch(detections, trackers)

    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            matched_indices = linear_assignment(-iou_matrix)
    else:
        matched_indices = np.empty(shape=(0,2))

    unmatched_detections = []
    for d, det in enumerate(detections):
        if(d not in matched_indices[:,0]):
            unmatched_detections.append(d)
    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if(t not in matched_indices[:,1]):
            unmatched_trackers.append(t)

    #filter out matched with low IOU
    matches = []
    for m in matched_indices:
        if(iou_matrix[m[0], m[1]]<iou_threshold):
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1,2))
    if(len(matches)==0):
        matches = np.empty((0,2),dtype=int)
    else:
        matches = np.concatenate(matches,axis=0)

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)


def associate(detections, trackers, iou_threshold, velocities, previous_obs, vdc_weight):    
    if(len(trackers)==0):
        return np.empty((0,2),dtype=int), np.arange(len(detections)), np.empty((0,5),dtype=int)

    Y, X = speed_direction_batch(detections, previous_obs)
    inertia_Y, inertia_X = velocities[:,0], velocities[:,1]
    inertia_Y = np.repeat(inertia_Y[:, np.newaxis], Y.shape[1], axis=1)
    inertia_X = np.repeat(inertia_X[:, np.newaxis], X.shape[1], axis=1)
    diff_angle_cos = inertia_X * X + inertia_Y * Y
    diff_angle_cos = np.clip(diff_angle_cos, a_min=-1, a_max=1)
    diff_angle = np.arccos(diff_angle_cos)
    diff_angle = (np.pi /2.0 - np.abs(diff_angle)) / np.pi

    valid_mask = np.ones(previous_obs.shape[0])
    valid_mask[np.where(previous_obs[:,4]<0)] = 0
    
    iou_matrix = iou_batch(detections, trackers)
    scores = np.repeat(detections[:,-1][:, np.newaxis], trackers.shape[0], axis=1)
    # iou_matrix = iou_matrix * scores # a trick sometiems works, we don't encourage this
    valid_mask = np.repeat(valid_mask[:, np.newaxis], X.shape[1], axis=1)

    angle_diff_cost = (valid_mask * diff_angle) * vdc_weight
    angle_diff_cost = angle_diff_cost.T
    angle_diff_cost = angle_diff_cost * scores

    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            matched_indices = linear_assignment(-(iou_matrix+angle_diff_cost))
    else:
        matched_indices = np.empty(shape=(0,2))

    unmatched_detections = []
    for d, det in enumerate(detections):
        if(d not in matched_indices[:,0]):
            unmatched_detections.append(d)
    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if(t not in matched_indices[:,1]):
            unmatched_trackers.append(t)

    # filter out matched with low IOU
    matches = []
    for m in matched_indices:
        if(iou_matrix[m[0], m[1]]<iou_threshold):
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1,2))
    if(len(matches)==0):
        matches = np.empty((0,2),dtype=int)
    else:
        matches = np.concatenate(matches,axis=0)

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)


def cost_vel(Y, X, trackers, velocities, detections, previous_obs, vdc_weight):
    # Y, X = speed_direction_batch(detections, previous_obs)
    inertia_Y, inertia_X = velocities[:, 0], velocities[:, 1]
    inertia_Y = np.repeat(inertia_Y[:, np.newaxis], Y.shape[1], axis=1)
    inertia_X = np.repeat(inertia_X[:, np.newaxis], X.shape[1], axis=1)
    diff_angle_cos = inertia_X * X + inertia_Y * Y
    diff_angle_cos = np.clip(diff_angle_cos, a_min=-1, a_max=1)
    diff_angle = np.arccos(diff_angle_cos)
    diff_angle = (np.pi / 2.0 - np.abs(diff_angle)) / np.pi

    valid_mask = np.ones(previous_obs.shape[0])
    valid_mask[np.where(previous_obs[:, 4] < 0)] = 0

    # iou_matrix = iou_batch(detections, trackers)
    scores = np.repeat(detections[:, -1][:, np.newaxis], trackers.shape[0], axis=1)
    # iou_matrix = iou_matrix * scores # a trick sometiems works, we don't encourage this
    valid_mask = np.repeat(valid_mask[:, np.newaxis], X.shape[1], axis=1)

    angle_diff_cost = (valid_mask * diff_angle) * vdc_weight
    angle_diff_cost = angle_diff_cost.T
    angle_diff_cost = angle_diff_cost * scores
    return angle_diff_cost

def speed_direction_batch_lt(dets, tracks):
    tracks = tracks[..., np.newaxis]
    CX1, CY1 = dets[:,0], dets[:,1]
    CX2, CY2 = tracks[:,0], tracks[:,1]
    dx = CX1 - CX2
    dy = CY1 - CY2
    norm = np.sqrt(dx**2 + dy**2) + 1e-6
    dx = dx / norm
    dy = dy / norm
    return dy, dx # size: num_track x num_det

def speed_direction_batch_rt(dets, tracks):
    tracks = tracks[..., np.newaxis]
    CX1, CY1 = dets[:,0], dets[:,3]
    CX2, CY2 = tracks[:,0], tracks[:,3]
    dx = CX1 - CX2
    dy = CY1 - CY2
    norm = np.sqrt(dx**2 + dy**2) + 1e-6
    dx = dx / norm
    dy = dy / norm
    return dy, dx # size: num_track x num_det

def speed_direction_batch_lb(dets, tracks):
    tracks = tracks[..., np.newaxis]
    CX1, CY1 = dets[:,2], dets[:,1]
    CX2, CY2 = tracks[:,2], tracks[:,1]
    dx = CX1 - CX2
    dy = CY1 - CY2
    norm = np.sqrt(dx**2 + dy**2) + 1e-6
    dx = dx / norm
    dy = dy / norm
    return dy, dx # size: num_track x num_det

def speed_direction_batch_rb(dets, tracks):
    tracks = tracks[..., np.newaxis]
    CX1, CY1 = dets[:,2], dets[:,3]
    CX2, CY2 = tracks[:,2], tracks[:,3]
    dx = CX1 - CX2
    dy = CY1 - CY2
    norm = np.sqrt(dx**2 + dy**2) + 1e-6
    dx = dx / norm
    dy = dy / norm
    return dy, dx # size: num_track x num_det

def associate_4_points(detections, trackers, iou_threshold, lt, rt, lb, rb, previous_obs, vdc_weight, iou_type=None, args=None):
    if (len(trackers) == 0):
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)

    Y1, X1 = speed_direction_batch_lt(detections, previous_obs)
    Y2, X2 = speed_direction_batch_rt(detections, previous_obs)
    Y3, X3 = speed_direction_batch_lb(detections, previous_obs)
    Y4, X4 = speed_direction_batch_rb(detections, previous_obs)
    YC, XC = speed_direction_batch(detections, previous_obs)
    cost_lt = cost_vel(Y1, X1, trackers, lt, detections, previous_obs, vdc_weight)
    cost_rt = cost_vel(Y2, X2, trackers, rt, detections, previous_obs, vdc_weight)
    cost_lb = cost_vel(Y3, X3, trackers, lb, detections, previous_obs, vdc_weight)
    cost_rb = cost_vel(Y4, X4, trackers, rb, detections, previous_obs, vdc_weight)

    iou_matrix = iou_type(detections, trackers)
    angle_diff_cost = cost_lt + cost_rt + cost_lb + cost_rb

    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            matched_indices = linear_assignment(-(iou_matrix + angle_diff_cost))
    else:
        matched_indices = np.empty(shape=(0, 2))

    unmatched_detections = []
    for d, det in enumerate(detections):
        if (d not in matched_indices[:, 0]):
            unmatched_detections.append(d)
    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if (t not in matched_indices[:, 1]):
            unmatched_trackers.append(t)

    # filter out matched with low IOU
    matches = []
    for m in matched_indices:
        if (iou_matrix[m[0], m[1]] < iou_threshold):
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))
    if (len(matches) == 0):
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)

def associate_4_points_with_score(detections, trackers, iou_threshold, lt, rt, lb, rb, previous_obs, vdc_weight, iou_type=None, args=None):
    if (len(trackers) == 0):
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)

    Y1, X1 = speed_direction_batch_lt(detections, previous_obs)
    Y2, X2 = speed_direction_batch_rt(detections, previous_obs)
    Y3, X3 = speed_direction_batch_lb(detections, previous_obs)
    Y4, X4 = speed_direction_batch_rb(detections, previous_obs)
    cost_lt = cost_vel(Y1, X1, trackers, lt, detections, previous_obs, vdc_weight)
    cost_rt = cost_vel(Y2, X2, trackers, rt, detections, previous_obs, vdc_weight)
    cost_lb = cost_vel(Y3, X3, trackers, lb, detections, previous_obs, vdc_weight)
    cost_rb = cost_vel(Y4, X4, trackers, rb, detections, previous_obs, vdc_weight)
    iou_matrix = iou_type(detections, trackers)
    score_dif = cal_score_dif_batch(detections, trackers)

    angle_diff_cost = cost_lt + cost_rt + cost_lb + cost_rb

    # TCM
    angle_diff_cost -= score_dif * args.TCM_first_step_weight

    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            matched_indices = linear_assignment(-(iou_matrix + angle_diff_cost))
    else:
        matched_indices = np.empty(shape=(0, 2))

    unmatched_detections = []
    for d, det in enumerate(detections):
        if (d not in matched_indices[:, 0]):
            unmatched_detections.append(d)
    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if (t not in matched_indices[:, 1]):
            unmatched_trackers.append(t)

    # filter out matched with low IOU
    matches = []
    for m in matched_indices:
        if (iou_matrix[m[0], m[1]] < iou_threshold):
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))
    if (len(matches) == 0):
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)

def _bbox_to_measurement5(bbox):
    """Convert [x1,y1,x2,y2,score] to the UKF [cx,cy,area,score,aspect] state."""
    x1, y1, x2, y2, score = [float(v) for v in bbox[:5]]
    w = max(1e-6, x2 - x1)
    h = max(1e-6, y2 - y1)
    return np.array([x1 + w / 2.0, y1 + h / 2.0, w * h, score, w / h], dtype=float)


def apply_mahalanobis_gating(cost_matrix, track_objects, detections, threshold):
    """Set implausible UKF state/detection pairs to a very large matching cost."""
    if cost_matrix.size == 0:
        return cost_matrix
    gated = np.array(cost_matrix, copy=True)
    measurements = np.asarray([_bbox_to_measurement5(d) for d in detections], dtype=float)
    for row, track in enumerate(track_objects):
        try:
            mean = np.asarray(track.kf.x[:5], dtype=float).reshape(-1)
            cov = np.asarray(track.kf.P[:5, :5], dtype=float)
            R = np.asarray(track.kf.R[:5, :5], dtype=float)
            innovation_cov = cov + R
            innovation_cov = innovation_cov + np.eye(5, dtype=float) * 1e-6
            inv_cov = np.linalg.pinv(innovation_cov)
            delta = measurements - mean[None, :]
            distances = np.einsum("ni,ij,nj->n", delta, inv_cov, delta)
            gated[row, distances > float(threshold)] = 1e6
        except (AttributeError, ValueError, np.linalg.LinAlgError):
            # If a tracker has an incompatible filter state, leave its row unchanged.
            continue
    return gated


def uncertainty_reid_scale(track_objects, gain=0.50):
    """Return one soft Re-ID multiplier per track from UKF position uncertainty."""
    if track_objects is None:
        return None
    scales = []
    for track in track_objects:
        try:
            covariance = np.asarray(track.kf.P[:2, :2], dtype=float)
            position_uncertainty = max(0.0, float(np.trace(covariance)))
            # 100 is a fixed pixel-space reference; this is a soft weight,
            # not a hard rejection threshold.
            normalized = position_uncertainty / (position_uncertainty + 100.0)
            scales.append(1.0 + float(gain) * normalized)
        except (AttributeError, ValueError, TypeError):
            scales.append(1.0)
    return np.asarray(scales, dtype=float)


def appearance_reliability_scale(emb_cost, margin_tau=0.10, min_scale=0.25):
    """Estimate one Re-ID reliability multiplier for each detection.

    A large top-1/top-2 cosine-similarity margin indicates a distinctive
    appearance match. Ambiguous detections retain only ``min_scale`` of the
    appearance cost so that FishIoU geometry dominates their association.
    """
    emb_cost = np.asarray(emb_cost, dtype=float)
    if emb_cost.ndim != 2 or emb_cost.shape[0] == 0:
        return np.ones((emb_cost.shape[0] if emb_cost.ndim > 0 else 0,), dtype=float)

    similarity = np.clip(1.0 - emb_cost, 0.0, 1.0)
    if similarity.shape[1] > 1:
        sorted_similarity = np.sort(similarity, axis=1)
        margin = np.maximum(sorted_similarity[:, -1] - sorted_similarity[:, -2], 0.0)
        reliability = np.clip(margin / max(float(margin_tau), 1e-6), 0.0, 1.0)
    elif similarity.shape[1] == 1:
        # With no competing track, absolute appearance similarity is the only
        # available reliability evidence.
        reliability = similarity[:, 0]
    else:
        return np.ones((similarity.shape[0],), dtype=float)

    min_scale = np.clip(float(min_scale), 0.0, 1.0)
    return min_scale + (1.0 - min_scale) * reliability


def confidence_adaptive_reid_scale(detections, args):
    """Map detection confidence to a bounded Re-ID cost multiplier."""
    det_scores = np.clip(np.asarray(detections[:, -1], dtype=float), 0.0, 1.0)
    scale_min = float(getattr(args, "reid_scale_min", 0.75))
    scale_max = float(getattr(args, "reid_scale_max", 1.25))
    if scale_min > scale_max:
        raise ValueError("reid_scale_min must not exceed reid_scale_max")

    if getattr(args, "caf_collect_confidence", False) and det_scores.size:
        samples = getattr(args, "_caf_confidence_samples", None)
        if samples is None:
            samples = []
            args._caf_confidence_samples = samples
        samples.append(det_scores.copy())

    normalize_confidence = getattr(args, "caf_normalize_confidence", False)
    if normalize_confidence:
        confidence_low = float(getattr(args, "caf_confidence_low", 0.0))
        confidence_high = float(getattr(args, "caf_confidence_high", 1.0))
        if not 0.0 <= confidence_low < confidence_high <= 1.0:
            raise ValueError(
                "CAF confidence bounds must satisfy "
                "0 <= caf_confidence_low < caf_confidence_high <= 1"
            )
        normalized_confidence = np.clip(
            (det_scores - confidence_low) / (confidence_high - confidence_low),
            0.0,
            1.0,
        )
        residual = (
            normalized_confidence
            if getattr(args, "caf_opposite_slope", False)
            else 1.0 - normalized_confidence
        )
    else:
        confidence_low = 0.0
        confidence_high = 1.0
        residual = (
            det_scores
            if getattr(args, "caf_opposite_slope", False)
            else 1.0 - det_scores
        )

    if getattr(args, "nonlinear_confidence_mapping", False):
        gamma = max(float(getattr(args, "confidence_mapping_gamma", 2.0)), 1e-6)
        residual = np.power(residual, gamma)
    reid_scale = scale_min + (scale_max - scale_min) * residual

    if getattr(args, "caf_collect_confidence", False) and reid_scale.size:
        scale_samples = getattr(args, "_caf_scale_samples", None)
        if scale_samples is None:
            scale_samples = []
            args._caf_scale_samples = scale_samples
        scale_samples.append(reid_scale.copy())

    if (not getattr(args, "_confidence_mapping_reported", False)
            and reid_scale.size):
        logger.info(
            "[DCAF] confidence mapping applied: range=[{:.3f}, {:.3f}], "
            "normalized={}, slope={}, confidence-reference=[{:.6f}, {:.6f}], "
            "nonlinear={}, gamma={:.3f}, ReID-scale(min/mean/max)="
            "{:.3f}/{:.3f}/{:.3f}".format(
                scale_min, scale_max,
                normalize_confidence,
                "opposite" if getattr(args, "caf_opposite_slope", False) else "inverse",
                confidence_low, confidence_high,
                getattr(args, "nonlinear_confidence_mapping", False),
                float(getattr(args, "confidence_mapping_gamma", 1.0)),
                float(np.min(reid_scale)), float(np.mean(reid_scale)),
                float(np.max(reid_scale))))
        args._confidence_mapping_reported = True

    if (getattr(args, "nonlinear_confidence_mapping", False)
            and not getattr(args, "_nonlinear_mapping_reported", False)
            and reid_scale.size):
        logger.info(
            "[B4] nonlinear confidence mapping applied: gamma={:.3f}, "
            "score(min/mean/max)={:.3f}/{:.3f}/{:.3f}, "
            "ReID-scale(min/mean/max)={:.3f}/{:.3f}/{:.3f}".format(
                float(args.confidence_mapping_gamma),
                float(np.min(det_scores)), float(np.mean(det_scores)),
                float(np.max(det_scores)), float(np.min(reid_scale)),
                float(np.mean(reid_scale)), float(np.max(reid_scale))))
        args._nonlinear_mapping_reported = True
    return reid_scale


def record_caf_assignment_diagnostics(
        args, fixed_cost, caf_cost, fixed_matches, caf_matches):
    """Compare CAF and fixed Hungarian decisions without changing output."""
    if not getattr(args, "caf_trace_assignment_changes", False):
        return

    fixed_by_detection = {
        int(detection): int(track) for detection, track in fixed_matches
    }
    caf_by_detection = {
        int(detection): int(track) for detection, track in caf_matches
    }
    detection_ids = set(fixed_by_detection) | set(caf_by_detection)
    changed_pairs = sum(
        fixed_by_detection.get(detection) != caf_by_detection.get(detection)
        for detection in detection_ids
    )

    cost_delta = np.abs(np.asarray(caf_cost) - np.asarray(fixed_cost))
    stats = getattr(args, "_caf_assignment_stats", None)
    if stats is None:
        stats = {
            "calls": 0,
            "calls_changed": 0,
            "assigned_pairs": 0,
            "changed_pairs": 0,
            "cost_entries": 0,
            "sum_abs_cost_delta": 0.0,
            "max_abs_cost_delta": 0.0,
        }
        args._caf_assignment_stats = stats

    stats["calls"] += 1
    stats["calls_changed"] += int(changed_pairs > 0)
    stats["assigned_pairs"] += len(caf_by_detection)
    stats["changed_pairs"] += int(changed_pairs)
    stats["cost_entries"] += int(cost_delta.size)
    stats["sum_abs_cost_delta"] += float(cost_delta.sum())
    if cost_delta.size:
        stats["max_abs_cost_delta"] = max(
            stats["max_abs_cost_delta"], float(cost_delta.max())
        )

    if stats["calls"] == 1 or stats["calls"] % 100 == 0:
        logger.info(
            "[DCAF-AUDIT] calls={}, calls_changed={}, assigned_pairs={}, "
            "changed_pairs={}, max_abs_cost_delta={:.9f}".format(
                stats["calls"], stats["calls_changed"],
                stats["assigned_pairs"], stats["changed_pairs"],
                stats["max_abs_cost_delta"],
            )
        )


def _assignment_cost_and_margin(cost_matrix, assignment):
    """Return optimal cost and exact edge-exclusion second-best margin."""
    cost_matrix = np.asarray(cost_matrix, dtype=float)
    assignment = np.asarray(assignment, dtype=int).reshape(-1, 2)
    if cost_matrix.size == 0 or assignment.size == 0:
        return None, None

    best_cost = float(sum(cost_matrix[row, col] for row, col in assignment))
    second_best = None
    finite = cost_matrix[np.isfinite(cost_matrix)]
    penalty = (float(np.max(np.abs(finite))) if finite.size else 1.0) + 1e6

    for forbidden_row, forbidden_col in assignment:
        modified = np.array(cost_matrix, copy=True)
        modified[forbidden_row, forbidden_col] = penalty
        candidate = np.asarray(linear_assignment(modified), dtype=int).reshape(-1, 2)
        if len(candidate) != len(assignment):
            continue
        if any(
                int(row) == int(forbidden_row)
                and int(col) == int(forbidden_col)
                for row, col in candidate):
            continue
        candidate_cost = float(sum(
            cost_matrix[row, col] for row, col in candidate
        ))
        if second_best is None or candidate_cost < second_best:
            second_best = candidate_cost

    margin = None if second_best is None else max(second_best - best_cost, 0.0)
    return best_cost, margin


def _row_candidate_margins(cost_matrix):
    cost_matrix = np.asarray(cost_matrix, dtype=float)
    if cost_matrix.ndim != 2 or cost_matrix.shape[1] < 2:
        return np.full((cost_matrix.shape[0] if cost_matrix.ndim == 2 else 0,), np.nan)
    ordered = np.sort(cost_matrix, axis=1)
    return ordered[:, 1] - ordered[:, 0]


def _assignment_change_details(left, right):
    left_by_detection = {
        int(detection): int(track) for detection, track in left
    }
    right_by_detection = {
        int(detection): int(track) for detection, track in right
    }
    detections = sorted(set(left_by_detection) | set(right_by_detection))
    changed = [
        detection for detection in detections
        if left_by_detection.get(detection) != right_by_detection.get(detection)
    ]
    return changed, left_by_detection, right_by_detection



def _selective_reid_rescue_cost(
    geometry_cost,
    emb_cost,
    geo_margin_tau=0.05,
    app_margin_tau=0.08,
    rescue_strength=0.5,
):
    geometry_cost = np.asarray(geometry_cost, dtype=np.float32)
    emb_cost = np.asarray(emb_cost, dtype=np.float32)

    if geometry_cost.ndim != 2:
        raise ValueError("geometry_cost must be a 2D matrix")
    if emb_cost.shape != geometry_cost.shape:
        raise ValueError("emb_cost and geometry_cost must have the same shape")

    total_cost = geometry_cost.copy()
    num_dets, num_tracks = geometry_cost.shape

    stats = {
        "rows": num_dets,
        "ambiguous": 0,
        "reliable_app": 0,
        "corrected": 0,
        "disagree": 0,
    }

    if num_tracks < 2:
        return total_cost, stats

    eps = 1e-12

    for i in range(num_dets):
        geo_order = np.argsort(geometry_cost[i])
        t0 = int(geo_order[0])
        t1 = int(geo_order[1])

        g0 = float(geometry_cost[i, t0])
        g1 = float(geometry_cost[i, t1])

        if not (np.isfinite(g0) and np.isfinite(g1)):
            continue

        geo_margin = g1 - g0

        # Geometry is already confident.
        if geo_margin > geo_margin_tau:
            continue

        stats["ambiguous"] += 1

        a0 = float(emb_cost[i, t0])
        a1 = float(emb_cost[i, t1])

        if not (np.isfinite(a0) and np.isfinite(a1)):
            continue

        app_margin = abs(a1 - a0)

        # Appearance is also ambiguous.
        if app_margin < app_margin_tau:
            continue

        stats["reliable_app"] += 1

        app_best = t0 if a0 < a1 else t1
        if app_best != t0:
            stats["disagree"] += 1

        app_pair = np.asarray([a0, a1], dtype=np.float32)
        app_norm = (
            (app_pair - app_pair.min())
            / (app_pair.max() - app_pair.min() + eps)
        )

        correction = rescue_strength * geo_margin_tau * app_norm
        total_cost[i, t0] += correction[0]
        total_cost[i, t1] += correction[1]
        stats["corrected"] += 1

    return total_cost, stats


def associate_4_points_with_score_with_reid(detections, trackers, iou_threshold, lt, rt, lb, rb, previous_obs, vdc_weight,
                                            iou_type=None, args=None,emb_cost=None, weights=(1.0, 0), thresh=0.8,
                                            long_emb_dists=None, with_longterm_reid=False,
                                            longterm_reid_weight=0.0, with_longterm_reid_correction=False,
                                            longterm_reid_correction_thresh=0.0, dataset="dancetrack",
                                            adaptive_reid_fusion=False, mahalanobis_gating=False,
                                            mahalanobis_threshold=11.070, track_objects=None,
                                             uncertainty_dynamic_fusion=False, uncertainty_reid_gain=0.50,
                                             appearance_reliability_gating=False,
                                             appearance_margin_tau=0.10,
                                             appearance_min_scale=0.25,
                                             fish_iou_candidate_gate=False,
                                             fish_iou_gate_threshold=0.15):
    trace_fixed_cost = None
    trace_caf_cost = None
    trace_geometry_cost = None
    trace_appearance_cost = None
    trace_scale = None
    trace_fixed_assignment = None
    trace_caf_assignment = None
    if (len(trackers) == 0):
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)

    Y1, X1 = speed_direction_batch_lt(detections, previous_obs)
    Y2, X2 = speed_direction_batch_rt(detections, previous_obs)
    Y3, X3 = speed_direction_batch_lb(detections, previous_obs)
    Y4, X4 = speed_direction_batch_rb(detections, previous_obs)
    cost_lt = cost_vel(Y1, X1, trackers, lt, detections, previous_obs, vdc_weight)
    cost_rt = cost_vel(Y2, X2, trackers, rt, detections, previous_obs, vdc_weight)
    cost_lb = cost_vel(Y3, X3, trackers, lb, detections, previous_obs, vdc_weight)
    cost_rb = cost_vel(Y4, X4, trackers, rb, detections, previous_obs, vdc_weight)
    iou_matrix = iou_type(detections, trackers)
    score_dif = cal_score_dif_batch(detections, trackers)

    angle_diff_cost = cost_lt + cost_rt + cost_lb + cost_rb

    # TCM
    angle_diff_cost -= score_dif * args.TCM_first_step_weight

    def _run_assignment(cost_matrix):
        """Run Hungarian assignment after optional FishIoU candidate pruning."""
        if fish_iou_candidate_gate and cost_matrix.size:
            baseline_matches = linear_assignment(cost_matrix)
            gate = np.asarray(iou_matrix) < float(fish_iou_gate_threshold)
            gated = int(np.count_nonzero(gate))
            total = int(gate.size)
            args._fish_iou_gate_calls = getattr(args, "_fish_iou_gate_calls", 0) + 1
            args._fish_iou_gate_rejected = getattr(args, "_fish_iou_gate_rejected", 0) + gated
            args._fish_iou_gate_pairs = getattr(args, "_fish_iou_gate_pairs", 0) + total
            cost_matrix = np.array(cost_matrix, copy=True)
            cost_matrix[gate] = 1e6
            gated_matches = linear_assignment(cost_matrix)
            baseline_set = {tuple(map(int, match)) for match in baseline_matches}
            gated_set = {tuple(map(int, match)) for match in gated_matches}
            changed = len(baseline_set.symmetric_difference(gated_set)) // 2
            args._fish_iou_gate_changed = getattr(args, "_fish_iou_gate_changed", 0) + changed
            if args._fish_iou_gate_calls == 1 or args._fish_iou_gate_calls % 100 == 0:
                logger.info(
                    "[B2] FishIoU gate: threshold={:.3f}, calls={}, "
                    "rejected={}/{}, changed_assignments={} (cumulative)".format(
                        float(fish_iou_gate_threshold), args._fish_iou_gate_calls,
                        args._fish_iou_gate_rejected, args._fish_iou_gate_pairs,
                        args._fish_iou_gate_changed))
            return gated_matches
        return linear_assignment(cost_matrix)

    if min(iou_matrix.shape) > 0:
        if emb_cost is None:
            a = (iou_matrix > iou_threshold).astype(np.int32)
            if a.sum(1).max() == 1 and a.sum(0).max() == 1:
                matched_indices = np.stack(np.where(a), axis=1)
            else:
                matched_indices = linear_assignment(-(iou_matrix + angle_diff_cost))
        else:
            if getattr(args, "reid_only_association", False):
                matched_indices = linear_assignment(weights[1] * emb_cost)
            elif not with_longterm_reid:
                geometry_cost = weights[0] * (-(iou_matrix + angle_diff_cost))

                diagnostic_mode = (
                    getattr(args, "diagnostic_fusion_mode", None)
                    or os.environ.get("SU_T_DIAGNOSTIC_FUSION_MODE")
                )

                association_mode = (
                    getattr(args, "association_mode", None)
                    or os.environ.get("SU_T_ASSOCIATION_MODE")
                    or ""
                ).strip().lower()

                if diagnostic_mode:
                    _report_seq02_raw_costs(
                        args,
                        geometry_cost,
                        emb_cost,
                    )

                    if diagnostic_mode == "fixed":
                        # Original SU-T fixed fusion.
                        total_cost = (
                            geometry_cost
                            + weights[1] * emb_cost
                        )

                    elif diagnostic_mode == "geometry":
                        # Pure FishIoU / geometry.
                        total_cost = geometry_cost

                    elif diagnostic_mode == "normalized_50_50":
                        # Globally normalized 50/50 fusion.
                        geometry_norm = _diag_normalize_cost_matrix(
                            geometry_cost
                        )
                        appearance_norm = _diag_normalize_cost_matrix(
                            emb_cost
                        )
                        total_cost = (
                            0.5 * geometry_norm
                            + 0.5 * appearance_norm
                        )

                    elif diagnostic_mode == "appearance":
                        # Pure ReID appearance.
                        total_cost = emb_cost

                    else:
                        raise ValueError(
                            "Unknown SU_T_DIAGNOSTIC_FUSION_MODE: {}".format(
                                diagnostic_mode
                            )
                        )

                    if mahalanobis_gating and track_objects is not None:
                        total_cost = apply_mahalanobis_gating(
                            total_cost,
                            track_objects,
                            detections,
                            mahalanobis_threshold,
                        )

                    matched_indices = _run_assignment(total_cost)

                elif association_mode in (
                    "rescue",
                    "selective_rescue",
                    "selective",
                ):
                    total_cost, rescue_stats = (
                        _selective_reid_rescue_cost(
                            geometry_cost=geometry_cost,
                            emb_cost=emb_cost,
                            geo_margin_tau=float(
                                os.environ.get(
                                    "SU_T_RESCUE_GEO_TAU",
                                    "0.05",
                                )
                            ),
                            app_margin_tau=float(
                                os.environ.get(
                                    "SU_T_RESCUE_APP_TAU",
                                    "0.08",
                                )
                            ),
                            rescue_strength=float(
                                os.environ.get(
                                    "SU_T_RESCUE_STRENGTH",
                                    "0.50",
                                )
                            ),
                        )
                    )

                    if mahalanobis_gating and track_objects is not None:
                        total_cost = apply_mahalanobis_gating(
                            total_cost,
                            track_objects,
                            detections,
                            mahalanobis_threshold,
                        )

                    matched_indices = _run_assignment(total_cost)

                    if args is not None:
                        aggregate = getattr(
                            args,
                            "_selective_rescue_stats",
                            None,
                        )
                        if aggregate is None:
                            aggregate = {
                                "rows": 0,
                                "ambiguous": 0,
                                "reliable_app": 0,
                                "corrected": 0,
                                "disagree": 0,
                            }

                        for key in aggregate:
                            aggregate[key] += int(rescue_stats[key])

                        args._selective_rescue_stats = aggregate
                        calls = getattr(
                            args,
                            "_selective_rescue_calls",
                            0,
                        ) + 1
                        args._selective_rescue_calls = calls

                        if calls == 1 or calls % 100 == 0:
                            logger.info(
                                "[SELECTIVE-RESCUE] calls={}, rows={}, "
                                "ambiguous={}, reliable_app={}, "
                                "corrected={}, disagree={}".format(
                                    calls,
                                    aggregate["rows"],
                                    aggregate["ambiguous"],
                                    aggregate["reliable_app"],
                                    aggregate["corrected"],
                                    aggregate["disagree"],
                                )
                            )

                elif adaptive_reid_fusion:
                    # CAF applies one confidence-derived multiplier to each
                    # detection row of the Re-ID appearance-cost matrix.
                    reid_scale = confidence_adaptive_reid_scale(detections, args)
                    appearance_cost = weights[1] * emb_cost
                    fixed_cost = geometry_cost + appearance_cost
                    total_cost = geometry_cost + reid_scale[:, None] * appearance_cost
                    if mahalanobis_gating and track_objects is not None:
                        total_cost = apply_mahalanobis_gating(total_cost, track_objects, detections,
                                                             mahalanobis_threshold)
                    matched_indices = _run_assignment(total_cost)
                    if getattr(args, "caf_trace_assignment_changes", False):
                        fixed_matches = linear_assignment(fixed_cost)
                        trace_fixed_cost = np.array(fixed_cost, copy=True)
                        trace_caf_cost = np.array(total_cost, copy=True)
                        trace_geometry_cost = np.array(geometry_cost, copy=True)
                        trace_appearance_cost = np.array(appearance_cost, copy=True)
                        trace_scale = np.array(reid_scale, copy=True)
                        trace_fixed_assignment = np.array(fixed_matches, copy=True)
                        trace_caf_assignment = np.array(matched_indices, copy=True)
                        record_caf_assignment_diagnostics(
                            args, fixed_cost, total_cost,
                            fixed_matches, matched_indices,
                        )
                else:
                    total_cost = geometry_cost + weights[1] * emb_cost
                    if mahalanobis_gating and track_objects is not None:
                        total_cost = apply_mahalanobis_gating(total_cost, track_objects, detections,
                                                             mahalanobis_threshold)
                    matched_indices = _run_assignment(total_cost)
            else:   # long-term reid feats
                geometry_cost = weights[0] * (-(iou_matrix + angle_diff_cost))
                if adaptive_reid_fusion:
                    reid_scale = confidence_adaptive_reid_scale(detections, args)
                    if appearance_reliability_gating:
                        appearance_scale = appearance_reliability_scale(
                            emb_cost, appearance_margin_tau, appearance_min_scale
                        )
                        reid_scale = reid_scale * appearance_scale
                        if not getattr(args, "_appearance_gate_reported", False):
                            logger.info(
                                "[B2-new] gating applied: detections={}, tracks={}, "
                                "scale(min/mean/max)={:.3f}/{:.3f}/{:.3f}".format(
                                    emb_cost.shape[0], emb_cost.shape[1],
                                    float(np.min(appearance_scale)),
                                    float(np.mean(appearance_scale)),
                                    float(np.max(appearance_scale)),
                                )
                            )
                            args._appearance_gate_reported = True
                    appearance_cost = (weights[1] * emb_cost + longterm_reid_weight * long_emb_dists)
                    fixed_cost = geometry_cost + appearance_cost
                    if uncertainty_dynamic_fusion:
                        track_scale = uncertainty_reid_scale(track_objects, uncertainty_reid_gain)
                        if track_scale is not None:
                            reid_scale = reid_scale[:, None] * track_scale[None, :]
                            total_cost = geometry_cost + reid_scale * appearance_cost
                        else:
                            total_cost = geometry_cost + reid_scale[:, None] * appearance_cost
                    else:
                        total_cost = geometry_cost + reid_scale[:, None] * appearance_cost
                    if mahalanobis_gating and track_objects is not None:
                        total_cost = apply_mahalanobis_gating(total_cost, track_objects, detections,
                                                             mahalanobis_threshold)
                    matched_indices = _run_assignment(total_cost)
                    if getattr(args, "caf_trace_assignment_changes", False):
                        fixed_matches = linear_assignment(fixed_cost)
                        trace_fixed_cost = np.array(fixed_cost, copy=True)
                        trace_caf_cost = np.array(total_cost, copy=True)
                        trace_geometry_cost = np.array(geometry_cost, copy=True)
                        trace_appearance_cost = np.array(appearance_cost, copy=True)
                        trace_scale = np.array(reid_scale, copy=True)
                        trace_fixed_assignment = np.array(fixed_matches, copy=True)
                        trace_caf_assignment = np.array(matched_indices, copy=True)
                        record_caf_assignment_diagnostics(
                            args, fixed_cost, total_cost,
                            fixed_matches, matched_indices,
                        )
                else:
                    total_cost = geometry_cost + weights[1] * emb_cost + longterm_reid_weight * long_emb_dists
                    if mahalanobis_gating and track_objects is not None:
                        total_cost = apply_mahalanobis_gating(total_cost, track_objects, detections,
                                                             mahalanobis_threshold)
                    matched_indices = _run_assignment(total_cost)  # , thresh=thresh

        if matched_indices.size == 0:
            matched_indices = np.empty(shape=(0, 2))
    else:
        matched_indices = np.empty(shape=(0, 2))

    unmatched_detections = []
    for d, det in enumerate(detections):
        if (d not in matched_indices[:, 0]):
            unmatched_detections.append(d)
    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if (t not in matched_indices[:, 1]):
            unmatched_trackers.append(t)

    # filter out matched with low IOU (and long-term ReID feats)
    matches = []
    # iou_matrix_thre = iou_matrix if dataset == "dancetrack" else iou_matrix - score_dif
    iou_matrix_thre = iou_matrix - score_dif
    if getattr(args, "reid_only_association", False):
        for m in matched_indices:
            if emb_cost[m[0], m[1]] > thresh:
                unmatched_detections.append(m[0])
                unmatched_trackers.append(m[1])
            else:
                matches.append(m.reshape(1, 2))
    elif with_longterm_reid_correction:
        for m in matched_indices:
            if (emb_cost[m[0], m[1]] > longterm_reid_correction_thresh) and (iou_matrix_thre[m[0], m[1]] < iou_threshold):
                print("correction:", emb_cost[m[0], m[1]])
                unmatched_detections.append(m[0])
                unmatched_trackers.append(m[1])
            else:
                matches.append(m.reshape(1, 2))
    else:
        for m in matched_indices:
            if (iou_matrix_thre[m[0], m[1]] < iou_threshold):
                unmatched_detections.append(m[0])
                unmatched_trackers.append(m[1])
            else:
                matches.append(m.reshape(1, 2))

    if (len(matches) == 0):
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    if (trace_fixed_cost is not None
            and getattr(args, "caf_collect_margin_diagnostics", False)):
        def accepted_first_stage(assignment):
            accepted = []
            for det_idx, trk_idx in assignment:
                if with_longterm_reid_correction:
                    reject = (emb_cost[det_idx, trk_idx] > longterm_reid_correction_thresh
                              and iou_matrix_thre[det_idx, trk_idx] < iou_threshold)
                else:
                    reject = iou_matrix_thre[det_idx, trk_idx] < iou_threshold
                if not reject:
                    accepted.append([int(det_idx), int(trk_idx)])
            return accepted

        fixed_assignment = trace_fixed_assignment
        caf_assignment = trace_caf_assignment
        fixed_accepted = accepted_first_stage(fixed_assignment)
        caf_accepted = accepted_first_stage(caf_assignment)
        hungarian_changed, fixed_by_det, caf_by_det = (
            _assignment_change_details(fixed_assignment, caf_assignment)
        )
        accepted_changed, fixed_accepted_by_det, caf_accepted_by_det = (
            _assignment_change_details(fixed_accepted, caf_accepted)
        )
        fixed_cost_value, fixed_global_margin = _assignment_cost_and_margin(
            trace_fixed_cost, fixed_assignment
        )
        caf_cost_value, caf_global_margin = _assignment_cost_and_margin(
            trace_caf_cost, caf_assignment
        )
        fixed_row_margins = _row_candidate_margins(trace_fixed_cost)
        caf_row_margins = _row_candidate_margins(trace_caf_cost)
        confidence = np.asarray(detections[:, -1], dtype=float)
        best_fish_iou = (
            np.max(np.asarray(iou_matrix, dtype=float), axis=1)
            if np.asarray(iou_matrix).shape[1] else np.full(len(detections), np.nan)
        )
        best_reid_distance = (
            np.min(np.asarray(emb_cost, dtype=float), axis=1)
            if np.asarray(emb_cost).shape[1] else np.full(len(detections), np.nan)
        )
        cost_delta = np.abs(trace_caf_cost - trace_fixed_cost)
        record = {
            "frame": getattr(args, "_caf_trace_frame", None),
            "stage": "first_association_same_state",
            "call": int(getattr(args, "_caf_margin_call", 0)) + 1,
            "num_detections": int(len(detections)),
            "num_tracks": int(len(trackers)),
            "with_longterm_reid": bool(with_longterm_reid),
            "track_ids_zero_based": [int(track.id) for track in track_objects] if track_objects is not None else None,
            "fixed_assignment_cost": fixed_cost_value,
            "caf_assignment_cost": caf_cost_value,
            "fixed_global_margin": fixed_global_margin,
            "caf_global_margin": caf_global_margin,
            "fixed_global_margin_per_pair": (
                None if fixed_global_margin is None else
                fixed_global_margin / max(len(fixed_assignment), 1)
            ),
            "caf_global_margin_per_pair": (
                None if caf_global_margin is None else
                caf_global_margin / max(len(caf_assignment), 1)
            ),
            "hungarian_changed_detections": hungarian_changed,
            "accepted_changed_detections": accepted_changed,
            "fixed_tracks_by_detection": fixed_by_det,
            "caf_tracks_by_detection": caf_by_det,
            "fixed_accepted_tracks_by_detection": fixed_accepted_by_det,
            "caf_accepted_tracks_by_detection": caf_accepted_by_det,
            "detections_xyxy_score": np.asarray(detections, dtype=float).tolist(),
            "track_boxes_xyxy": np.asarray(trackers, dtype=float)[:, :4].tolist(),
            "reid_distance_matrix": np.asarray(emb_cost, dtype=float).tolist(),
            "confidence": confidence.tolist(),
            "reid_scale": np.asarray(trace_scale).tolist(),
            "fixed_row_candidate_margin": fixed_row_margins.tolist(),
            "caf_row_candidate_margin": caf_row_margins.tolist(),
            "best_fish_iou": best_fish_iou.tolist(),
            "best_reid_distance": best_reid_distance.tolist(),
            "mean_abs_cost_delta": float(cost_delta.mean()) if cost_delta.size else 0.0,
            "max_abs_cost_delta": float(cost_delta.max()) if cost_delta.size else 0.0,
        }
        args._caf_margin_call = record["call"]
        records = getattr(args, "_caf_margin_records", None)
        if records is None:
            records = []
            args._caf_margin_records = records
        records.append(record)

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)


def associate_kitti(detections, trackers, det_cates, iou_threshold, 
        velocities, previous_obs, vdc_weight):
    if(len(trackers)==0):
        return np.empty((0,2),dtype=int), np.arange(len(detections)), np.empty((0,5),dtype=int)

    """
        Cost from the velocity direction consistency
    """
    Y, X = speed_direction_batch(detections, previous_obs)
    inertia_Y, inertia_X = velocities[:,0], velocities[:,1]
    inertia_Y = np.repeat(inertia_Y[:, np.newaxis], Y.shape[1], axis=1)
    inertia_X = np.repeat(inertia_X[:, np.newaxis], X.shape[1], axis=1)
    diff_angle_cos = inertia_X * X + inertia_Y * Y
    diff_angle_cos = np.clip(diff_angle_cos, a_min=-1, a_max=1)
    diff_angle = np.arccos(diff_angle_cos)
    diff_angle = (np.pi /2.0 - np.abs(diff_angle)) / np.pi

    valid_mask = np.ones(previous_obs.shape[0])
    valid_mask[np.where(previous_obs[:,4]<0)]=0  
    valid_mask = np.repeat(valid_mask[:, np.newaxis], X.shape[1], axis=1)

    scores = np.repeat(detections[:,-1][:, np.newaxis], trackers.shape[0], axis=1)
    angle_diff_cost = (valid_mask * diff_angle) * vdc_weight
    angle_diff_cost = angle_diff_cost.T
    angle_diff_cost = angle_diff_cost * scores

    """
        Cost from IoU
    """
    iou_matrix = iou_batch(detections, trackers)
    

    """
        With multiple categories, generate the cost for catgory mismatch
    """
    num_dets = detections.shape[0]
    num_trk = trackers.shape[0]
    cate_matrix = np.zeros((num_dets, num_trk))
    for i in range(num_dets):
            for j in range(num_trk):
                if det_cates[i] != trackers[j, 4]:
                        cate_matrix[i][j] = -1e6
    
    cost_matrix = - iou_matrix -angle_diff_cost - cate_matrix

    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            matched_indices = linear_assignment(cost_matrix)
    else:
        matched_indices = np.empty(shape=(0,2))

    unmatched_detections = []
    for d, det in enumerate(detections):
        if(d not in matched_indices[:,0]):
            unmatched_detections.append(d)
    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if(t not in matched_indices[:,1]):
            unmatched_trackers.append(t)

    #filter out matched with low IOU
    matches = []
    for m in matched_indices:
        if(iou_matrix[m[0], m[1]]<iou_threshold):
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1,2))
    if(len(matches)==0):
        matches = np.empty((0,2),dtype=int)
    else:
        matches = np.concatenate(matches,axis=0)

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)

# compute embedding distance and gating, borrowed and modified from FairMOT
from scipy.spatial.distance import cdist
def embedding_distance(tracks_feat, detections_feat, metric='cosine'):
    """
    :param tracks: list[KalmanBoxTracker]
    :param detections: list[KalmanBoxTracker]
    :param metric:
    :return: cost_matrix np.ndarray
    """

    cost_matrix = np.zeros((len(tracks_feat), len(detections_feat)), dtype=float)
    if cost_matrix.size == 0:
        return cost_matrix
    # det_features = np.asarray([track.curr_feat for track in detections], dtype=float)    # [detection_num, emd_dim]
    # #for i, track in enumerate(tracks):
    #     #cost_matrix[i, :] = np.maximum(0.0, cdist(track.smooth_feat.reshape(1,-1), det_features, metric))
    # track_features = np.asarray([track.smooth_feat for track in tracks], dtype=float)    # [track_num, emd_dim]
    cost_matrix = np.maximum(0.0, cdist(tracks_feat, detections_feat, metric))  # Nomalized features, metric: cosine, [track_num, detection_num]
    return cost_matrix

chi2inv95 = {
    1: 3.8415,
    2: 5.9915,
    3: 7.8147,
    4: 9.4877,
    5: 11.070,
    6: 12.592,
    7: 14.067,
    8: 15.507,
    9: 16.919}

# [hgx0411] compute embedding distance and gating, borrowed and modified from FairMOT
def fuse_motion(cost_matrix, tracks, detections, only_position=False, lambda_=0.98):
    if cost_matrix.size == 0:
        return cost_matrix
    gating_dim = 2 if only_position else 4
    gating_threshold = chi2inv95[gating_dim]
    for row, track in enumerate(tracks):
        gating_distance = track.kf.gating_distance(detections, only_position, metric='maha')
        cost_matrix[row, gating_distance > gating_threshold] = np.inf
        cost_matrix[row] = lambda_ * cost_matrix[row] + (1 - lambda_) * gating_distance
    return cost_matrix

# [hgx0411] compute embedding distance and gating, borrowed and modified from FairMOT
import lap
def linear_assignment_appearance(cost_matrix, thresh):
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
    matches, unmatched_a, unmatched_b = [], [], []
    cost, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
    for ix, mx in enumerate(x):
        if mx >= 0:
            matches.append([ix, mx])
    unmatched_a = np.where(x < 0)[0]
    unmatched_b = np.where(y < 0)[0]
    matches = np.asarray(matches)
    return matches, unmatched_a, unmatched_b

def fuse_score(cost_matrix, det_scores):
    if cost_matrix.size == 0:
        return cost_matrix
    iou_sim = - cost_matrix
    det_scores = np.expand_dims(det_scores, axis=1).repeat(cost_matrix.shape[1], axis=1)
    fuse_sim = iou_sim * det_scores
    fuse_cost = - fuse_sim
    return fuse_cost


def fish_iou_batch(bboxes1, bboxes2):
    """FishIoU for valid rectangles; undefined/sentinel pairs have similarity 0.

    No clipping or corner swapping is applied. Legal-only input follows the
    exact original arithmetic, including its dtype and row ordering.
    """
    a, b = np.asarray(bboxes1), np.asarray(bboxes2)
    valid_a, valid_b = valid_xyxy_rows(a), valid_xyxy_rows(b)
    if valid_a.all() and valid_b.all():
        return _fish_iou_batch_valid(a, b)
    result = np.zeros((len(a), len(b)), dtype=np.result_type(a.dtype, b.dtype, np.float32))
    if valid_a.any() and valid_b.any():
        result[np.ix_(valid_a, valid_b)] = _fish_iou_batch_valid(a[valid_a], b[valid_b])
    return result


def _fish_iou_batch_valid(bboxes1, bboxes2):
    """
    FishIoU
    """
    # Expand dimensions for batch calculation
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)

    # Calculate standard intersection parameters
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h

    # Standard IoU calculation with epsilon for numerical stability
    eps = 1e-6
    w1 = bboxes1[..., 2] - bboxes1[..., 0]
    h1 = bboxes1[..., 3] - bboxes1[..., 1]
    w2 = bboxes2[..., 2] - bboxes2[..., 0]
    h2 = bboxes2[..., 3] - bboxes2[..., 1]

    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - wh

    iou = wh / (union + eps)

    # Calculate centers
    centerx1 = (bboxes1[..., 0] + bboxes1[..., 2]) / 2.0
    centery1 = (bboxes1[..., 1] + bboxes1[..., 3]) / 2.0
    centerx2 = (bboxes2[..., 0] + bboxes2[..., 2]) / 2.0
    centery2 = (bboxes2[..., 1] + bboxes2[..., 3]) / 2.0

    # Distance between centers
    center_dist = (centerx1 - centerx2) ** 2 + (centery1 - centery2) ** 2

    # Calculate diagonal length of enclosing box (for normalization)
    xxc1 = np.minimum(bboxes1[..., 0], bboxes2[..., 0])
    yyc1 = np.minimum(bboxes1[..., 1], bboxes2[..., 1])
    xxc2 = np.maximum(bboxes1[..., 2], bboxes2[..., 2])
    yyc2 = np.maximum(bboxes1[..., 3], bboxes2[..., 3])
    diagonal_length = (xxc2 - xxc1) ** 2 + (yyc2 - yyc1) ** 2 + eps

    # Center distance penalty (normalized by diagonal)
    center_penalty = center_dist / diagonal_length

    # Fish body shape is typically elongated - adjust central region
    # Fish head/body is often the front 70% of the bounding box
    # For simplicity, we'll define a smaller central region (30% inset)
    # that's more elongated horizontally (fish direction)
    cxx1 = bboxes1[..., 0] + 0.15 * w1  # 15% inset from left (potentially head)
    cyy1 = bboxes1[..., 1] + 0.3 * h1  # 30% inset from top
    cxx2 = bboxes1[..., 2] - 0.25 * w1  # 25% inset from right (potentially tail)
    cyy2 = bboxes1[..., 3] - 0.3 * h1  # 30% inset from bottom

    cxx1_2 = bboxes2[..., 0] + 0.15 * w2
    cyy1_2 = bboxes2[..., 1] + 0.3 * h2
    cxx2_2 = bboxes2[..., 2] - 0.25 * w2
    cyy2_2 = bboxes2[..., 3] - 0.3 * h2

    # Calculate central region intersection
    cxx1 = np.maximum(cxx1, cxx1_2)
    cyy1 = np.maximum(cyy1, cyy1_2)
    cxx2 = np.minimum(cxx2, cxx2_2)
    cyy2 = np.minimum(cyy2, cyy2_2)
    cw = np.maximum(0., cxx2 - cxx1)
    ch = np.maximum(0., cyy2 - cyy1)
    central_overlap = cw * ch

    # Calculate central region of each box for normalization
    central_area1 = (cxx2 - cxx1) * (cyy2 - cyy1) + eps
    central_area2 = (cxx2_2 - cxx1_2) * (cyy2_2 - cyy1_2) + eps
    central_union = central_area1 + central_area2 - central_overlap + eps

    # Central IoU
    ciou = central_overlap / central_union

    # Calculate aspect ratio consistency
    # For fish, width/height ratio is important for orientation
    ar1 = w1 / (h1 + eps)
    ar2 = w2 / (h2 + eps)
    ar_min = np.minimum(ar1, ar2)
    ar_max = np.maximum(ar1, ar2)
    ar_consistency = ar_min / (ar_max + eps)

    # Area ratio consistency - fish don't rapidly change size
    area_ratio = np.minimum(area1, area2) / (np.maximum(area1, area2) + eps)

    # Scale penalty - special consideration for small objects
    scale_factor = 1.0 - np.exp(-(np.minimum(area1, area2) / 1000.0))  # Reduce penalty for very small objects

    # Combine all components with specific weights for fish
    iou_weight = 1.0
    ciou_weight = 0.3
    ar_weight = 0.1
    area_ratio_weight = 0.2
    center_weight = 0.4 * scale_factor  # Less center emphasis for very small fish

    fish_iou = (iou_weight * iou +
                ciou_weight * ciou +
                ar_weight * ar_consistency +
                area_ratio_weight * area_ratio -
                center_weight * center_penalty)

    # Normalize to [0,1] range
    fish_iou = np.clip(fish_iou, 0, 1)

    return fish_iou
