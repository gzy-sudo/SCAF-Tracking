"""
    This script is adopted from the SORT script by Alex Bewley alex@bewley.ai
"""
from __future__ import print_function

import numpy as np
import copy
from loguru import logger
from .association import *
from collections import deque  # [hgx0418] deque for reid feature
from .geometry_safety import (GEOMETRY_SAFETY_VERSION, prediction_state_is_valid,
                              prediction_rows_mask)

np.random.seed(0)


def k_previous_obs(observations, cur_age, k):
    if len(observations) == 0:
        return [-1, -1, -1, -1, -1]
    for i in range(k):
        dt = k - i
        if cur_age - dt in observations:
            return observations[cur_age - dt]
    max_age = max(observations.keys())
    return observations[max_age]


def convert_bbox_to_z(bbox):
    """
    Takes a bounding box in the form [x1,y1,x2,y2] and returns z in the form
      [x,y,s,r] where x,y is the centre of the box and s is the scale/area and r is
      the aspect ratio
    """
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w / 2.
    y = bbox[1] + h / 2.
    s = w * h  # scale is just area
    r = w / float(h + 1e-6)
    score = bbox[4]
    if score:
        return np.array([x, y, s, score, r]).reshape((5, 1))
    else:
        return np.array([x, y, s, r]).reshape((4, 1))


def convert_x_to_bbox(x, score=None):
    """
    Takes a bounding box in the centre form [x,y,s,r] and returns it in the form
      [x1,y1,x2,y2] where x1,y1 is the top left and x2,y2 is the bottom right
    """
    # An invalid UKF state is rejected, not clamped into an artificial box.
    # update() removes this sentinel before any association stage sees it.
    if not prediction_state_is_valid(x):
        return np.full((1, 5), np.nan)
    w = np.sqrt(x[2] * x[4])
    h = x[2] / w
    score = x[3]
    if (score == None):
        return np.array([x[0] - w / 2., x[1] - h / 2., x[0] + w / 2., x[1] + h / 2.]).reshape((1, 4))
    else:
        return np.array([x[0] - w / 2., x[1] - h / 2., x[0] + w / 2., x[1] + h / 2., score]).reshape((1, 5))


def speed_direction(bbox1, bbox2):
    cx1, cy1 = (bbox1[0] + bbox1[2]) / 2.0, (bbox1[1] + bbox1[3]) / 2.0
    cx2, cy2 = (bbox2[0] + bbox2[2]) / 2.0, (bbox2[1] + bbox2[3]) / 2.0
    speed = np.array([cy2 - cy1, cx2 - cx1])
    norm = np.sqrt((cy2 - cy1) ** 2 + (cx2 - cx1) ** 2) + 1e-6
    return speed / norm


def speed_direction_lt(bbox1, bbox2):
    cx1, cy1 = bbox1[0], bbox1[1]
    cx2, cy2 = bbox2[0], bbox2[1]
    speed = np.array([cy2 - cy1, cx2 - cx1])
    norm = np.sqrt((cy2 - cy1) ** 2 + (cx2 - cx1) ** 2) + 1e-6
    return speed / norm


def speed_direction_rt(bbox1, bbox2):
    cx1, cy1 = bbox1[0], bbox1[3]
    cx2, cy2 = bbox2[0], bbox2[3]
    speed = np.array([cy2 - cy1, cx2 - cx1])
    norm = np.sqrt((cy2 - cy1) ** 2 + (cx2 - cx1) ** 2) + 1e-6
    return speed / norm


def speed_direction_lb(bbox1, bbox2):
    cx1, cy1 = bbox1[2], bbox1[1]
    cx2, cy2 = bbox2[2], bbox2[1]
    speed = np.array([cy2 - cy1, cx2 - cx1])
    norm = np.sqrt((cy2 - cy1) ** 2 + (cx2 - cx1) ** 2) + 1e-6
    return speed / norm


def speed_direction_rb(bbox1, bbox2):
    cx1, cy1 = bbox1[2], bbox1[3]
    cx2, cy2 = bbox2[2], bbox2[3]
    speed = np.array([cy2 - cy1, cx2 - cx1])
    norm = np.sqrt((cy2 - cy1) ** 2 + (cx2 - cx1) ** 2) + 1e-6
    return speed / norm


from filterpy.kalman import UnscentedKalmanFilter as UKF
from filterpy.kalman import MerweScaledSigmaPoints


def configure_motion_filter(kf, motion_model="cv", dt=1.0, ca_accel_q=0.1):
    """Configure CV (9-state) or CA (11-state) UKF matrices in place."""
    motion_model = str(motion_model).lower()
    if motion_model not in ("cv", "ca"):
        raise ValueError("motion_model must be 'cv' or 'ca'")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("motion_dt must be finite and positive")
    if motion_model == "ca" and (not np.isfinite(ca_accel_q) or ca_accel_q < 0):
        raise ValueError("ca_accel_q must be finite and non-negative")

    expected_dim = 11 if motion_model == "ca" else 9
    if kf.dim_x != expected_dim or kf.dim_z != 5:
        raise ValueError(f"{motion_model.upper()} filter requires dim_x={expected_dim}, dim_z=5")

    kf.F = np.eye(expected_dim)
    kf.F[0, 5] = dt
    kf.F[1, 6] = dt
    kf.F[2, 7] = dt
    kf.F[3, 8] = dt
    if motion_model == "ca":
        kf.F[0, 9] = 0.5 * dt * dt
        kf.F[1, 10] = 0.5 * dt * dt
        kf.F[5, 9] = dt
        kf.F[6, 10] = dt
    kf.H = np.zeros((5, expected_dim))
    kf.H[:, :5] = np.eye(5)
    kf.R[2:, 2:] *= 10.0
    kf.P[5:, 5:] *= 1000.0
    kf.P *= 10.0

    if motion_model == "cv":
        # Preserve the original CV process-noise diagonal exactly.
        kf.Q[-1, -1] *= 0.01
        kf.Q[-2, -2] *= 0.01
        kf.Q[5:, 5:] *= 0.01
    else:
        kf.Q = np.eye(expected_dim)
        kf.Q[5:9, 5:9] *= 0.01
        kf.Q[9:11, 9:11] *= ca_accel_q


class KalmanBoxTracker(object):
    """
    This class represents the internal state of individual tracked objects observed as bbox.
    """
    count = 0

    def __init__(self, bbox, temp_feat, delta_t=3, orig=False, buffer_size=30, args=None):
        """
        Initialises a tracker using initial bounding box.
        """
        # The historical SU-T tracker uses a 9-state constant-velocity model.
        # A selectable 11-state constant-acceleration model is provided for
        # new experiments; keep CV as the default so old result provenance is
        # not changed implicitly.
        motion_model = str(getattr(args, "motion_model", "cv")).lower()
        if motion_model not in ("cv", "ca"):
            raise ValueError("motion_model must be 'cv' or 'ca'")
        self.motion_model = motion_model
        if not orig:
            from .UKF import UKF as U_KF
            self.kf = U_KF(dim_x=11 if motion_model == "ca" else 9, dim_z=5)
        else:
            points = MerweScaledSigmaPoints(7, alpha=0.1, beta=2., kappa=0.)
            self.kf = UKF(dim_x=7, dim_z=4, fx=self.fx, hx=self.hx, points=points)

        # State: [u,v,s,c,r,du,dv,ds,dc] (CV), or additionally [au,av] (CA).
        dt = float(getattr(args, "motion_dt", 1.0))
        configure_motion_filter(self.kf, motion_model, dt,
                                float(getattr(args, "ca_accel_q", 0.1)))

        self.kf.x[:5] = convert_bbox_to_z(bbox)

        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.last_observation = np.array([-1, -1, -1, -1, -1])  # placeholder
        self.last_observation_save = np.array([-1, -1, -1, -1, -1])
        self.observations = dict()
        self.history_observations = []
        self.velocity_lt = None
        self.velocity_rt = None
        self.velocity_lb = None
        self.velocity_rb = None
        self.delta_t = delta_t
        self.confidence_pre = None
        self.confidence = bbox[-1]
        self.args = args
        self.kf.args = args

        # add the following values and functions
        self.smooth_feat = None
        # Optional tracklet-level EMA feature used by the B1 association ablation.
        # This is kept separate from the original SU-T smooth_feat so that B0 and
        # B1 have an explicit, controllable difference.
        self.tracklet_ema_feat = None
        buffer_size = args.longterm_bank_length
        self.features = deque([], maxlen=buffer_size)
        self.update_features(temp_feat)

        # momentum of embedding update
        self.alpha = self.args.alpha

    def fx(self, x, dt):
        # State transition function
        n = len(x)
        F = np.eye(n)
        F[0, 5] = dt
        F[1, 6] = dt
        F[2, 7] = dt
        F[3, 8] = dt
        if n >= 11:
            F[0, 9] = 0.5 * dt * dt
            F[1, 10] = 0.5 * dt * dt
            F[5, 9] = dt
            F[6, 10] = dt
        return np.dot(F, x)

    def hx(self, x):
        # Measurement function
        return x[:4]

    # ReID. for update embeddings during tracking
    def update_features(self, feat, score=-1):
        feat /= np.linalg.norm(feat)
        self.curr_feat = feat

        if getattr(self.args, "tracklet_reid_ema", False):
            momentum = float(getattr(self.args, "reid_ema_momentum", 0.90))
            momentum = np.clip(momentum, 0.0, 0.9999)
            if self.tracklet_ema_feat is None:
                self.tracklet_ema_feat = feat.copy()
            else:
                self.tracklet_ema_feat = (
                    momentum * self.tracklet_ema_feat
                    + (1.0 - momentum) * feat
                )
                ema_norm = np.linalg.norm(self.tracklet_ema_feat)
                if ema_norm > 1e-12:
                    self.tracklet_ema_feat /= ema_norm

        if self.smooth_feat is None:
            self.smooth_feat = feat
        else:
            if self.args.adapfs:
                assert score > 0
                pre_w = self.alpha * (self.confidence / (self.confidence + score))
                cur_w = (1 - self.alpha) * (score / (self.confidence + score))
                sum_w = pre_w + cur_w
                pre_w = pre_w / sum_w
                cur_w = cur_w / sum_w
                self.smooth_feat = pre_w * self.smooth_feat + cur_w * feat
            else:
                self.smooth_feat = self.alpha * self.smooth_feat + (1 - self.alpha) * feat
        self.features.append(feat)
        self.smooth_feat /= np.linalg.norm(self.smooth_feat)

    def get_association_feature(self):
        """Return the feature used by the association cost calculation."""
        if (getattr(self.args, "tracklet_reid_ema", False)
                and self.tracklet_ema_feat is not None):
            return self.tracklet_ema_feat
        return self.smooth_feat

    def camera_update(self, warp_matrix):
        """
        update 'self.mean' of current tracklet with ecc results.
        Parameters
        ----------
        warp_matrix: warp matrix computed by ECC.
        """
        x1, y1, x2, y2, s = convert_x_to_bbox(self.kf.x)[0]
        x1_, y1_, _ = warp_matrix @ np.array([x1, y1, 1]).T
        x2_, y2_, _ = warp_matrix @ np.array([x2, y2, 1]).T
        # w, h = x2_ - x1_, y2_ - y1_
        # cx, cy = x1_ + w / 2, y1_ + h / 2
        self.kf.x[:5] = convert_bbox_to_z([x1_, y1_, x2_, y2_, s])

    def update(self, bbox, id_feature, update_feature=True):
        """
        Updates the state vector with observed bbox.
        """
        velocity_lt = None
        velocity_rt = None
        velocity_lb = None
        velocity_rb = None
        if bbox is not None:
            if self.last_observation.sum() >= 0:  # no previous observation
                previous_box = None
                for i in range(self.delta_t):
                    # dt = self.delta_t - i
                    if self.age - i - 1 in self.observations:
                        previous_box = self.observations[self.age - i - 1]
                        if velocity_lt is not None:
                            velocity_lt += speed_direction_lt(previous_box, bbox)
                            velocity_rt += speed_direction_rt(previous_box, bbox)
                            velocity_lb += speed_direction_lb(previous_box, bbox)
                            velocity_rb += speed_direction_rb(previous_box, bbox)
                        else:
                            velocity_lt = speed_direction_lt(previous_box, bbox)
                            velocity_rt = speed_direction_rt(previous_box, bbox)
                            velocity_lb = speed_direction_lb(previous_box, bbox)
                            velocity_rb = speed_direction_rb(previous_box, bbox)
                        # break
                if previous_box is None:
                    previous_box = self.last_observation
                    self.velocity_lt = speed_direction_lt(previous_box, bbox)
                    self.velocity_rt = speed_direction_rt(previous_box, bbox)
                    self.velocity_lb = speed_direction_lb(previous_box, bbox)
                    self.velocity_rb = speed_direction_rb(previous_box, bbox)
                else:
                    self.velocity_lt = velocity_lt
                    self.velocity_rt = velocity_rt
                    self.velocity_lb = velocity_lb
                    self.velocity_rb = velocity_rb
            """
              Insert new observations. This is a ugly way to maintain both self.observations
              and self.history_observations. Bear it for the moment.
            """
            self.last_observation = bbox
            self.last_observation_save = bbox
            self.observations[self.age] = bbox
            self.history_observations.append(bbox)

            self.time_since_update = 0
            self.history = []
            self.hits += 1
            self.hit_streak += 1
            self.kf.update(convert_bbox_to_z(bbox))
            # add interface for update feature or not
            if update_feature:
                if self.args.adapfs:
                    self.update_features(id_feature, score=bbox[-1])
                else:
                    self.update_features(id_feature)
            self.confidence_pre = self.confidence
            self.confidence = bbox[-1]
        else:
            self.kf.update(bbox)
            self.confidence_pre = None

    def predict(self):
        """
        Advances the state vector and returns the predicted bounding box estimate.
        """
        if ((self.kf.x[7] + self.kf.x[2]) <= 0):
            self.kf.x[7] *= 0.0

        self.kf.predict()
        self.age += 1
        if (self.time_since_update > 0):
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(convert_x_to_bbox(self.kf.x))
        if not self.confidence_pre:
            return self.history[-1], np.clip(self.kf.x[3], self.args.track_thresh, 1.0), np.clip(self.confidence, 0.1,
                                                                                                 self.args.track_thresh)
        else:
            return self.history[-1], np.clip(self.kf.x[3], self.args.track_thresh, 1.0), np.clip(
                self.confidence - (self.confidence_pre - self.confidence), 0.1, self.args.track_thresh)

    def get_state(self):
        """
        Returns the current bounding box estimate.
        """
        return convert_x_to_bbox(self.kf.x)


"""
    We support multiple ways for association cost calculation, by default
    we use IoU. GIoU may have better performance in some situations. We note 
    that we hardly normalize the cost by all methods to (0,1) which may not be 
    the best practice.
"""
ASSO_FUNCS = {"iou": iou_batch,
              "giou": giou_batch,
              "ciou": ciou_batch,
              "diou": diou_batch,
              "ct_dist": ct_dist,
              "Height_Modulated_IoU": hmiou,
              "fishiou": fish_iou_batch
              }


class SU_T_ReID(object):
    def __init__(self, args, det_thresh, max_age=30, min_hits=3,
                 iou_threshold=0.3, delta_t=3, asso_func="iou", inertia=0.2):
        """
        Sets key parameters for SORT
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self.det_thresh = det_thresh
        self.delta_t = delta_t
        self.asso_func = ASSO_FUNCS[asso_func]
        self.inertia = inertia
        self.use_byte = args.use_byte
        self.args = args
        KalmanBoxTracker.count = 0
        self._confidence_boost_candidates = 0
        self._confidence_boost_promoted = 0

        if getattr(args, "adaptive_reid_fusion", False):
            logger.info(
                "[DCAF] confidence-adaptive FishIoU-ReID fusion enabled: "
                "range=[{:.3f}, {:.3f}]".format(
                    args.reid_scale_min, args.reid_scale_max)
            )

        if getattr(args, "tracklet_confidence_boost", False):
            logger.info(
                "[FT-CQA B2] enabled: beta={:.2f}, max_gain={:.2f}, "
                "min_support={:.2f}, fish_weight={:.2f}".format(
                    args.conf_boost_beta,
                    args.conf_boost_max_gain,
                    args.conf_boost_min_support,
                    args.conf_boost_fish_weight,
                )
            )
        if getattr(args, "appearance_reliability_gating", False):
            logger.info(
                "[B2-new] appearance reliability gating enabled: "
                "margin_tau={:.3f}, min_scale={:.2f}".format(
                    args.appearance_margin_tau, args.appearance_min_scale
                )
            )
        if getattr(args, "fish_iou_candidate_gate", False):
            logger.info(
                "[B2] FishIoU candidate constraint enabled: threshold={:.3f}".format(
                    args.fish_iou_gate_threshold)
            )

    def _calibrate_detection_scores(self, dets, id_features, trks):
        """Return association-only scores supported by reliable fish tracklets."""
        raw_scores = np.asarray(dets[:, 4], dtype=float)
        calibrated_scores = raw_scores.copy()
        if (not getattr(self.args, "tracklet_confidence_boost", False)
                or len(dets) == 0 or len(trks) == 0
                or id_features is None or len(self.trackers) == 0):
            return calibrated_scores

        track_features = np.asarray(
            [track.get_association_feature() for track in self.trackers], dtype=float
        )
        if (track_features.ndim != 2 or np.asarray(id_features).ndim != 2
                or len(track_features) != len(trks)
                or len(id_features) != len(dets)):
            return calibrated_scores

        fish_similarity = np.clip(np.asarray(self.asso_func(dets, trks), dtype=float), 0.0, 1.0)
        appearance_distance = embedding_distance(track_features, id_features).T
        appearance_similarity = np.clip(1.0 - appearance_distance, 0.0, 1.0)

        # Ambiguous appearance should contribute less than a clear top-1 Re-ID match.
        sorted_similarity = np.sort(appearance_similarity, axis=1)
        top1 = sorted_similarity[:, -1]
        if appearance_similarity.shape[1] > 1:
            top2 = sorted_similarity[:, -2]
            margin = np.maximum(top1 - top2, 0.0)
            margin_scale = max(float(self.args.conf_boost_appearance_margin), 1e-6)
            appearance_reliability = np.clip(margin / margin_scale, 0.0, 1.0)
        else:
            appearance_reliability = top1

        min_hits = max(int(self.args.conf_boost_min_track_hits), 1)
        age_tau = max(float(self.args.conf_boost_age_tau), 1e-6)
        hit_reliability = np.asarray(
            [min(max(track.hits, 1) / float(min_hits), 1.0) for track in self.trackers]
        )
        age_reliability = np.asarray(
            [np.exp(-max(track.time_since_update - 1, 0) / age_tau) for track in self.trackers]
        )
        track_reliability = hit_reliability * age_reliability

        fish_weight = np.clip(float(self.args.conf_boost_fish_weight), 0.0, 1.0)
        pair_support = (
            fish_weight * fish_similarity
            + (1.0 - fish_weight)
            * appearance_reliability[:, None]
            * appearance_similarity
        ) * track_reliability[None, :]
        support = np.max(pair_support, axis=1)

        candidates = np.logical_and(
            raw_scores > self.args.low_thresh, raw_scores < self.det_thresh
        )
        supported = np.logical_and(candidates, support >= self.args.conf_boost_min_support)
        gain = float(self.args.conf_boost_beta) * (1.0 - raw_scores) * support
        gain = np.minimum(gain, float(self.args.conf_boost_max_gain))
        calibrated_scores[supported] = np.clip(
            raw_scores[supported] + gain[supported], 0.0, 1.0
        )

        promoted = np.logical_and(supported, calibrated_scores >= self.det_thresh)
        self._confidence_boost_candidates += int(np.count_nonzero(candidates))
        self._confidence_boost_promoted += int(np.count_nonzero(promoted))
        if self.frame_count == 1 or self.frame_count % 100 == 0:
            logger.info(
                "[FT-CQA B2] frame={} candidates={} promoted={} (cumulative)".format(
                    self.frame_count,
                    self._confidence_boost_candidates,
                    self._confidence_boost_promoted,
                )
            )
        if getattr(args, "reid_only_association", False):
            logger.info(
                "[B2-ReID-only] enabled: high_distance_threshold={:.3f}, "
                "low_distance_threshold={:.3f}".format(
                    args.high_score_matching_thresh,
                    args.low_score_matching_thresh,
                )
            )
        if getattr(args, "nonlinear_confidence_mapping", False):
            logger.info(
                "[B4] nonlinear confidence-adaptive FishIoU-ReID fusion enabled: "
                "gamma={:.3f}".format(args.confidence_mapping_gamma)
            )
        return calibrated_scores

    # ECC for CMC
    def camera_update(self, trackers, warp_matrix):
        for tracker in trackers:
            tracker.camera_update(warp_matrix)

    def update(self, output_results, img_info, img_size, id_feature=None, warp_matrix=None):
        """
        Params:
          dets - a numpy array of detections in the format [[x1,y1,x2,y2,score],[x1,y1,x2,y2,score],...]
        Requires: this method must be called once for each frame even with empty detections (use np.empty((0, 5)) for frames without detections).
        Returns the a similar array, where the last column is the object ID.
        NOTE: The number of objects returned may differ from the number of detections provided.
        """
        if output_results is None:
            return np.empty((0, 5))

        if self.args.ECC:
            # camera update for all stracks
            if warp_matrix is not None:
                self.camera_update(self.trackers, warp_matrix)

        self.frame_count += 1
        self.args._caf_trace_frame = self.frame_count
        # post_process detections
        if output_results.shape[1] == 5:
            scores = output_results[:, 4]
            bboxes = output_results[:, :4]
        else:
            output_results = output_results.cpu().numpy()
            scores = output_results[:, 4] * output_results[:, 5]
            bboxes = output_results[:, :4]  # x1y1x2y2
        img_h, img_w = img_info[0], img_info[1]
        scale = min(img_size[0] / float(img_h), img_size[1] / float(img_w))
        bboxes /= scale
        all_dets = np.concatenate((bboxes, np.expand_dims(scores, axis=-1)), axis=1)

        trks = np.zeros((len(self.trackers), 6))
        ret = []
        for t, trk in enumerate(trks):
            pos, kalman_score, simple_score = self.trackers[t].predict()
            kalman_score_value = float(np.asarray(kalman_score).reshape(-1)[0])
            simple_score_value = float(np.asarray(simple_score).reshape(-1)[0])

            trk[:] = [
                float(pos[0][0]),
                float(pos[0][1]),
                float(pos[0][2]),
                float(pos[0][3]),
                kalman_score_value,
                simple_score_value,
            ]
        # One mask for the numeric rows AND track objects. In particular,
        # a finite but inverted box must not remain as a candidate track.
        keep = prediction_rows_mask(trks)
        trks = trks[keep]
        self.trackers = [track for track, valid in zip(self.trackers, keep) if valid]

        # FT-CQA changes only the score used to select an association stage. The
        # original detector score remains in all_dets[:, 4] for TCM and UKF.
        association_scores = self._calibrate_detection_scores(all_dets, id_feature, trks)
        inds_low = association_scores > self.args.low_thresh
        inds_high = association_scores < self.det_thresh
        inds_second = np.logical_and(inds_low, inds_high)
        if getattr(self.args, "tracklet_confidence_boost", False):
            remain_inds = association_scores >= self.det_thresh
        else:
            remain_inds = association_scores > self.det_thresh
        dets_second = all_dets[inds_second]
        dets = all_dets[remain_inds]
        id_feature_keep = id_feature[remain_inds]
        id_feature_second = id_feature[inds_second]

        velocities_lt = np.array(
            [trk.velocity_lt if trk.velocity_lt is not None else np.array((0, 0)) for trk in self.trackers])
        velocities_rt = np.array(
            [trk.velocity_rt if trk.velocity_rt is not None else np.array((0, 0)) for trk in self.trackers])
        velocities_lb = np.array(
            [trk.velocity_lb if trk.velocity_lb is not None else np.array((0, 0)) for trk in self.trackers])
        velocities_rb = np.array(
            [trk.velocity_rb if trk.velocity_rb is not None else np.array((0, 0)) for trk in self.trackers])
        last_boxes = np.array([trk.last_observation for trk in self.trackers])
        k_observations = np.array(
            [k_previous_obs(trk.observations, trk.age, self.delta_t) for trk in self.trackers])

        """
            First round of association
        """
        if self.args.EG_weight_high_score > 0 and self.args.TCM_first_step:
            track_features = np.asarray([track.get_association_feature() for track in self.trackers],
                                        dtype=float)
            emb_dists = embedding_distance(track_features, id_feature_keep).T
            if self.args.with_longterm_reid or self.args.with_longterm_reid_correction:
                long_track_features = np.asarray([np.vstack(list(track.features)).mean(0) for track in self.trackers],
                                                 dtype=float)
                assert track_features.shape == long_track_features.shape
                long_emb_dists = embedding_distance(long_track_features, id_feature_keep).T
                assert emb_dists.shape == long_emb_dists.shape
                matched, unmatched_dets, unmatched_trks = associate_4_points_with_score_with_reid(
                    dets, trks, self.iou_threshold, velocities_lt, velocities_rt, velocities_lb, velocities_rb,
                    k_observations, self.inertia, self.asso_func, self.args, emb_cost=emb_dists,
                    weights=(1.0, self.args.EG_weight_high_score), thresh=self.args.high_score_matching_thresh,
                    long_emb_dists=long_emb_dists, with_longterm_reid=self.args.with_longterm_reid,
                    longterm_reid_weight=self.args.longterm_reid_weight,
                    with_longterm_reid_correction=self.args.with_longterm_reid_correction,
                    longterm_reid_correction_thresh=self.args.longterm_reid_correction_thresh,
                    dataset=self.args.dataset,
                    adaptive_reid_fusion=getattr(self.args, "adaptive_reid_fusion", False),
                    mahalanobis_gating=getattr(self.args, "mahalanobis_gating", False),
                    mahalanobis_threshold=getattr(self.args, "mahalanobis_threshold", 11.070),
                    track_objects=self.trackers,
                    uncertainty_dynamic_fusion=getattr(self.args, "uncertainty_dynamic_fusion", False),
                    uncertainty_reid_gain=getattr(self.args, "uncertainty_reid_gain", 0.50),
                    appearance_reliability_gating=getattr(
                        self.args, "appearance_reliability_gating", False),
                    appearance_margin_tau=getattr(self.args, "appearance_margin_tau", 0.10),
                    appearance_min_scale=getattr(self.args, "appearance_min_scale", 0.25),
                    fish_iou_candidate_gate=getattr(self.args, "fish_iou_candidate_gate", False),
                    fish_iou_gate_threshold=getattr(self.args, "fish_iou_gate_threshold", 0.15))
            else:
                matched, unmatched_dets, unmatched_trks = associate_4_points_with_score_with_reid(
                    dets, trks, self.iou_threshold, velocities_lt, velocities_rt, velocities_lb, velocities_rb,
                    k_observations, self.inertia, self.asso_func, self.args, emb_cost=emb_dists,
                    weights=(1.0, self.args.EG_weight_high_score), thresh=self.args.high_score_matching_thresh,
                    adaptive_reid_fusion=getattr(self.args, "adaptive_reid_fusion", False),
                    mahalanobis_gating=getattr(self.args, "mahalanobis_gating", False),
                    mahalanobis_threshold=getattr(self.args, "mahalanobis_threshold", 11.070),
                    track_objects=self.trackers,
                    uncertainty_dynamic_fusion=getattr(self.args, "uncertainty_dynamic_fusion", False),
                    uncertainty_reid_gain=getattr(self.args, "uncertainty_reid_gain", 0.50),
                    appearance_reliability_gating=getattr(
                        self.args, "appearance_reliability_gating", False),
                    appearance_margin_tau=getattr(self.args, "appearance_margin_tau", 0.10),
                    appearance_min_scale=getattr(self.args, "appearance_min_scale", 0.25),
                    fish_iou_candidate_gate=getattr(self.args, "fish_iou_candidate_gate", False),
                    fish_iou_gate_threshold=getattr(self.args, "fish_iou_gate_threshold", 0.15))
        elif self.args.TCM_first_step:
            matched, unmatched_dets, unmatched_trks = associate_4_points_with_score(
                dets, trks, self.iou_threshold, velocities_lt, velocities_rt, velocities_lb, velocities_rb,
                k_observations, self.inertia, self.asso_func, self.args)

        # update with id feature
        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :], id_feature_keep[m[0], :])

        """
            Second round of associaton by OCR
        """
        # BYTE association
        if self.use_byte and len(dets_second) > 0 and unmatched_trks.shape[0] > 0:
            u_trks = trks[unmatched_trks]
            u_tracklets = [self.trackers[index] for index in unmatched_trks]
            iou_left = self.asso_func(dets_second, u_trks)
            iou_left = np.array(iou_left)
            low_conf_recovery = getattr(self.args, "low_conf_reid_recovery", False)
            recovery_gate = getattr(self.args, "low_conf_iou_gate", 0.10)
            reid_only = getattr(self.args, "reid_only_association", False)
            if iou_left.size > 0 and (reid_only or iou_left.max() > self.iou_threshold or low_conf_recovery):
                """
                    NOTE: by using a lower threshold, e.g., self.iou_threshold - 0.1, you may
                    get a higher performance especially on MOT17/MOT20 datasets. But we keep it
                    uniform here for simplicity
                """
                if self.args.TCM_byte_step:
                    iou_left_ori = copy.deepcopy(iou_left)
                    iou_left -= np.array(
                        cal_score_dif_batch_two_score(dets_second, u_trks) * self.args.TCM_byte_step_weight)
                    iou_left_thre = iou_left
                else:
                    iou_left_thre = iou_left
                if reid_only:
                    u_track_features = np.asarray(
                        [track.get_association_feature() for track in u_tracklets], dtype=float)
                    emb_dists_low_score = embedding_distance(
                        u_track_features, id_feature_second).T
                    matched_indices = linear_assignment(emb_dists_low_score)
                elif low_conf_recovery:
                    # Keep only geometrically plausible candidates, then use Re-ID
                    # to resolve ambiguous low-score detections.
                    u_track_features = np.asarray([track.get_association_feature() for track in u_tracklets], dtype=float)
                    emb_dists_low_score = embedding_distance(u_track_features, id_feature_second).T
                    det_scores_low = np.clip(np.asarray(dets_second[:, -1], dtype=float), 0.0, 1.0)
                    reid_scale_low = 0.75 + 0.50 * (1.0 - det_scores_low)
                    recovery_cost = -iou_left + self.args.low_conf_reid_weight * reid_scale_low[:, None] * emb_dists_low_score
                    recovery_cost[iou_left < recovery_gate] = 1e6
                    matched_indices = linear_assignment(recovery_cost)
                elif self.args.EG_weight_low_score > 0:
                    u_track_features = np.asarray([track.get_association_feature() for track in u_tracklets], dtype=float)
                    emb_dists_low_score = embedding_distance(u_track_features, id_feature_second).T
                    matched_indices = linear_assignment(-iou_left + self.args.EG_weight_low_score * emb_dists_low_score,
                                                        )
                else:
                    matched_indices = linear_assignment(-iou_left)
                to_remove_trk_indices = []
                for m in matched_indices:
                    det_ind, trk_ind = m[0], unmatched_trks[m[1]]
                    if reid_only:
                        if emb_dists_low_score[m[0], m[1]] > self.args.low_score_matching_thresh:
                            continue
                    elif self.args.with_longterm_reid_correction and self.args.EG_weight_low_score > 0:
                        if iou_left_thre[m[0], m[1]] < self.iou_threshold or emb_dists_low_score[
                            m[0], m[1]] > self.args.longterm_reid_correction_thresh_low:
                            print("correction 2nd:", emb_dists_low_score[m[0], m[1]])
                            continue
                    else:
                        accept_threshold = recovery_gate if low_conf_recovery else self.iou_threshold
                        if iou_left_thre[m[0], m[1]] < accept_threshold:
                            continue
                    self.trackers[trk_ind].update(dets_second[det_ind, :], id_feature_second[det_ind, :],
                                                  update_feature=False)  # [hgx0523] do not update with id feature
                    to_remove_trk_indices.append(trk_ind)
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(to_remove_trk_indices))

        if (not getattr(self.args, "reid_only_association", False)
                and unmatched_dets.shape[0] > 0 and unmatched_trks.shape[0] > 0):
            left_dets = dets[unmatched_dets]
            # left_id_feature = id_feature_keep[unmatched_dets]       # update id feature, if needed
            left_trks = last_boxes[unmatched_trks]
            iou_left = self.asso_func(left_dets, left_trks)
            iou_left = np.array(iou_left)

            if iou_left.max() > self.iou_threshold:
                """
                    NOTE: by using a lower threshold, e.g., self.iou_threshold - 0.1, you may
                    get a higher performance especially on MOT17/MOT20 datasets. But we keep it
                    uniform here for simplicity
                """
                rematched_indices = linear_assignment(-iou_left)
                to_remove_det_indices = []
                to_remove_trk_indices = []
                for m in rematched_indices:
                    det_ind, trk_ind = unmatched_dets[m[0]], unmatched_trks[m[1]]
                    if iou_left[m[0], m[1]] < self.iou_threshold:
                        continue
                    self.trackers[trk_ind].update(dets[det_ind, :], id_feature_keep[det_ind, :], update_feature=False)
                    to_remove_det_indices.append(det_ind)
                    to_remove_trk_indices.append(trk_ind)
                unmatched_dets = np.setdiff1d(unmatched_dets, np.array(to_remove_det_indices))
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(to_remove_trk_indices))

        for m in unmatched_trks:
            self.trackers[m].update(None, None)

        # create and initialise new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i, :], id_feature_keep[i, :], delta_t=self.delta_t, args=self.args)
            self.trackers.append(trk)
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            if trk.last_observation.sum() < 0:
                d = trk.get_state()[0][:4]
            else:
                """
                    this is optional to use the recent observation or the kalman filter prediction,
                    we didn't notice significant difference here
                """
                d = trk.last_observation[:4]
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                # +1 as MOT benchmark requires positive
                ret.append(np.concatenate((d, [trk.id + 1])).reshape(1, -1))
            i -= 1
            # remove dead tracklet
            if (trk.time_since_update > self.max_age):
                self.trackers.pop(i)
        if (len(ret) > 0):
            return np.concatenate(ret)
        return np.empty((0, 5))

    def update_public(self, dets, cates, scores):
        self.frame_count += 1

        det_scores = np.ones((dets.shape[0], 1))
        dets = np.concatenate((dets, det_scores), axis=1)

        remain_inds = scores > self.det_thresh

        cates = cates[remain_inds]
        dets = dets[remain_inds]

        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        ret = []
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()[0]
            cat = self.trackers[t].cate
            trk[:] = [pos[0], pos[1], pos[2], pos[3], cat]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)

        velocities = np.array([trk.velocity if trk.velocity is not None else np.array((0, 0)) for trk in self.trackers])
        last_boxes = np.array([trk.last_observation for trk in self.trackers])
        k_observations = np.array([k_previous_obs(trk.observations, trk.age, self.delta_t) for trk in self.trackers])

        matched, unmatched_dets, unmatched_trks = associate_kitti \
            (dets, trks, cates, self.iou_threshold, velocities, k_observations, self.inertia)

        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :])

        if unmatched_dets.shape[0] > 0 and unmatched_trks.shape[0] > 0:
            """
                The re-association stage by OCR.
                NOTE: at this stage, adding other strategy might be able to continue improve
                the performance, such as BYTE association by ByteTrack. 
            """
            left_dets = dets[unmatched_dets]
            left_trks = last_boxes[unmatched_trks]
            left_dets_c = left_dets.copy()
            left_trks_c = left_trks.copy()

            iou_left = self.asso_func(left_dets_c, left_trks_c)
            iou_left = np.array(iou_left)
            det_cates_left = cates[unmatched_dets]
            trk_cates_left = trks[unmatched_trks][:, 4]
            num_dets = unmatched_dets.shape[0]
            num_trks = unmatched_trks.shape[0]
            cate_matrix = np.zeros((num_dets, num_trks))
            for i in range(num_dets):
                for j in range(num_trks):
                    if det_cates_left[i] != trk_cates_left[j]:
                        """
                            For some datasets, such as KITTI, there are different categories,
                            we have to avoid associate them together.
                        """
                        cate_matrix[i][j] = -1e6
            iou_left = iou_left + cate_matrix
            if iou_left.max() > self.iou_threshold - 0.1:
                rematched_indices = linear_assignment(-iou_left)
                to_remove_det_indices = []
                to_remove_trk_indices = []
                for m in rematched_indices:
                    det_ind, trk_ind = unmatched_dets[m[0]], unmatched_trks[m[1]]
                    if iou_left[m[0], m[1]] < self.iou_threshold - 0.1:
                        continue
                    self.trackers[trk_ind].update(dets[det_ind, :])
                    to_remove_det_indices.append(det_ind)
                    to_remove_trk_indices.append(trk_ind)
                unmatched_dets = np.setdiff1d(unmatched_dets, np.array(to_remove_det_indices))
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(to_remove_trk_indices))

        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i, :])
            trk.cate = cates[i]
            self.trackers.append(trk)
        i = len(self.trackers)

        for trk in reversed(self.trackers):
            if trk.last_observation.sum() > 0:
                d = trk.last_observation[:4]
            else:
                d = trk.get_state()[0]
            if (trk.time_since_update < 1):
                if (self.frame_count <= self.min_hits) or (trk.hit_streak >= self.min_hits):
                    # id+1 as MOT benchmark requires positive
                    ret.append(np.concatenate((d, [trk.id + 1], [trk.cate], [0])).reshape(1, -1))
                if trk.hit_streak == self.min_hits:
                    # Head Padding (HP): recover the lost steps during initializing the track
                    for prev_i in range(self.min_hits - 1):
                        prev_observation = trk.history_observations[-(prev_i + 2)]
                        ret.append((np.concatenate((prev_observation[:4], [trk.id + 1], [trk.cate],
                                                    [-(prev_i + 1)]))).reshape(1, -1))
            i -= 1
            if (trk.time_since_update > self.max_age):
                self.trackers.pop(i)

        if (len(ret) > 0):
            return np.concatenate(ret)
        return np.empty((0, 7))
