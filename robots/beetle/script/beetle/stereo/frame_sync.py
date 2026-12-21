"""Pair the two side-camera streams by capture time (stage 1-2).

Everything after this module receives StereoPair objects only, so the source
(bag now, live ROS topics later) does not matter downstream.

Time conventions
----------------
t1, t2  : header.stamp (capture time) in seconds. t2 already includes
          `time_offset` (clock correction for camera 2, 0 in simulation).
recv1/2 : time the message was recorded in the bag (for latency diagnosis).
dt      : t2 - t1. The pair represents time t1 (the map lives in camera 1).

The pure parts (match_stamps, decode_image, StereoPair) do not need ROS;
rosbag is imported only by the bag reader.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from beetle.stereo.camera_model import CameraModel

DEFAULT_SYNC = {
    'image_topic': '/{robot}/side_cam/image_raw/compressed',
    'info_topic': '/{robot}/side_cam/camera_info',
    'slop': 0.010,
    'max_dt': 0.002,
    'time_offset': 0.0,
}


def sync_config(cfg):
    """`stereo:` dict -> sync parameters with defaults filled in."""
    out = dict(DEFAULT_SYNC)
    out.update((cfg or {}).get('sync') or {})
    return out


def topic_for(template, robot):
    return template.format(robot=robot)


# ----------------------------------------------------------------------
# data
# ----------------------------------------------------------------------
@dataclass
class StereoPair:
    index: int                 # position in the list of matched pairs
    t1: float
    t2: float
    image1: np.ndarray         # BGR uint8
    image2: np.ndarray
    cam1: CameraModel
    cam2: CameraModel
    recv1: float = float('nan')
    recv2: float = float('nan')
    extra: dict = field(default_factory=dict)

    @property
    def dt(self):
        return self.t2 - self.t1

    @property
    def stamp(self):
        return self.t1


# ----------------------------------------------------------------------
# image decoding (no cv_bridge: works the same for bag and live messages)
# ----------------------------------------------------------------------
_RAW_CHANNELS = {'rgb8': 3, 'bgr8': 3, 'mono8': 1, 'rgba8': 4, 'bgra8': 4}
_RAW_TO_BGR = {'rgb8': cv2.COLOR_RGB2BGR, 'mono8': cv2.COLOR_GRAY2BGR,
               'rgba8': cv2.COLOR_RGBA2BGR, 'bgra8': cv2.COLOR_BGRA2BGR}


def decode_image(msg):
    """sensor_msgs/Image or sensor_msgs/CompressedImage -> BGR uint8 (H, W, 3)."""
    if hasattr(msg, 'format'):                      # CompressedImage
        if 'compressedDepth' in msg.format:
            raise ValueError('compressedDepth is not supported')
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError('failed to decode compressed image (%s)' % msg.format)
        return img                                  # imdecode always returns BGR

    enc = msg.encoding
    if enc not in _RAW_CHANNELS:
        raise ValueError('unsupported encoding: %s' % enc)
    ch = _RAW_CHANNELS[enc]
    h, w = msg.height, msg.width
    # rows may be padded: use step, then crop to width * channels
    rows = np.frombuffer(msg.data, np.uint8).reshape(h, msg.step)[:, :w * ch]
    img = rows.reshape(h, w, ch) if ch > 1 else rows.reshape(h, w)
    if enc == 'bgr8':
        return img.copy()                           # frombuffer is read-only
    return cv2.cvtColor(img, _RAW_TO_BGR[enc])


# ----------------------------------------------------------------------
# pairing
# ----------------------------------------------------------------------
def match_stamps(s1, s2, slop):
    """One-to-one nearest-time pairing.

    s1, s2 : 1-D arrays of times [s] (any order).
    Returns a list of (i, j) indices into s1 / s2 with |s2[j] - s1[i]| <= slop,
    each i and each j used at most once, sorted by s1[i]. Pairs are decided
    from the smallest |dt| upward, so the result is deterministic.
    Keep slop below half the frame period, otherwise neighbouring frames
    become ambiguous.
    """
    s1 = np.asarray(s1, dtype=float).ravel()
    s2 = np.asarray(s2, dtype=float).ravel()
    if s1.size == 0 or s2.size == 0:
        return []
    order2 = np.argsort(s2, kind='stable')
    s2s = s2[order2]
    k = np.searchsorted(s2s, s1)

    cand_i, cand_j, cand_d = [], [], []
    for off in (-1, 0):                             # left / right neighbour
        jj = k + off
        ok = (jj >= 0) & (jj < s2s.size)
        ii = np.nonzero(ok)[0]
        js = jj[ok]
        d = np.abs(s2s[js] - s1[ii])
        keep = d <= slop
        cand_i.append(ii[keep])
        cand_j.append(order2[js[keep]])
        cand_d.append(d[keep])
    ci = np.concatenate(cand_i)
    cj = np.concatenate(cand_j)
    cd = np.concatenate(cand_d)

    used_i, used_j, pairs = set(), set(), []
    for n in np.lexsort((ci, cd)):                  # by |dt|, then by i
        i, j = int(ci[n]), int(cj[n])
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        pairs.append((i, j))
    pairs.sort(key=lambda p: s1[p[0]])
    return pairs


def interval_stats(stamps, drop_factor=1.5):
    """Frame interval statistics of one stream: (median period, number of drops)."""
    s = np.sort(np.asarray(stamps, dtype=float))
    if s.size < 2:
        return float('nan'), 0
    d = np.diff(s)
    period = float(np.median(d))
    return period, int(np.sum(d > drop_factor * period))


# ----------------------------------------------------------------------
# bag input
# ----------------------------------------------------------------------
def _time_window(bag, start, end):
    """Seconds relative to the bag start -> (rospy.Time or None, rospy.Time or None)."""
    import rospy
    t0 = bag.get_start_time()
    st = rospy.Time.from_sec(t0 + start) if start is not None else None
    en = rospy.Time.from_sec(t0 + end) if end is not None else None
    return st, en


def read_stamps(bag, topic, start_time=None, end_time=None):
    """(capture stamps, record times) of every message on `topic`, in bag order."""
    stamps, recv = [], []
    for _, msg, t in bag.read_messages(topics=[topic], start_time=start_time,
                                       end_time=end_time):
        stamps.append(msg.header.stamp.to_sec())
        recv.append(t.to_sec())
    return np.array(stamps), np.array(recv)


def read_camera_model(bag, topic, start_time=None, end_time=None, tol=1e-6):
    """CameraModel from the first camera_info, plus how many later ones differ."""
    model, n, n_changed = None, 0, 0
    for _, msg, _ in bag.read_messages(topics=[topic], start_time=start_time,
                                       end_time=end_time):
        n += 1
        m = CameraModel.from_camera_info(msg)
        if model is None:
            model = m
        elif (m.intrinsics_difference(model) > tol
              or not np.allclose(m.D, model.D, atol=tol)):
            n_changed += 1
    if model is None:
        raise RuntimeError('no camera_info on %s' % topic)
    return model, n, n_changed


class BagStereoReader(object):
    """Synchronized stereo pairs from a bag, without loading every image.

    Pass 1 (constructor) reads only time stamps and decides the pairs.
    Pass 2 (__iter__) decodes only the images that belong to selected pairs
    and yields each StereoPair as soon as both images are available.

    start / end are seconds relative to the bag start. stride keeps every
    n-th usable pair. Only pairs with |dt| <= max_dt are yielded
    (max_dt=None: all matched pairs).
    """

    def __init__(self, bag_path, robots=('beetle1', 'beetle2'), sync=None,
                 start=None, end=None, stride=1, max_dt='config'):
        import rosbag
        self.sync = dict(DEFAULT_SYNC)
        self.sync.update(sync or {})
        self.robots = tuple(robots)
        self.bag = rosbag.Bag(bag_path)
        self.window = _time_window(self.bag, start, end)
        self.image_topics = [topic_for(self.sync['image_topic'], r) for r in self.robots]
        self.info_topics = [topic_for(self.sync['info_topic'], r) for r in self.robots]

        # intrinsics
        self.cam1, n1, c1 = read_camera_model(self.bag, self.info_topics[0], *self.window)
        self.cam2, n2, c2 = read_camera_model(self.bag, self.info_topics[1], *self.window)
        self.info_counts = (n1, n2)
        self.info_changes = (c1, c2)

        # pass 1: stamps only
        self.stamps1, self.recv1 = read_stamps(self.bag, self.image_topics[0], *self.window)
        s2_raw, self.recv2 = read_stamps(self.bag, self.image_topics[1], *self.window)
        self.stamps2 = s2_raw + float(self.sync['time_offset'])
        self.matches = match_stamps(self.stamps1, self.stamps2, float(self.sync['slop']))

        if max_dt == 'config':
            max_dt = self.sync['max_dt']
        self.max_dt = max_dt
        usable = [(n, ij) for n, ij in enumerate(self.matches)
                  if max_dt is None or abs(self.dt[n]) <= max_dt]
        self.selected = usable[::max(int(stride), 1)]     # [(pair index, (i, j))]

    # ------------------------------------------------------------------
    @property
    def dt(self):
        """dt of every matched pair (before max_dt / stride)."""
        if not self.matches:
            return np.zeros(0)
        i, j = np.array(self.matches).T
        return self.stamps2[j] - self.stamps1[i]

    def stats(self):
        p1, d1 = interval_stats(self.stamps1)
        p2, d2 = interval_stats(self.stamps2)
        dt = self.dt
        return {
            'topics': self.image_topics,
            'frames': (self.stamps1.size, self.stamps2.size),
            'period': (p1, p2),
            'drops': (d1, d2),
            'matched': len(self.matches),
            'unmatched': (self.stamps1.size - len(self.matches),
                          self.stamps2.size - len(self.matches)),
            'selected': len(self.selected),
            'dt_mean': float(np.mean(dt)) if dt.size else float('nan'),
            'dt_std': float(np.std(dt)) if dt.size else float('nan'),
            'dt_absmax': float(np.max(np.abs(dt))) if dt.size else float('nan'),
            'latency_mean': (float(np.mean(self.recv1 - self.stamps1)) if self.stamps1.size else float('nan'),
                             float(np.mean(self.recv2 - (self.stamps2 - self.sync['time_offset'])))
                             if self.stamps2.size else float('nan')),
            'latency_max': (float(np.max(self.recv1 - self.stamps1)) if self.stamps1.size else float('nan'),
                            float(np.max(self.recv2 - (self.stamps2 - self.sync['time_offset'])))
                            if self.stamps2.size else float('nan')),
            'info_changes': self.info_changes,
        }

    def __len__(self):
        return len(self.selected)

    def __iter__(self):
        # message index within each topic -> pair index
        want1 = {ij[0]: n for n, ij in self.selected}
        want2 = {ij[1]: n for n, ij in self.selected}
        pending = {}
        count = {self.image_topics[0]: -1, self.image_topics[1]: -1}
        # same topics and window as pass 1, so per-topic message indices agree
        for topic, msg, t in self.bag.read_messages(topics=self.image_topics,
                                                    start_time=self.window[0],
                                                    end_time=self.window[1]):
            count[topic] += 1
            k = count[topic]
            side = 0 if topic == self.image_topics[0] else 1
            n = (want1 if side == 0 else want2).get(k)
            if n is None:
                continue
            slot = pending.setdefault(n, [None, None])
            slot[side] = decode_image(msg)
            if slot[0] is not None and slot[1] is not None:
                del pending[n]
                i, j = self.matches[n]
                yield StereoPair(index=n,
                                 t1=float(self.stamps1[i]), t2=float(self.stamps2[j]),
                                 image1=slot[0], image2=slot[1],
                                 cam1=self.cam1, cam2=self.cam2,
                                 recv1=float(self.recv1[i]), recv2=float(self.recv2[j]))

    def close(self):
        self.bag.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class RosStereoSync(object):
    """Live counterpart of BagStereoReader (stage 1-5): StereoPair from ROS topics.

    Pairs are formed by message_filters.ApproximateTimeSynchronizer with the
    same `slop`; pairs with |dt| > max_dt are discarded. Only the LATEST pair is
    kept: if processing is slower than the camera rate, older pairs are
    dropped (counted in n_overwritten) instead of queueing up. Images are
    decoded in get_latest(), not in the subscriber callback.

    time_offset is NOT applied here (ApproximateTimeSynchronizer compares raw
    stamps); a warning is printed if it is non-zero. Fine in simulation.

        sync = RosStereoSync(('beetle1', 'beetle2'), sync_config(cfg))
        while not rospy.is_shutdown():
            pair = sync.get_latest(timeout=1.0)
    """

    def __init__(self, robots=('beetle1', 'beetle2'), sync=None, queue_size=10,
                 info_timeout=10.0):
        import threading
        import message_filters
        import rospy
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image

        self.sync = dict(DEFAULT_SYNC)
        self.sync.update(sync or {})
        self.robots = tuple(robots)
        self.image_topics = [topic_for(self.sync['image_topic'], r) for r in self.robots]
        self.info_topics = [topic_for(self.sync['info_topic'], r) for r in self.robots]
        if float(self.sync['time_offset']) != 0.0:
            rospy.logwarn('RosStereoSync: time_offset=%.4f is ignored (raw stamps are compared)',
                          float(self.sync['time_offset']))

        self._rospy = rospy
        self._cond = threading.Condition()
        self._latest = None
        self.n_pairs = 0            # pairs formed by the synchronizer
        self.n_rejected = 0         # |dt| > max_dt
        self.n_overwritten = 0      # replaced before anyone took them

        msg_type = CompressedImage if self.image_topics[0].endswith('/compressed') else Image
        subs = [message_filters.Subscriber(t, msg_type, queue_size=queue_size,
                                           buff_size=2 ** 24) for t in self.image_topics]
        self._sync = message_filters.ApproximateTimeSynchronizer(
            subs, queue_size=queue_size, slop=float(self.sync['slop']))
        self._sync.registerCallback(self._callback)

        # intrinsics: once at start-up, AFTER the image subscribers exist.
        # Gazebo starts a camera's 30 Hz cycle when the camera gets its first
        # subscriber. Waiting for camera_info first switched the two cameras on
        # at different moments: their frames were then 11-17 ms apart and every
        # pair was rejected by max_dt. Subscribing both images first keeps dt = 0.
        cams = []
        for topic in self.info_topics:
            rospy.loginfo('RosStereoSync: waiting for %s', topic)
            msg = rospy.wait_for_message(topic, CameraInfo, timeout=info_timeout)
            cams.append(CameraModel.from_camera_info(msg))
        self.cam1, self.cam2 = cams

    def _callback(self, m1, m2):
        t1, t2 = m1.header.stamp.to_sec(), m2.header.stamp.to_sec()
        max_dt = self.sync.get('max_dt')
        with self._cond:
            self.n_pairs += 1
            if max_dt is not None and abs(t2 - t1) > max_dt:
                self.n_rejected += 1
                return
            if self._latest is not None:
                self.n_overwritten += 1
            recv = self._rospy.get_time()
            self._latest = (self.n_pairs - 1, t1, t2, m1, m2, recv)
            self._cond.notify_all()

    def get_latest(self, timeout=None):
        """Newest unread StereoPair, waiting up to timeout [s]; None on timeout."""
        with self._cond:
            if self._latest is None:
                self._cond.wait(timeout)
            item, self._latest = self._latest, None
        if item is None:
            return None
        n, t1, t2, m1, m2, recv = item
        return StereoPair(index=n, t1=t1, t2=t2, image1=decode_image(m1),
                          image2=decode_image(m2), cam1=self.cam1, cam2=self.cam2,
                          recv1=recv, recv2=recv)

    def stats(self):
        with self._cond:
            return {'pairs': self.n_pairs, 'rejected': self.n_rejected,
                    'overwritten': self.n_overwritten}
