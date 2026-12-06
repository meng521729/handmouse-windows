"""Recognition gates for intentional poses in live palm mode."""

from math import dist


def wide_palm(hand, *, exiting=False):
    if hand.palm_label is not None:
        return (hand.palm_label == "palm" and hand.grip is not None
                and hand.grip.shortest_finger_span >= (.34 if exiting else .43)
                and hand.palm_spread >= (.22 if exiting else .25)
                and min(hand.thumb_distances.values()) >= (.42 if exiting else .50))
    return (hand.grip is not None
            and sum(hand.extended) >= 3
            and hand.grip.shortest_finger_span >= (.43 if exiting else .54)
            and hand.palm_spread >= (.27 if exiting else .34)
            and min(hand.thumb_distances.values()) >= (.51 if exiting else .68))


def grip_pose(hand, geometry, *, scrolling=False):
    grip = hand.grip
    if hand.palm_label is not None:
        if hand.palm_label == "thumb":
            # S4 normalization removes image rotation. Scrolling needs an upward thumb in the camera frame.
            if (grip and grip.thumb_rise >= (.06 if scrolling else .10)
                    and grip.thumb_upward >= (.20 if scrolling else .30)
                    and min(hand.thumb_distances.values()) > (.30 if scrolling else .36)):
                return "thumb"
            return "uncertain"
        if (hand.palm_label == "fist" and grip and grip.finger_span <= .66 and grip.thumb_lift < .62
                and min(hand.thumb_distances.values()) <= .70 and not index_pinch(hand, geometry)):
            return "fist"
        return None
    if grip is None or any(hand.extended) or grip.finger_span > (.72 if scrolling else .60):
        return None
    thumb_gap = min(hand.thumb_distances.values())
    if (thumb_gap >= (.43 if scrolling else .49)
            and grip.thumb_lift >= (.42 if scrolling else .55)
            and grip.thumb_rise >= (.08 if scrolling else .15)
            and grip.thumb_upward >= (.26 if scrolling else .38)):
        return "thumb"
    if index_pinch(hand, geometry):
        return None
    if grip.finger_span <= .50 and thumb_gap <= .58 and grip.thumb_lift < .52:
        return "fist"
    return "uncertain"


def index_pinch(hand, geometry):
    # Preserve an isolated thumb/index contact away from the palm as an ordinary pinch.
    distances = hand.thumb_distances
    return (hand.grip is not None and hand.grip.index_reach >= .53 and distances[8] <= geometry["pinch_close"]
            and min(distances[tip] for tip in (12, 16, 20)) - distances[8] >= geometry["pinch_ambiguity"])


class PalmIntents:
    def __init__(self):
        self.reset()

    def reset(self):
        self.reset_opening()
        self.fist_ready = False
        self.grip = self.uncurled_since = None

    def observe_grip(self, pose, stamp, rearm_ns, *, can_rearm=True):
        if pose is None and can_rearm:
            if self.uncurled_since is None:
                self.uncurled_since = stamp
            if stamp - self.uncurled_since >= rearm_ns:
                self.fist_ready = True
        else:
            self.uncurled_since = None
        if pose in (None, "uncertain"):
            self.grip = None

    def reset_opening(self):
        self.ready = False
        self.relaxed_since = self.open_since = self.open_anchor = None

    def opening(self, hand, stamp, rearm_ns, confirm_ns, *, relaxed):
        if not wide_palm(hand, exiting=True):
            self.open_since = self.open_anchor = None
            if relaxed:
                if self.relaxed_since is None:
                    self.relaxed_since = stamp
                if stamp - self.relaxed_since >= rearm_ns:
                    self.ready = True
            else:
                self.relaxed_since = None
            return False

        self.relaxed_since = None
        if not self.ready or not wide_palm(hand):
            self.open_since = self.open_anchor = None
            return False
        if self.open_since is None:
            self.open_since, self.open_anchor = stamp, hand.palm
        # Opening while translating is normal pointing. Consume the transition
        # so stopping with the palm already open cannot click.
        if dist(self.open_anchor, hand.palm) > .22 * hand.scale:
            self.reset_opening()
            return False
        if stamp - self.open_since < confirm_ns:
            return False
        self.reset_opening()
        return True

    def confirm_grip(self, pose, stamp, duration_ns):
        if self.grip is None or self.grip[0] != pose:
            self.grip = pose, stamp
        return stamp - self.grip[1] >= duration_ns
