"""Attempt measurements shared by recorded and live tracking."""

from collections import Counter, defaultdict


class Climb:
    """Accumulate attempt statistics from confirmed contacts on a media timeline."""

    def __init__(self, starts, finishes):
        self.starts = starts
        self.finishes = finishes
        self.started = self.completed = self.last_contact = None
        self.finish_since = self.previous_time = None
        self.previous = {}
        self.placements = defaultdict(Counter)
        self.seconds = Counter()
        self.off = set()

    def update(self, time, contacts, route=None, known=None):
        if self.completed is not None:
            return
        current = {
            limb: hold
            for limb, (state, hold) in contacts.items()
            if state == "contact" and hold is not None
        }
        hands = [current.get(side + "_hand") for side in ("left", "right")]
        if self.started is None:
            if not any(
                h is not None and (not self.starts or h in self.starts) for h in hands
            ):
                return
            self.started = time
        if current:
            self.last_contact = time
        gap = 0 if self.previous_time is None else time - self.previous_time
        if gap > 0.35 or gap < 0:
            self.previous = {}
            self.finish_since = None
        for hold in set(self.previous.values()) & set(current.values()):
            self.seconds[hold] += gap
        for limb, hold in current.items():
            if self.previous.get(limb) != hold:
                self.placements[hold][limb] += 1
            if (
                route is not None
                and hold not in route
                and (known is None or hold in known)
            ):
                self.off.add(hold)
        if all(h in self.finishes for h in hands):
            if self.finish_since is None:
                self.finish_since = time
            if time - self.finish_since >= 1 - 1e-8:
                self.completed = time
        else:
            self.finish_since = None
        self.previous = current
        self.previous_time = time

    def summary(self):
        if self.completed is not None:
            status = "Finish confirmed"
        elif not self.finishes:
            status = "Finish unmarked"
        elif self.started is None:
            status = "Waiting for start"
        elif self.finish_since is not None:
            status = "Checking finish"
        else:
            status = "Finish unconfirmed"
        duration = (
            None if self.started is None else round(self.last_contact - self.started, 3)
        )
        holds = [
            {
                "id": i,
                "placements": sum(counts.values()),
                "limbs": dict(counts),
                "seconds": round(self.seconds[i], 3),
            }
            for i, counts in self.placements.items()
        ]
        return {
            "status": status,
            "started": self.started,
            "completed": self.completed,
            "duration": duration,
            "holds": holds,
            "off": sorted(self.off),
            "placements": sum(h["placements"] for h in holds),
        }
