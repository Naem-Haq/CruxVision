"""Infer one colour per attempt from sustained, distinct hand placements."""


class RouteDetector:
    def __init__(self, holds):
        self.colours = {
            h["id"]: h["colour"]
            for h in holds
            if h["colour"] not in {"manual", "unknown"}
        }
        self.since = {}
        self.seen = set()
        self.candidate = None
        self.confirmed = None
        self.votes = []
        self.ambiguous = False
        self.last = None
        self.streak = []
        self.support = {}

    def update(self, contacts, seconds):
        if self.confirmed:
            return
        if self.last is not None and seconds - self.last > 0.35:
            self.since.clear()
        self.last = seconds
        hands = {
            hold
            for limb, (status, hold) in contacts.items()
            if limb.endswith("_hand") and status == "contact" and hold in self.colours
        }
        self.since = {h: self.since.get(h, seconds) for h in hands}
        fresh = {h for h in hands - self.seen if seconds - self.since[h] >= 0.65}
        if not fresh:
            return
        self.seen.update(fresh)
        for hold in fresh:
            colour = self.colours[hold]
            self.support[colour] = self.support.get(colour, 0) + 1
        ranked = sorted(self.support.items(), key=lambda item: item[1], reverse=True)
        leader, count = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0
        # Recover from a noisy start even when an occasional wrong hold
        # interrupts the streak. Require a clear lead among distinct holds.
        if count >= 4 and count - runner_up >= 2 and count * 2 > len(self.seen):
            self.confirmed = leader
            self.ambiguous = True
            return
        colours = {self.colours[h] for h in fresh}
        # After conflicting evidence, require a fresh run of three distinct
        # same-colour holds. Mixed simultaneous placements break that run.
        if len(colours) == 1:
            colour = next(iter(colours))
            if self.streak and self.streak[-1] != colour:
                self.streak.clear()
            self.streak.extend([colour] * len(fresh))
        else:
            self.streak.clear()
        if self.ambiguous:
            if len(self.streak) >= 3:
                self.confirmed = self.streak[-1]
            return
        if self.candidate is None:
            if len(colours) != 1:
                self.ambiguous = True
            else:
                self.candidate = next(iter(colours))
            return
        if len(self.votes) + len(fresh) > 3 and len(colours) > 1:
            self.ambiguous = True
            return
        self.votes.extend(self.colours[h] for h in sorted(fresh))
        self.votes = self.votes[:3]
        if self.votes.count(self.candidate) >= 2:
            self.confirmed = self.candidate
        elif len(self.votes) == 3:
            self.ambiguous = True
            if len(self.streak) >= 3:
                self.confirmed = self.streak[-1]

    def status(self):
        return {
            "candidate": self.candidate,
            "confirmed": self.confirmed,
            "checked": len(self.votes),
            "matches": self.votes.count(self.candidate),
            "recovered": bool(self.confirmed and self.ambiguous),
            "ambiguous": self.ambiguous and not self.confirmed,
        }
