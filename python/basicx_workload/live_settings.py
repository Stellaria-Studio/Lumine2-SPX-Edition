"""User controls shared by the native overlay and its live inference owner."""

from dataclasses import dataclass
from math import isfinite
from threading import Lock


@dataclass(frozen=True)
class LiveSettings:
    temperature: float
    top_p: float
    deadline_ms: float
    thinking_ms: float

    fields = (('temperature','采样温度'),('top_p','Top-p'),('deadline_ms','动作时限（ms）'),
              ('thinking_ms','思考预算（ms）'))

    def __post_init__(self):
        if (not isfinite(self.temperature) or self.temperature<=0. or not 0.<self.top_p<=1. or
                not 0.<self.deadline_ms<=20000. or not 0.<=self.thinking_ms<=5000.):
            raise ValueError('温度 > 0，Top-p > 0 且 ≤ 1，动作时限至多 20000 ms，思考预算 0–5000 ms')


class LiveSettingsChannel:
    def __init__(self, initial):
        self.lock = Lock()
        self.requested = initial
        self.applied = initial

    def submit(self, settings):
        with self.lock:
            self.requested = settings

    def snapshot(self):
        with self.lock:
            return self.requested,self.applied

    def accept(self, settings):
        with self.lock:
            self.applied = settings
