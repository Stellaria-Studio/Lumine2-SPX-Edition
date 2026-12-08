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
    observation_height: int = 0
    capture_cursor: bool = True

    fields = (('temperature','采样温度'),('top_p','Top-p'),('deadline_ms','动作时限（ms）'),
              ('thinking_ms','思考预算（ms）'))

    def __post_init__(self):
        if (not isfinite(self.temperature) or self.temperature<=0. or not 0.<self.top_p<=1. or
                not 0.<self.deadline_ms<=20000. or not 0.<=self.thinking_ms<=5000.):
            raise ValueError('温度 > 0，Top-p > 0 且 ≤ 1，动作时限至多 20000 ms，思考预算 0–5000 ms')
        if type(self.observation_height) is not int or self.observation_height not in (0,360,720):
            raise ValueError('观察分辨率必须为 360p、720p 或发布默认值')
        if type(self.capture_cursor) is not bool:
            raise ValueError('光标捕获必须为布尔值')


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
