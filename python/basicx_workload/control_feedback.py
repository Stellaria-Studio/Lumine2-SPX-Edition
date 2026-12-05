"""Cheap image-motion evidence for already authorized directional controls."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ControlMotion:
    stamp: float
    state: str
    confidence: float = 0.


class VisualControlFeedback:
    """Estimate motion and scene cuts on terrain visible beside the avatar."""

    def __init__(self):
        self.previous = None
        self.stamp = 0.

    def observe(self, frame, stamp):
        import cv2
        import numpy as np

        rgb = frame.permute(1,2,0).numpy()
        gray = cv2.cvtColor(cv2.resize(rgb,(144,80),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY)
        # The minimap, edges, avatar and fixed interface elements carry no motion evidence.
        roi = gray[23:64,20:124]
        previous,last = self.previous,self.stamp
        self.previous,self.stamp = roi,stamp
        if previous is None or not 0.<stamp-last<=.18:
            return ControlMotion(stamp,'uncertain')
        if roi.std()<9. or previous.std()<9.:
            return ControlMotion(stamp,'uncertain')
        delta = cv2.absdiff(previous,roi)
        if (delta>36).mean()>.53:
            return ControlMotion(stamp,'cut')
        flow = cv2.calcOpticalFlowFarneback(previous,roi,None,.5,2,11,2,5,1.1,0)
        sides = np.concatenate((flow[3:-3,3:36:3],flow[3:-3,68:-3:3]),axis=1)[::3].reshape(-1,2)
        motion = float(np.median(np.linalg.norm(sides,axis=1)))
        rotation = float(np.linalg.norm(np.median(sides,axis=0)))
        if motion<.11:
            return ControlMotion(stamp,'still')
        if motion>5. or rotation>2.5 and rotation>.86*motion:
            return ControlMotion(stamp,'uncertain')
        return ControlMotion(stamp,'moving',min(1.,motion/.6))
