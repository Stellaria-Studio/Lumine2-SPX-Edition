"""Play timestamped control plans on a clock independent of inference."""

from dataclasses import dataclass, field
from collections import deque
from math import isfinite
from threading import Event, Lock, Thread
from time import perf_counter, sleep


class InputTransportDisconnected(RuntimeError):
    """An established input channel closed without acknowledging the next event."""


class InputRejected(RuntimeError):
    """The selected target did not accept an event on an established input channel."""


@dataclass(frozen=True)
class ExecutedControl:
    slot: int
    when: float
    motion: tuple[int,int,int]
    keys: frozenset[str]
    pressed: frozenset[str] = frozenset()


@dataclass
class ControlReceipt:
    observation: float
    epoch: int
    state: str = 'queued'
    acknowledged: Event = field(default_factory=Event)
    settled: Event = field(default_factory=Event)
    executed: list[ExecutedControl] = field(default_factory=list)
    first_slot: float = 0.
    first_input: float = 0.
    last_input: float = 0.
    slots: int = 0
    dropped_slots: int = 0
    events: int = 0
    valid: object = None
    expires: float = 0.
    carry_until: float = 0.
    carry_limit: float = 0.
    expected_action_at: float = 0.
    carried_slots: int = 0
    steering_after: float = 0.
    steering_until: float = 0.
    steering_interval: float = 0.
    steering_slots: int = 0
    steering_confirmed: bool = False
    scene_revision: int | None = None
    plan: tuple = ()
    adapted_taps: frozenset[str] = frozenset()
    stop_reason: str | None = None


class RollingControl:
    """The actuator owns held controls. A plan contains one-shot events and held states."""

    def __init__(self, actuator, *, can_act, hz=30, continuation=(), grace_slots=2, frame_age=.25,
                 movement_hold=0., movement_tail_pixels=0, steering_tail_pixels=0, visual_feedback=False,
                 tap_keys=()):
        if (hz <= 0 or grace_slots < 0 or frame_age <= 0 or not isfinite(movement_hold) or movement_hold<0. or
                any(type(limit) is not int or limit<0 for limit in (movement_tail_pixels,steering_tail_pixels)) or
                steering_tail_pixels and (not visual_feedback or steering_tail_pixels<movement_tail_pixels)):
            raise ValueError('Invalid control clock')
        self.actuator, self.can_act = actuator, can_act
        self.period, self.continuation = 1/hz, frozenset(continuation)
        self.tap_keys = frozenset(tap_keys)
        if self.tap_keys & self.continuation:
            raise ValueError('Tap controls cannot continue across inference')
        self.grace_slots, self.frame_age = grace_slots, frame_age
        self.movement_hold = movement_hold
        self.movement_tail_pixels = movement_tail_pixels
        self.steering_tail_pixels = steering_tail_pixels
        self.visual_feedback = visual_feedback
        self.motion = None
        self.last_motion = self.previous_motion = 0.
        self.still_since = 0.
        self.scene_revision = 0
        self.last_movement = None
        self.lock, self.stop = Lock(), Event()
        self.epoch, self.prompt, self.observation = 0, None, 0.
        self.latest_frame = self.last_heartbeat = 0.
        self.frame_interval, self.frame_delay = self.period, 0.
        self.pending = self.current = None
        self.cancelled = False
        self.active = set()
        self.effects = deque(maxlen=256)
        self.carried = deque(maxlen=512)
        self.tick_intervals, self.missed_ticks = deque(maxlen=18000), 0
        self.failure = None
        self.rejections = 0
        self.thread = Thread(target=self._run, name='BasicX rolling controls', daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join()

    def observe(self, stamp):
        with self.lock:
            if stamp>self.latest_frame:
                if self.steering_tail_pixels:
                    interval = stamp-self.latest_frame
                    if self.latest_frame and interval<=self.frame_age:
                        self.frame_interval = .8*self.frame_interval+.2*interval
                    delay = min(self.frame_age,max(0.,perf_counter()-stamp))
                    self.frame_delay = .8*self.frame_delay+.2*delay
                self.latest_frame = stamp

    def observe_motion(self, motion):
        with self.lock:
            if motion.state=='cut' and (self.motion is None or self.motion.state!='cut'):
                self.scene_revision += 1
            if motion.state=='moving':
                self.previous_motion = self.last_motion if self.motion is not None and self.motion.state=='moving' else 0.
                self.last_motion = motion.stamp
            self.still_since = (self.still_since or motion.stamp) if motion.state=='still' else 0.
            self.motion = motion

    def continued_movement(self, epoch, since, stamp):
        with self.lock:
            ticks = [keys for generation,when,keys in self.carried if generation==epoch and since<when<=stamp]
        groups = []
        for keys in ticks:
            if groups and groups[-1][0]==keys:
                groups[-1] = keys,groups[-1][1]+1
            else:
                groups.append((keys,1))
        return tuple(groups)

    def thinking_mode(self, now):
        with self.lock:
            if self.motion is not None and now-self.motion.stamp<.18:
                if self.motion.state=='cut':
                    return 'blocking',self.scene_revision
                if self.motion.state=='moving' and self.active and self.active<=self.continuation:
                    return 'background',self.scene_revision
            return 'deliberate',self.scene_revision

    def stationary_observation(self, now):
        with self.lock:
            return (not self.active and self.motion is not None and self.motion.state=='still' and
                    0.<=now-self.motion.stamp<.18)

    def change_task(self, prompt):
        with self.lock:
            self.epoch += 1
            self.prompt = prompt
            return self.epoch

    def task(self):
        with self.lock:
            return self.epoch, self.prompt

    def execution(self, receipt):
        with self.lock:
            return tuple(receipt.executed)

    def movement_until(self, receipt):
        with self.lock:
            if self.current is not None and self.current[2] is receipt and self.active:
                return max(receipt.carry_until,receipt.steering_until)
            return 0.

    def expect_action(self, epoch, ready_at):
        """Adjust an already validated hold to the next estimated input time."""
        with self.lock:
            if self.current is not None:
                receipt = self.current[2]
                now = perf_counter()
                if receipt.epoch==epoch and self.active:
                    if now<receipt.steering_until:
                        receipt.expected_action_at = ready_at
                    elif receipt.carry_limit and now<receipt.carry_until:
                        receipt.carry_until = min(receipt.carry_limit,max(now+self.period,ready_at+self.period))

    def effect_between(self, epoch, after, before):
        with self.lock:
            return next((stamp for generation,stamp in reversed(self.effects)
                         if generation==epoch and after<stamp<before),None)

    def cancel(self):
        with self.lock:
            self.cancelled = True

    def during_thinking(self, epoch):
        """Let the existing confirmation expire naturally while a thought is running."""
        with self.lock:
            if self.current is None:
                return
            receipt = self.current[2]
            now = perf_counter()
            if (receipt.epoch!=epoch or not receipt.settled.is_set() or not self.active or
                    not self.active<=self.continuation or now>=max(receipt.carry_until,receipt.steering_until)):
                self.cancelled = True
            elif now<receipt.carry_until and receipt.carry_limit:
                receipt.carry_until = receipt.carry_limit

    def submit(self, action, observation, expires, epoch, *, valid=None, scene_revision=None):
        previous = frozenset()
        adapted, plan = set(),[]
        for motion,keys in action:
            keys = frozenset(keys)
            repeated = self.tap_keys & previous & keys
            adapted.update(repeated)
            plan.append((motion,keys-repeated))
            previous = keys
        receipt = ControlReceipt(observation,epoch,valid=valid,expires=expires,scene_revision=scene_revision,
                                 plan=tuple(plan),adapted_taps=frozenset(adapted))
        with self.lock:
            if self.failure or self.stop.is_set():
                self._finish(receipt, 'interrupted')
            elif epoch != self.epoch or observation <= self.observation:
                self._finish(receipt, 'obsolete')
            elif perf_counter() >= expires:
                self._finish(receipt, 'deadline_missed')
            else:
                if self.pending is not None:
                    self._finish(self.pending[2], 'replaced')
                self.observation = observation
                self.pending = receipt.plan, expires, receipt
        return receipt

    @staticmethod
    def _finish(receipt, state):
        receipt.state = state
        if state!='playing':
            receipt.settled.set()
        receipt.acknowledged.set()

    def _drop(self, state, *, keep_epoch=None, pause=False):
        self.last_movement = None
        if self.pending is not None and self.pending[2].epoch != keep_epoch:
            self._finish(self.pending[2], state)
            self.pending = None
        if self.current is not None:
            self._finish(self.current[2], state)
            self.current = None
        if pause:
            self.actuator.pause_control()
            self.active.clear()
        else:
            self._send(frozenset(), (0, 0, 0))

    def _confirm_movement(self, action, receipt, now):
        previous = self.last_movement
        self.last_movement = None
        if not self.movement_hold or len(action)<2 or receipt.slots!=len(action):
            return
        tail_motion,direction = action[-1]
        prior_motion,prior_direction = action[-2]
        tail_pixels = max(sum(map(abs,tail_motion[:2])),sum(map(abs,prior_motion[:2])))
        if (not direction or direction-self.continuation or direction!=prior_direction or
                tail_pixels>max(self.movement_tail_pixels,self.steering_tail_pixels)):
            return
        if not self.visual_feedback and any(motion[2] or keys-self.continuation for motion,keys in action):
            return
        agrees = previous is not None and previous[0]==receipt.epoch and (previous[1]==direction or
                  self.visual_feedback and (previous[1]<direction or direction<previous[1]))
        interval = receipt.first_slot-previous[2] if agrees else 0.
        repeated = 0.<interval<=2*self.movement_hold
        if not self.visual_feedback:
            self.last_movement = (receipt.epoch,direction,receipt.first_slot)
            if repeated:
                receipt.carry_until = min(receipt.expires,now+min(interval,self.movement_hold))
            return
        motion = self.motion
        unsafe_at = max((row.when for row in receipt.executed if row.keys-self.continuation or row.motion[2] or
                         sum(map(abs,row.motion[:2]))>self.movement_tail_pixels),default=0.)
        if motion is None or now-motion.stamp>.18 or motion.state!='moving' or motion.stamp<receipt.first_slot:
            if (motion is not None and motion.state=='still' and now-motion.stamp<=.18 and
                    motion.stamp-max(self.still_since,receipt.first_slot)>=2*self.period):
                receipt.stop_reason = 'no_visual_motion'
            return
        if unsafe_at and self.previous_motion<=unsafe_at:
            # Small steering can hide locomotion until after the final camera event.
            # Only the already held direction can continue during that observation.
            if (self.steering_tail_pixels and len(action)>=4 and motion.confidence>=.55 and
                    all(not row.motion[2] and not row.keys-self.continuation and
                        sum(map(abs,row.motion[:2]))<=self.steering_tail_pixels for row in receipt.executed)):
                receipt.steering_after = unsafe_at
                observe_for = 2*self.frame_interval+self.frame_delay+self.period
                receipt.steering_until = now+min(self.movement_hold,.25,max(4*self.period,observe_for))
                receipt.steering_interval = interval if repeated else 0.
            return
        self.last_movement = (receipt.epoch,direction,receipt.first_slot)
        if repeated:
            self._confirm_repeated_hold(receipt,now,interval,motion.confidence)
        elif (len(action)>=4 and self.previous_motion>receipt.first_slot and motion.confidence>=.7 and
              not any(tail_motion) and not any(prior_motion)):
            # Fresh motion supports one short continuation as a direction starts.
            # The longer allowance still depends on two matching model plans.
            receipt.carry_until = receipt.carry_limit = now+min(self.movement_hold,.22,len(action)*self.period)

    def _confirm_repeated_hold(self, receipt, now, interval, confidence):
        horizon = self.movement_hold*(.5+.5*confidence)
        if receipt.expected_action_at>now:
            remaining = receipt.expected_action_at-now+self.period
        else:
            remaining = max(self.period,1.15*interval-(len(receipt.plan)-1)*self.period)
        receipt.carry_limit = now+horizon
        receipt.carry_until = now+min(horizon,remaining)

    def _settle_steering(self, receipt, direction, now):
        if not receipt.steering_until:
            return False
        motion = self.motion
        if (now>=receipt.steering_until or motion is None or motion.state!='moving' or now-self.last_motion>.15):
            receipt.steering_until = 0.
            return False
        if self.previous_motion<=receipt.steering_after:
            return True
        receipt.steering_until = 0.
        receipt.steering_confirmed = True
        self.last_movement = (receipt.epoch,direction,receipt.first_slot)
        if receipt.steering_interval:
            self._confirm_repeated_hold(receipt,now,receipt.steering_interval,motion.confidence)
        else:
            # A first confirmed direction gets only a short handoff.
            receipt.carry_until = receipt.carry_limit = now+min(.18,self.movement_hold)
        return False

    def _send(self, keys, motion, receipt=None, slot=None, *, fresh_plan=False):
        dx, dy, wheel = motion
        release, press = self.active-keys, keys-self.active
        if fresh_plan:
            rearm = self.active & keys & self.tap_keys
            release.update(rearm)
            press = press | rearm
        count = 0
        pressed = set()
        accepted_x,accepted_y,accepted_wheel = 0,0,0
        try:
            for key in sorted(release):
                self.actuator.set_control(key, False)
                self.active.discard(key)
                count += 1
            for key in sorted(press):
                self.actuator.set_control(key, True)
                self.active.add(key)
                pressed.add(key)
                count += 1
            if dx or dy:
                count += self.actuator.move_control(dx,dy,0)
                accepted_x,accepted_y = dx,dy
            if wheel:
                count += self.actuator.move_control(0,0,wheel)
                accepted_wheel = wheel
        finally:
            stamp = perf_counter()
            if receipt is not None:
                receipt.executed.append(ExecutedControl(slot,stamp,(accepted_x,accepted_y,accepted_wheel),
                                                        frozenset(self.active),frozenset(pressed)))
                if count:
                    receipt.events += count
                    receipt.first_input = receipt.first_input or stamp
                    receipt.last_input = stamp
        return stamp,count

    def tick(self, tick_index, now):
        with self.lock:
            try:
                self._tick_locked(tick_index,now)
            except InputTransportDisconnected:
                self._drop('input_transport_lost',pause=True)
            except InputRejected:
                self._drop('input_rejected',pause=True)
                self.rejections += 1
                if self.rejections>=3 and self.can_act():
                    raise

    def _tick_locked(self, tick_index, now):
        if not self.can_act() or now-self.latest_frame > self.frame_age:
            self.rejections = 0
            self._drop('focus_or_capture_lost',pause=True)
            return
        if self.cancelled:
            self._drop('cancelled')
            self.cancelled = False
        if self.current is not None and self.current[2].epoch != self.epoch:
            self._drop('task_changed', keep_epoch=self.epoch)
        if self.current is not None and self.current[2].scene_revision not in (None,self.scene_revision):
            self._drop('scene_changed',keep_epoch=self.epoch)
        if self.current is not None and self.current[2].valid is not None and not self.current[2].valid():
            self._drop('obsolete',keep_epoch=self.epoch)
        if self.pending is not None:
            action, expires, receipt = self.pending
            self.pending = None
            if receipt.epoch != self.epoch or now >= expires:
                self._finish(receipt, 'obsolete' if receipt.epoch != self.epoch else 'deadline_missed')
            elif receipt.scene_revision not in (None,self.scene_revision):
                self._finish(receipt,'scene_changed')
            elif receipt.valid is not None and not receipt.valid():
                self._finish(receipt, 'obsolete')
            else:
                if not self.active and any(keys or any(motion) for motion,keys in action):
                    try:
                        self.actuator.prepare_control()
                    except (InputTransportDisconnected,InputRejected) as failure:
                        self._finish(receipt,'input_transport_lost' if isinstance(failure,InputTransportDisconnected)
                                     else 'input_rejected')
                        raise
                    now = perf_counter()
                    if now>=expires or not self.can_act() or (receipt.valid is not None and not receipt.valid()):
                        self._finish(receipt,'deadline_missed' if now>=expires else 'focus_or_capture_lost')
                        return
                if self.current is not None:
                    if self.current[2].slots!=len(self.current[0]):
                        self.last_movement = None
                    self._finish(self.current[2], 'replaced')
                self.current = action, tick_index, receipt
        if self.current is None:
            return
        action, began, receipt = self.current
        elapsed = tick_index-began
        carrying = False
        steering = False
        if elapsed < len(action):
            motion, keys = action[elapsed]
            receipt.dropped_slots = elapsed-receipt.slots
        else:
            if receipt.slots!=len(action):
                self.last_movement = None
            within_grace = elapsed < len(action)+self.grace_slots
            if (self.visual_feedback and receipt.carry_until and
                    (self.motion is None or self.motion.state in ('cut','uncertain') or now-self.last_motion>.15)):
                receipt.carry_until = 0.
                if self.motion is not None and self.motion.state=='still':
                    receipt.stop_reason = 'no_visual_motion'
            steering = bool(action and self._settle_steering(receipt,action[-1][1],now))
            carrying = steering or now<receipt.carry_until
            keys = self.active & self.continuation & action[-1][1] if (within_grace or carrying) and action else frozenset()
            motion = (0, 0, 0)
        stamp,count = self._send(keys,motion,receipt,elapsed,fresh_plan=elapsed==0)
        if keys or any(motion):
            self.effects.append((receipt.epoch,stamp or now))
        if count:
            self.rejections = 0
            self.last_heartbeat = now
        elif self.active and now-self.last_heartbeat>=.15:
            self.actuator.heartbeat_control()
            self.last_heartbeat = now
        if carrying and keys:
            receipt.carried_slots += 1
            receipt.steering_slots += int(steering)
            self.carried.append((receipt.epoch,stamp,keys))
        if elapsed < len(action):
            receipt.slots += 1
            if elapsed==len(action)-1:
                self._confirm_movement(action,receipt,stamp)
        if elapsed >= len(action)-1:
            receipt.settled.set()
        if not receipt.first_slot:
            receipt.first_slot = perf_counter()
            self._finish(receipt, 'playing')
        if (elapsed>=len(action) and not keys) or (elapsed>=len(action)+self.grace_slots and not carrying):
            receipt.dropped_slots = len(action)-receipt.slots
            self._finish(receipt, 'played')
            self.current = None

    def _run(self):
        schedule = perf_counter()
        index, previous = 0, None
        try:
            while not self.stop.is_set():
                sleep(max(0.,schedule+index*self.period-perf_counter()))
                if self.stop.is_set():
                    break
                now = perf_counter()
                if previous is not None:
                    self.tick_intervals.append((now-previous)*1000)
                previous = now
                # Maintain wall-clock alignment. A missed mouse or key edge is never replayed.
                actual = max(index,int((now-schedule)/self.period))
                self.missed_ticks += actual-index
                self.tick(actual,now)
                index = actual+1
        except (OSError, RuntimeError, KeyboardInterrupt) as error:
            self.failure = str(error)
        finally:
            try:
                with self.lock:
                    state = 'interrupted' if self.failure else 'stopped'
                    self._drop(state,pause=True)
            except (OSError, RuntimeError) as error:
                self.failure = self.failure or str(error)
