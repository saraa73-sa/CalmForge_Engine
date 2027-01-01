import random
from dataclasses import dataclass
from typing import List, Tuple
from .constitution import Specs

@dataclass
class SubSceneSpec:
    name: str
    window_min: Tuple[int, int]
    count_range: Tuple[int, int]
    duration_sec: Tuple[int, int]

@dataclass
class ScheduledEvent:
    name: str
    start_sec: float
    duration_sec: float
    path_seed: int

class EventScheduler:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    def generate_schedule(self, specs: List[SubSceneSpec]) -> List[ScheduledEvent]:
        events: List[ScheduledEvent] = []
        night_limit = 3 * Specs.CHAPTER_SEC

        for spec in specs:
            count = self.rng.randint(*spec.count_range)
            start_bound = max(120, spec.window_min[0] * 60)
            end_bound = min(night_limit - 120, spec.window_min[1] * 60)

            attempts = 0
            placed = 0
            while placed < count and attempts < 200:
                attempts += 1
                dur = self.rng.uniform(*spec.duration_sec)
                candidate_start = self.rng.uniform(start_bound, end_bound - dur)
                
                if self._is_valid_slot(candidate_start, dur, events):
                    events.append(ScheduledEvent(
                        name=spec.name,
                        start_sec=candidate_start,
                        duration_sec=dur,
                        path_seed=self.rng.randint(1000, 99999)
                    ))
                    placed += 1

        events.sort(key=lambda e: e.start_sec)
        return events

    def _is_valid_slot(self, start: float, dur: float, existing: List[ScheduledEvent]) -> bool:
        end = start + dur
        for boundary in [Specs.CHAPTER_SEC, 2 * Specs.CHAPTER_SEC, 3 * Specs.CHAPTER_SEC]:
            if abs(start - boundary) < 15 or abs(end - boundary) < 15:
                return False
        for ev in existing:
            ev_end = ev.start_sec + ev.duration_sec
            if not (end + 240 <= ev.start_sec or start >= ev_end + 240):
                return False
        return True
