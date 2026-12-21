import random
import numpy as np


def actor_frame(height):
    """VAD centered FLU box -> HUGSIM bottom-origin, negative Y upward."""
    return np.array([[1, 0, 0, 0], [0, 0, -1, -height / 2],
                     [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


class Cycle:
    """Match the host draw if unused. Repeated draws select another unused VAD view."""
    def __init__(self, ids):
        self.ids = list(ids)
        self.remaining = []

    def take(self, preferred):
        if preferred not in self.ids:
            raise ValueError('Non-training camera')
        if not self.remaining:
            self.remaining = self.ids.copy()
        i = preferred if preferred in self.remaining else random.choice(self.remaining)
        self.remaining.remove(i)
        return i
