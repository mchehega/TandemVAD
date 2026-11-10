from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results19"
INTERVAL = 10


class Policy:
    def __init__(self, threshold, interval=INTERVAL, strategy="hold"):
        self.threshold = threshold
        self.interval = interval
        self.strategy = strategy
        self.next_query = 0
        self.expires = 0
        self.last_answer = -1

    def request(self, index, score):
        if index < self.next_query or (
            self.strategy != "uniform" and score <= self.threshold
        ):
            return False
        self.next_query = index + self.interval
        return True

    def receive(self, index, positive):
        self.last_answer = index
        self.expires = index + self.interval if positive else index

    def alarm(self, index, score):
        if index >= self.expires:
            return False
        if self.strategy == "gate":
            return score > self.threshold
        return True


def replay(scores, positive, threshold, interval, strategy, delay):
    state = Policy(threshold, interval, strategy)
    predictions = np.zeros((2, len(scores)), bool)
    for index, score in enumerate(scores):
        predictions[1, index] = state.request(index, score)
        if index >= delay and predictions[1, index - delay]:
            state.receive(index, positive[index - delay])
        predictions[0, index] = state.alarm(index, score)
    return predictions
