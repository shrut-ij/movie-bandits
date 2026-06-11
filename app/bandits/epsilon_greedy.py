import numpy as np
import joblib
from collections import defaultdict



    
class EpsilonGreedy:
    """
    Classic epsilon-greedy with decaying exploration.
    epsilon decays from 1.0 to min_eps over time.
    """

    def __init__(self, context_dim: int = None, epsilon: float = 0.2,
                 min_eps: float = 0.05, decay: float = 0.9995):
        self.epsilon   = epsilon
        self.min_eps   = min_eps
        self.decay     = decay
        self.counts    = defaultdict(int)
        self.values    = defaultdict(float)
        self.t         = 0
        self.name      = "Epsilon-Greedy"

    def select_arm(self, arm_contexts: dict) -> int:
        self.t += 1
        self.epsilon = max(self.min_eps, self.epsilon * self.decay)

        if np.random.random() < self.epsilon:
            chosen = np.random.choice(list(arm_contexts.keys()))
        else:
            known = {k: self.values[k] for k in arm_contexts if self.counts[k] > 0}
            if not known:
                chosen = np.random.choice(list(arm_contexts.keys()))
            else:
                chosen = max(known, key=known.get)

        scores = {k: self.values[k] for k in arm_contexts}
        return chosen, scores

    def update(self, arm_id: int, context: np.ndarray, reward: float):
        self.counts[arm_id] += 1
        n = self.counts[arm_id]
        self.values[arm_id] += (reward - self.values[arm_id]) / n