import numpy as np

class EpsilonGreedyBandit:
    def __init__(self, actions, epsilon=0.1):
        self.actions = actions
        self.epsilon = epsilon

        self.q_values = {a: 0.0 for a in actions}
        self.counts = {a: 0 for a in actions}

    def select_action(self):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.actions)
        
        return max(self.actions, key=lambda a: self.q_values[a])
    
    def update(self, action, reward):
        self.counts[action] += 1
        n = self.counts[action]

        old_q = self.q_values[action]
        self.q_values[action] += (reward - old_q) / n

class ContextualBandit:
    def __init__(self, actions, epsilon=0.1):
        self.actions = actions
        self.epsilon = epsilon

        self.q_values = {}
        self.counts = {}

    def _init_context(self, context):
        if context not in self.q_values:
            self.q_values[context] = {a: 0.0 for a in self.actions}
            self.counts[context] = {a: 0 for a in self.actions}
    
    def select_action(self, context):
        self._init_context(context)

        if np.random.rand() < self.epsilon:
            return np.random.choice(self.actions)
        
        return max(self.actions, key=lambda a: self.q_values[context][a])
    
    def update(self, context, action, reward):
        self._init_context(context)

        self.counts[context][action] += 1
        n = self.counts[context][action]

        old_q = self.q_values[context][action]
        self.q_values[context][action] += (reward - old_q) / n