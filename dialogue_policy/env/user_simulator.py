import numpy as np

class UserSimulator:
    def __init__(self):
        self.reset()

    def reset(self):
        self.mood = np.random.uniform(-0.5, 0.5)               # -1 < < 1
        self.trust = 0.5                                       #  0 < < 1
    
    def step(self, action):
        self.mood *= 0.95

        if action == "empathy":
            self.mood += 0.1
            self.trust += 0.1
        
        elif action == "question":
            self.mood += 0.05
        
        elif action == "joke":
            if self.mood > 0.3:
                self.mood += 0.2
            else:
                self.mood -= 0.2
        
        elif action == "story":
            self.mood += 0.08

        self.mood = np.clip(self.mood, -1, 1)
        self.trust = np.clip(self.trust, 0, 1)

        smile_prob = 1 / (1 + np.exp(-3 * self.mood))

        if smile_prob > 0.8:
            reward = 1
        elif smile_prob < 0.3:
            reward = -1
        else:
            reward = 0

        return reward, smile_prob
    
    def get_context(self):
        if self.mood < -0.2:
            return "negative"
        elif self.mood > 0.2:
            return "positive"
        else:
            return "neutral"