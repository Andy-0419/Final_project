import numpy as np

class UserSimulator:
    def __init__(self):
        self.reset()

    def reset(self):
        self.emotion = np.random.choice(["sadness", "anxiety", "neutral", "positive"])
        self.intensity = np.random.choice(["low", "high"])
        self.engagement = np.random.choice(["low", "high"])

        self.trust = 0.5                                       #  0 < < 1

        self.mood_score = self._emotion_to_score(self.emotion, self.intensity)
        self.prev_mood_score = self.mood_score
        self.prev_engagement_value = self._engagement_value()

    def _emotion_to_score(self, emotion, intensity):
        if emotion == "sadness":
            return -0.7 if intensity == "high" else -0.4
        elif emotion == "anxiety":
            return -0.6 if intensity == "high" else -0.3
        elif emotion == "neutral":
            return 0.0
        elif emotion == "positive":
            return 0.5 if intensity == "low" else 0.8
        return 0.0
    
    def _engagement_value(self):
        return 1.0 if self.engagement == "high" else 0.0
    
    def _update_discrete_state(self):

        if self.emotion in ["sadness", "anxiety"]:

            if self.mood_score < -0.45:
                self.intensity = "high"
            elif self.mood_score < -0.1:
                self.intensity = "low"
            else:
                self.emotion = "neutral"
                self.intensity = "low"
        
        elif self.emotion == "neutral":

            if self.mood_score < -0.1:
                self.emotion = np.random.choice(["sadness", "anxiety"])     # 감정 분류가 적어 어거지로 맞춘 상태
                self.intensity = "low"
            
            elif self.mood_score > 0.35:
                self.emotion = "positive"
                self.intensity = "low"
        
        elif self.emotion == "positive":

            if self.mood_score > 0.7:
                self.intensity = "high"
            
            elif self.mood_score < 0.35:
                self.emotion = "neutral"
                self.intensity = "low"
        
        score = self.trust + 0.3 * self.mood_score
        prob = 1 / (1 + np.exp(-5 * (score - 0.55)))
        self.engagement = "high" if np.random.rand() < prob else "low"   # 참여도를 신뢰도와 기분에 따른 점수에 기반한 확률로 계산
    
    def step(self, action):
        self.prev_mood_score = self.mood_score
        self.prev_engagement_value = self._engagement_value()

        if self.emotion in ["sadness", "anxiety"]:
            decay = 0.995
        elif self.emotion == "neutral":
            decay = 0.99
        else:
            decay = 0.98
        
        baseline = 0.0

        self.mood_score = self.mood_score * decay + (1 - decay) * baseline    # 감정의 평균 회귀. 상태에 따라 회귀 속도 차이 존재.
        

        if action == "empathy":
            if self.emotion in ["sadness", "anxiety"]:
                self.mood_score += 0.14
                self.trust += 0.10
            else:
                self.mood_score += 0.03
                self.trust += 0.05
        
        elif action == "ask_open":
            self.mood_score += 0.05
            self.trust += 0.04
        
        elif action == "validate":
            if self.emotion in ["sadness", "anxiety"]:
                self.mood_score += 0.12
                self.trust += 0.08
            else:
                self.mood_score += 0.04
                self.trust += 0.03
        
        elif action == "deep_listen":
            if self.engagement == "low":
                self.trust += 0.12
                self.mood_score += 0.06
            else:
                self.trust += 0.08
                self.mood_score += 0.05
        
        elif action == "reframe":
            if self.trust > 0.45 and self.emotion != "anxiety":
                self.mood_score += 0.13
            else:
                self.mood_score -= 0.06
        
        elif action == "light_joke":
            if self.mood_score > 0.15 and self.trust > 0.45:
                self.mood_score += 0.18
            else:
                self.mood_score -= 0.12
            

        self.mood_score = np.clip(self.mood_score, -1.0, 1.0)
        self.trust = np.clip(self.trust, 0.0, 1.0)

        self._update_discrete_state()

        smile_prob = 1 / (1 + np.exp(-3 * self.mood_score))
        engagement_now = self._engagement_value()

        mood_delta = self.mood_score - self.prev_mood_score
        engagement_delta = engagement_now - self.prev_engagement_value

        
        
        reward = (
            2.0 * mood_delta 
            + 0.5 * engagement_delta 
            + 0.5 * max(0.0, smile_prob - 0.3)
        )

        if self.prev_engagement_value == 1.0 and engagement_now == 1.0:             # 참여도 유지
            reward += 0.1
        
        if engagement_delta > 0:                                                    # 참여도 상승
            reward += 0.3
        
        if self.prev_mood_score < -0.4 and engagement_now == 1.0 and self.prev_engagement_value == 1.0:                   # 부정적 감정 상태에서 참여도 유지  / 1 번 정책과 겹치기에 추가 고민 필요
            reward += 0.2

        return reward, smile_prob
    
    def get_context(self):
        return f"{self.emotion}_{self.intensity}_{self.engagement}"
    
    