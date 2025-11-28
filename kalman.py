import numpy as np

class KalmanFilter:
    def __init__(self):
        pass

    def set_covariances(self, Q, R):
        self.Q = Q
        self.R = R
        pass

    def set_state_model(self, A, B, C, D):
        self.A = A
        self.B = B
        self.C = C
        self.D = D
        pass
    
    def predict(self, x_post, P_post, u):

        x_pri = self.A @ x_post + self.B @ u

        P_pri = self.A @ P_post @ self.A.T + self.Q

        return x_pri, P_pri
    
    def update (self, x_Pri, P_pri , y, u):

        e = y - (self.C @ x_Pri + self.D @ u)
        S = self.C @ P_pri @ self.C.T + self.R
        K = P_pri @ self.C.T @ np.linalg.inv(S)
        x_post = x_Pri +K @ e
        #formuła Josepha w celu poprawy stabilności numerycznej (macierz K musi być dodatniookreślona)
        P_post = (np.eye(P_pri.shape[0]) - K @ self.C) @ P_pri @ (np.eye(P_pri.shape[0])-K @ self.C).T +K @ self.R @ K.T
        #wymuszenie symetrii macierzy
        P_post = 0.5 * (P_post + P_post.T)
        
        return x_post, P_post

