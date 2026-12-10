import gymnasium as gym
from gymnasium import spaces
import numpy as np

class ScorpionEnv(gym.Env):
    """
    Entorno Gymnasium para El Escorpión Luchador (Péndulo doble).
    Física cinemática continua con 2 grados de libertad (Hombro, Codo).
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self):
        super(ScorpionEnv, self).__init__()
        
        # Parámetros del brazo articulado
        self.L1 = 15.0
        self.L2 = 10.0
        self.dt = 0.05
        self.max_steps = 200
        self.current_step = 0
        
        # Estado interno
        self.theta1 = 0.0
        self.theta2 = 0.0
        self.omega1 = 0.0
        self.omega2 = 0.0
        self.target_x = 0.0
        self.target_y = 0.0
        self.prev_distancia = 0.0

        # Espacio de Acciones: torques limitados entre [-1.0, 1.0] (Hombro, Codo)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Espacio de Estados: Todos los valores normalizados en [-1.0, 1.0]
        high = np.ones(13, dtype=np.float32)
        low = -np.ones(13, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def _get_obs(self):
        # Calculamos la cinemática directa para saber dónde está la punta
        ang_tip = self.theta1 + self.theta2
        x_codo = self.L1 * np.cos(self.theta1)
        y_codo = self.L1 * np.sin(self.theta1)
        x_tip = x_codo + self.L2 * np.cos(ang_tip)
        y_tip = y_codo + self.L2 * np.sin(ang_tip)
        
        # Vectores direccionales hacia el objetivo (Spatial Awareness)
        dx = self.target_x - x_tip
        dy = self.target_y - y_tip
        dist = np.sqrt(dx**2 + dy**2)
        
        return np.array([
            np.sin(self.theta1),
            np.cos(self.theta1),
            np.sin(self.theta2),
            np.cos(self.theta2),
            np.sin(ang_tip),
            np.cos(ang_tip),
            self.omega1,             # En [-1, 1] (máximo físico ~0.833)
            self.omega2,             # En [-1, 1] (máximo físico ~0.833)
            self.target_x / 25.0,    # Normalizado a [-1, 1]
            self.target_y / 25.0,    # Normalizado a [-1, 1]
            np.clip(dx / 25.0, -1.0, 1.0),
            np.clip(dy / 25.0, -1.0, 1.0),
            np.clip(dist / 25.0, 0.0, 1.0)
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        
        # Inicializar el escorpión apuntando hacia arriba
        self.theta1 = self.np_random.uniform(np.pi/4, 3*np.pi/4)
        self.theta2 = self.np_random.uniform(-np.pi/4, np.pi/4)
        self.omega1 = 0.0
        self.omega2 = 0.0
        
        # Generar objetivo aleatorio
        radio = self.np_random.uniform(10.0, 23.0)
        angulo = self.np_random.uniform(0.0, np.pi)
        self.target_x = radio * np.cos(angulo)
        self.target_y = radio * np.sin(angulo)
        
        x_codo = self.L1 * np.cos(self.theta1)
        y_codo = self.L1 * np.sin(self.theta1)
        x_tip = x_codo + self.L2 * np.cos(self.theta1 + self.theta2)
        y_tip = y_codo + self.L2 * np.sin(self.theta1 + self.theta2)
        dist_codo = np.sqrt((x_codo - self.target_x)**2 + (y_codo - self.target_y)**2)
        self.prev_distancia = float(np.sqrt((x_tip - self.target_x)**2 + (y_tip - self.target_y)**2))
        info = {
            "x_codo": x_codo,
            "y_codo": y_codo,
            "x_tip": x_tip,
            "y_tip": y_tip,
            "dist_codo": dist_codo,
            "distance": self.prev_distancia
        }
        return self._get_obs(), info

    def step(self, action):
        self.current_step += 1
        action = np.clip(action, -1.0, 1.0)
        torque1, torque2 = float(action[0]), float(action[1])
        
        # Fisica balanceada: friccion moderada + motores controlables.
        # Vel max estacionaria ~0.833 rad/s (0.0417 rad/step con dt=0.05).
        friccion = 0.3
        self.omega1 = self.omega1 * (1.0 - friccion) + torque1 * 0.25
        self.omega2 = self.omega2 * (1.0 - friccion) + torque2 * 0.25
        
        self.omega1 = float(np.clip(self.omega1, -1.0, 1.0))
        self.omega2 = float(np.clip(self.omega2, -1.0, 1.0))
        
        self.theta1 += self.omega1 * self.dt
        self.theta2 += self.omega2 * self.dt
        
        # --- LÍMITES FÍSICOS (Joint Limits) ---
        # El brazo largo nunca pasa la línea horizontal del piso (mantiene al menos 0.08 rad sobre el piso)
        self.theta1 = float(np.clip(self.theta1, 0.08, np.pi - 0.08))
        self.theta2 = float(np.clip(self.theta2, -2.8, 2.8))
        
        # Eliminar energía cinética si chocan contra el límite físico
        if self.theta1 <= 0.08 or self.theta1 >= np.pi - 0.08:
            self.omega1 = 0.0
        if self.theta2 <= -2.8 or self.theta2 >= 2.8:
            self.omega2 = 0.0
        
        x_codo = self.L1 * np.cos(self.theta1)
        y_codo = self.L1 * np.sin(self.theta1)
        x_tip = x_codo + self.L2 * np.cos(self.theta1 + self.theta2)
        y_tip = y_codo + self.L2 * np.sin(self.theta1 + self.theta2)
        
        distancia = float(np.sqrt((x_tip - self.target_x)**2 + (y_tip - self.target_y)**2))
        dist_codo = float(np.sqrt((x_codo - self.target_x)**2 + (y_codo - self.target_y)**2))

        # --- RECOMPENSAS LIMPIAS Y SIMÉTRICAS (sin reward hacking) ---
        # Regla 1: Costo negativo por distancia + costo temporal para incentivar rapidez
        reward = -(distancia / 25.0) - 0.05

        # Regla 2: Progreso hacia la diana (shaping potencial acotado)
        reward += (self.prev_distancia - distancia) * 1.0

        # Regla 3: Penalización de energía ligera (suaviza torques)
        reward -= 0.005 * (torque1**2 + torque2**2)

        # Regla 4: Penalización simétrica suave si la punta baja del piso (y < 0)
        if y_tip < 0.0:
            reward -= 0.1 * abs(y_tip)

        self.prev_distancia = distancia

        # Victoria: llegar a distancia < 2.5 (radio de impacto de la diana)
        terminated = False
        if distancia < 2.5:
            reward += 50.0
            terminated = True
            
        truncated = self.current_step >= self.max_steps
        
        info = {
            "x_codo": x_codo,
            "y_codo": y_codo,
            "x_tip": x_tip,
            "y_tip": y_tip,
            "dist_codo": dist_codo,
            "distance": distancia
        }
        
        return self._get_obs(), float(reward), terminated, truncated, info
