import os
import torch
from typing import Callable
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from scorpion_env import ScorpionEnv

def linear_schedule(initial_value: float, final_value: float = 5e-5) -> Callable[[float], float]:
    """Decaimiento lineal de la tasa de aprendizaje para ajuste fino al final."""
    def func(progress_remaining: float) -> float:
        return progress_remaining * (initial_value - final_value) + final_value
    return func

def main():
    # 1. Validar hardware (para MlpPolicy pequeña, CPU suele ser más rápida que GPU en SB3)
    device = "cpu"
    print(f"Dispositivo de entrenamiento seleccionado: {device.upper()}")

    models_dir = "models"
    logs_dir = "logs"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    # 2. Entornos paralelos (8 escorpiones en simultáneo para acelerar 5x)
    num_cpu = 8
    print(f"Instanciando {num_cpu} entornos vectorizados en paralelo...")
    env = make_vec_env(ScorpionEnv, n_envs=num_cpu)
    
    # Entorno separado para evaluar el rendimiento real
    eval_env = make_vec_env(ScorpionEnv, n_envs=1)

    # 3. Callbacks para guardar el mejor modelo y respaldos periódicos
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=models_dir,
        log_path=logs_dir,
        eval_freq=max(20000 // num_cpu, 1),
        n_eval_episodes=50,
        deterministic=True,
        render=False
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(100000 // num_cpu, 1),
        save_path=models_dir,
        name_prefix="scorpion_checkpoint"
    )

    # 4. Configuración PPO estable para control continuo (rollouts cortos = más actualizaciones)
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=linear_schedule(3e-4, 3e-5),
        n_steps=256,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        device=device,
        verbose=1,
        policy_kwargs=dict(
            net_arch=dict(pi=[128, 128], vf=[128, 128]),
            log_std_init=-1.0
        )
    )

    total_timesteps = 600000
    print(f"\nIniciando entrenamiento por {total_timesteps:,} pasos...")
    print("Guardará automáticamente el mejor modelo en 'models/best_model.zip'.\n")
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback]
    )

    # Guardar modelo final también como scorpion_ppo_model.zip para compatibilidad directa
    final_path = os.path.join(models_dir, "scorpion_ppo_model")
    model.save(final_path)
    print(f"\nEntrenamiento finalizado. Modelo guardado en {final_path}.zip")

    env.close()
    eval_env.close()

if __name__ == "__main__":
    main()
