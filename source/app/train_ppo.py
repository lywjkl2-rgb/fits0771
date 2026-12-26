import os
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from fits_env import FightsInTightSpacesEnv

MODEL_PATH = "fits_ppo_model"
TOTAL_STEPS = 20000
CHUNK_STEPS = 256

def train_on_partial_rollout(model, min_steps=32):
    """중단 시점까지 모은 경험(256스텝 미만)도 버리지 않고 한 번 학습한다."""
    old = model.rollout_buffer
    n = old.pos
    if old.full or n < min_steps:
        return 0
    buf = RolloutBuffer(n, model.observation_space, model.action_space, device=model.device,
                        gae_lambda=model.gae_lambda, gamma=model.gamma, n_envs=model.n_envs)
    for name in ("observations", "actions", "rewards", "episode_starts", "values", "log_probs"):
        setattr(buf, name, getattr(old, name)[:n].copy())
    buf.pos, buf.full = n, True
    last_obs, _ = model.policy.obs_to_tensor(model._last_obs)
    last_values = model.policy.predict_values(last_obs).detach()
    buf.compute_returns_and_advantage(last_values=last_values, dones=model._last_episode_starts)
    model.rollout_buffer = buf
    try:
        model.train()
    finally:
        model.rollout_buffer = old
    old.reset()
    return n

def main():
    print("======================================================")
    print(" Fights in Tight Spaces - PPO 강화학습 v0.8.5")
    print(" - 시작 시 자동 풀피 회복 (auto_heal=True)")
    print(" - Colab v2 fits_ppo_model.zip 100% 호환!")
    print(" - 256스텝마다 및 Ctrl+C 중단 시 자동 저장")
    print("======================================================", flush=True)

    env = FightsInTightSpacesEnv(time_scale=5.0, step_wait=0.45, auto_heal=True, verbose=True)

    if os.path.exists(MODEL_PATH + ".zip"):
        print(f"기존 모델({MODEL_PATH}.zip)을 불러와서 이어서 학습합니다...", flush=True)
        # 저장된 모델의 n_steps(2048)를 그대로 쓰면 2048스텝을 다 모아야 학습/저장되고,
        # 그 전에 중단하면 모은 경험이 버려지므로 CHUNK_STEPS로 맞춘다.
        model = PPO.load(MODEL_PATH, env=env, n_steps=CHUNK_STEPS)
    else:
        print("새 PPO 모델을 생성합니다...", flush=True)
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            n_steps=128,
            batch_size=32,
            learning_rate=3e-4,
            gamma=0.99
        )

    done_steps = 0
    try:
        while done_steps < TOTAL_STEPS:
            model.learn(total_timesteps=CHUNK_STEPS, reset_num_timesteps=False)
            done_steps += CHUNK_STEPS
            model.save(MODEL_PATH)
            print(f"\n>>> [자동 저장 완료] 누적 {done_steps}/{TOTAL_STEPS} 스텝 ({MODEL_PATH}.zip)\n", flush=True)
    except KeyboardInterrupt:
        print("\n사용자가 학습을 중단했습니다. 현재 모델을 저장합니다...", flush=True)
        trained = train_on_partial_rollout(model)
        if trained:
            print(f"중단 전까지 모은 {trained}스텝도 학습에 반영했습니다.", flush=True)
    finally:
        model.save(MODEL_PATH)
        print(f"모델 저장 완료: {MODEL_PATH}.zip", flush=True)

if __name__ == "__main__":
    main()
