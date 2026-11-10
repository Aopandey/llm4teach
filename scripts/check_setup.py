"""Phase 0 sanity check: PyTorch sees the GPU, MiniGrid runs, transformers imports."""

import sys


def main() -> int:
    ok = True
    print(f"Python      {sys.version.split()[0]}")

    import torch

    print(f"PyTorch     {torch.__version__} (built for CUDA {torch.version.cuda})")
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        x = torch.randn(1024, 1024, device="cuda")
        _ = (x @ x).sum().item()  # forces a real kernel launch
        print(f"GPU         {name}, {mem_gb:.1f} GB  [matmul OK]")
    else:
        print("GPU         NOT AVAILABLE to PyTorch")
        ok = False

    import gymnasium as gym
    import minigrid  # noqa: F401  (registers MiniGrid envs)

    print(f"gymnasium   {gym.__version__}, minigrid {minigrid.__version__}")
    for env_id in ["MiniGrid-DoorKey-8x8-v0", "MiniGrid-KeyCorridorS3R3-v0"]:
        env = gym.make(env_id, render_mode="rgb_array")
        obs, _ = env.reset(seed=0)
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        frame = env.render()
        print(f"{env_id:30s} obs image {obs['image'].shape}, frame {frame.shape}, mission: {obs['mission']!r}")
        env.close()

    import transformers

    print(f"transformers {transformers.__version__}")

    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
