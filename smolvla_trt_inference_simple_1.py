import os
import json
import numpy as np
import torch
from pathlib import Path

# =========================
# SAFE CONFIG LOADER (FIX)
# =========================
def load_config_safe(model_path):
    config_path = Path(model_path) / "config.json"

    if not config_path.exists():
        raise FileNotFoundError(f"❌ config.json not found: {config_path}")

    with open(config_path, "r") as f:
        cfg = json.load(f)

    # 🔥 FIX: missing model_type
    if "model_type" not in cfg:
        print("⚠️ model_type missing → auto-fix to 'smolvlm'")
        cfg["model_type"] = "smolvlm"

        with open(config_path, "w") as f:
            json.dump(cfg, f, indent=2)

    return cfg


# =========================
# SAFE DATA BATCH BUILDER
# =========================
def build_batch_safe(raw_item, device="cuda"):
    batch = {}

    for k, v in raw_item.items():
        if torch.is_tensor(v):
            v = v.to(device)
        elif isinstance(v, np.ndarray):
            v = torch.from_numpy(v).to(device)

        if torch.is_tensor(v):
            if v.ndim == 3 and "image" in k:
                v = v.unsqueeze(0).float()
            elif v.ndim == 1:
                v = v.unsqueeze(0)

        batch[k] = v

    return batch


# =========================
# CLEAN COMPARISON
# =========================
def run_compare(policy, batch, trt_runner):
    print("\n==============================")
    print("TensorRT vs PyTorch Comparison (FIXED)")
    print("==============================")

    device = next(policy.parameters()).device

    noise = torch.randn(
        1,
        50,
        32,
        device=device
    )

    # -----------------------
    # PyTorch
    # -----------------------
    with torch.inference_mode():
        torch_out = policy.predict_action_chunk(batch, noise=noise)

    torch_out = torch_out.cpu().numpy()

    # -----------------------
    # TensorRT (SAFE INPUT)
    # -----------------------
    image_input = batch["observation.images.camera1"].cpu().numpy()
    text_input = batch.get("tokens", torch.zeros(1, 10)).cpu().numpy()
    state_input = batch.get("observation.state", torch.zeros(1, 32)).cpu().numpy()

    trt_out = trt_runner.trt_infer(image_input, text_input, state_input)

    # -----------------------
    # Align
    # -----------------------
    min_t = min(torch_out.shape[0], trt_out.shape[0])
    min_d = min(torch_out.shape[1], trt_out.shape[1])

    t1 = torch_out[:min_t, :min_d]
    t2 = trt_out[:min_t, :min_d]

    # -----------------------
    # Metrics
    # -----------------------
    diff = np.abs(t1 - t2)

    mse = np.mean(diff ** 2)
    mae = np.mean(diff)
    cos = np.sum(t1 * t2) / (np.linalg.norm(t1) * np.linalg.norm(t2) + 1e-8)

    print("\n📊 RESULTS")
    print("-" * 40)
    print(f"MSE  : {mse:.6f}")
    print(f"MAE  : {mae:.6f}")
    print(f"Cos  : {cos:.6f}")

    return torch_out, trt_out


# =========================
# FIXED MAIN ENTRY POINT
# =========================
def main(args):
    print("🚀 ENTER MAIN FUNCTION")

    print(f"📋 Args: {vars(args)}")
    print(f"\n[MODE] {args.inference_mode}")

    # -------------------------
    # FIX CONFIG ERROR HERE
    # -------------------------
    cfg_dict = load_config_safe(args.model_path)

    # torch / policy import lazy
    from lerobot.configs.policies.smolvla import SmolVLAConfig
    from lerobot.policies.factory import make_policy
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.pipelines import make_pre_post_processors

    config = SmolVLAConfig.from_dict(cfg_dict)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------
    # dataset
    # -------------------------
    ds_meta = LeRobotDatasetMetadata(repo_id="", root=args.dataset_path)

    ds = LeRobotDataset(
        repo_id="",
        root=args.dataset_path,
        episodes=[args.episode_idx],
        video_backend="pyav"
    )

    raw_item = ds[args.frame_idx]

    # -------------------------
    # policy
    # -------------------------
    policy = make_policy(cfg=config, ds_meta=ds_meta).to(device).eval()

    preprocessor, _ = make_pre_post_processors(config, dataset_stats=ds_meta.stats)

    batch = preprocessor(raw_item)
    batch = build_batch_safe(batch, device=device)

    print("✅ Batch ready")

    # -------------------------
    # TRT
    # -------------------------
    from your_trt_pipeline import SmolVLAInferencePipeline  # keep your class

    trt_runner = SmolVLAInferencePipeline(args.engine_dir)

    # -------------------------
    # RUN
    # -------------------------
    torch_out, trt_out = run_compare(policy, batch, trt_runner)

    print("\n✅ DONE")


# =========================
# CLI
# =========================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--engine-dir", type=str, required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--dataset-path", type=str, required=True)

    parser.add_argument("--inference-mode", type=str, default="compare")
    parser.add_argument("--episode-idx", type=int, default=0)
    parser.add_argument("--frame-idx", type=int, default=0)

    args = parser.parse_args()

    main(args)