import numpy as np
import torch

# ===============================
# 工具函数
# ===============================
def compare(a, b, name="output"):
    a = a.reshape(-1)
    b = b.reshape(-1)

    mse = np.mean((a - b) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(a - b))

    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)

    print("\n📊", name)
    print("-" * 40)
    print(f"MSE   : {mse:.6f}")
    print(f"RMSE  : {rmse:.6f}")
    print(f"MAE   : {mae:.6f}")
    print(f"CosSim: {cos:.6f}")


def pad_sequence(seq, target_len):
    B, T, D = seq.shape

    if T < target_len:
        pad = np.zeros((B, target_len - T, D), dtype=seq.dtype)
        seq = np.concatenate([seq, pad], axis=1)
    elif T > target_len:
        raise RuntimeError(f"Sequence too long: {T} > {target_len}")

    return seq


# ===============================
# 核心推理
# ===============================
def run_trt_pipeline(batch, trt_runner):
    print("\n🚀 Running TensorRT pipeline...")

    # ========= 1. IMAGE =========
    image = batch["observation.images.front"][0].cpu().numpy()  # (3,480,640)

    image = np.transpose(image, (1, 2, 0))  # HWC
    import cv2
    image = cv2.resize(image, (512, 512))
    image = np.transpose(image, (2, 0, 1))[None].astype(np.float32)

    image_embeds = trt_runner.run_engine("smolvlm_vision", {
        "image": image
    })["output_embeds"]

    print("image_embeds:", image_embeds.shape)

    # ========= 2. TEXT =========
    tokens = batch["observation.language.tokens"].cpu().numpy()
    attn = batch["observation.language.attention_mask"].cpu().numpy()

    # TRT text engine只支持 step=1
    text_embeds_list = []
    for i in range(tokens.shape[1]):
        tok = tokens[:, i:i+1]

        out = trt_runner.run_engine("smolvlm_text", {
            "tokens": tok.astype(np.int64)
        })["output_embeds"]

        text_embeds_list.append(out)

    text_embeds = np.concatenate(text_embeds_list, axis=1)

    print("text_embeds:", text_embeds.shape)

    # ========= 3. STATE =========
    state = batch["observation.state"].cpu().numpy()

    assert state.shape[-1] == 14, f"State dim error: {state.shape}"

    state_embed = trt_runner.run_engine("state_projector", {
        "state": state.astype(np.float32)
    })["linear"]

    state_embed = state_embed[:, None, :]  # (B,1,960)

    print("state_embed:", state_embed.shape)

    # ========= 4. CONCAT =========
    vlm_input = np.concatenate([
        image_embeds,
        text_embeds,
        state_embed
    ], axis=1)

    B, T, D = vlm_input.shape
    print("vlm_input:", vlm_input.shape)

    # ========= 5. PREFILL =========
    MAX_LEN = 213

    padded = pad_sequence(vlm_input, MAX_LEN)

    attention_mask = np.zeros((1, MAX_LEN, MAX_LEN), dtype=np.bool_)
    attention_mask[:, :T, :T] = True

    position_ids = np.arange(MAX_LEN)[None]

    out = trt_runner.run_engine("smolvlm_expert_prefill", {
        "vlm_embeds": padded.astype(np.float32),
        "attention_mask": attention_mask,
        "position_ids": position_ids.astype(np.int64)
    })

    hidden = out["vlm_output_embeds"][:, :T, :]

    print("hidden:", hidden.shape)

    # ========= 6. ACTION HEAD =========
    TARGET = 50

    hidden = pad_sequence(hidden, TARGET)

    # 960 → 720（模拟你当前做法）
    hidden = hidden[:, :, :720]

    action = trt_runner.run_engine("action_out_projector", {
        "action": hidden.astype(np.float32)
    })["linear"]

    print("TRT action:", action.shape)

    return action[0]


# ===============================
# PyTorch
# ===============================
def run_torch(policy, batch):
    print("\n🔥 Running PyTorch...")

    with torch.no_grad():
        action = policy.select_action(batch)

    action = action.cpu().numpy()
    print("Torch action:", action.shape)

    return action


# ===============================
# 主入口
# ===============================
def run_compare(policy, batch, trt_runner):
    torch_out = run_torch(policy, batch)
    trt_out = run_trt_pipeline(batch, trt_runner)

    # 对齐长度
    T = min(torch_out.shape[0], trt_out.shape[0])

    compare(torch_out[:T], trt_out[:T], "FINAL ACTION")

