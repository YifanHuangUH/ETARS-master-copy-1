# pipeline_inference.py
"""
流水线推理 - 预生成动作块，实现准实时响应
"""

import torch
import threading
import queue
import time
import numpy as np
from typing import Optional
from transformers import AutoTokenizer
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from src.utils.deterministrc import set_deterministic
import torchvision.transforms as transforms


class PipelineSmolVLA:
    """
    流水线推理引擎
    
    原理：
    - 预先生成后续动作块，缓存到队列
    - 执行时直接从缓存取，无需等待
    - 缓存低于阈值时触发后台生成
    """
    
    def __init__(
        self,
        model_path: str,
        cache_size: int = 3,
        num_inference_steps: int = 1
    ):
        print("初始化流水线推理引擎...")
        
        # 加载模型
        self.model = SmolVLAPolicy.from_pretrained(model_path)
        self.model.eval().cuda()
        
        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
            trust_remote_code=True
        )
        
        # 预处理
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])
        
        self.num_inference_steps = num_inference_steps
        self.cache_size = cache_size
        
        # 动作缓存
        self.action_cache = queue.Queue(maxsize=cache_size)
        
        # 推理线程
        self.running = True
        self.inference_thread = threading.Thread(target=self._generate_loop, daemon=True)
        
        # 状态
        self.current_obs = None
        self.obs_lock = threading.Lock()
        
        self._warmup()
        self.inference_thread.start()
        
        print(f"流水线引擎已启动 (缓存大小={cache_size})")
    
    def _process_image(self, img):
        if isinstance(img, torch.Tensor):
            img = img.cpu().numpy()
        if img.ndim == 3 and img.shape[0] == 3:
            img = img.transpose(1, 2, 0)
        if img.max() <= 1.0:
            img = (img * 255).astype('uint8')
        return self.transform(img).unsqueeze(0).cuda()
    
    def _process_state(self, state):
        if isinstance(state, torch.Tensor):
            state = state.float()
        else:
            state = torch.from_numpy(state).float()
        if state.dim() == 1:
            state = state.unsqueeze(0)
        return state.cuda()
    
    def _build_batch(self, front, left, right, state, task):
        tokens = self.tokenizer(
            task,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=48
        )
        
        return {
            'observation.images.front': front,
            'observation.images.left': left,
            'observation.images.right': right,
            'observation.state': state,
            'observation.language.tokens': tokens['input_ids'].cuda(),
            'observation.language.attention_mask': tokens['attention_mask'].bool().cuda(),
            'action': torch.zeros(1, 7).cuda(),
        }
    
    def _generate_loop(self):
        """后台生成线程"""
        while self.running:
            # 获取当前观测
            with self.obs_lock:
                if self.current_obs is None:
                    time.sleep(0.01)
                    continue
                obs = self.current_obs
            
            # 生成动作块
            try:
                batch = self._build_batch(
                    obs['front'], obs['left'], obs['right'],
                    obs['state'], obs['task']
                )
                
                with torch.no_grad():
                    actions = self.model.predict_action_chunk(
                        batch,
                        num_inference_steps=self.num_inference_steps
                    )
                
                # 将动作块拆分成单步
                action_steps = actions[0].cpu().numpy()  # (50, 6)
                for step in action_steps:
                    if self.action_cache.full():
                        break
                    self.action_cache.put(step)
                    
            except Exception as e:
                print(f"生成错误: {e}")
    
    def _warmup(self):
        """预热"""
        dummy_front = torch.randn(1, 3, 256, 256).cuda()
        dummy_left = torch.randn(1, 3, 256, 256).cuda()
        dummy_right = torch.randn(1, 3, 256, 256).cuda()
        dummy_state = torch.randn(1, 14).cuda()
        
        batch = self._build_batch(dummy_front, dummy_left, dummy_right, dummy_state, "warmup")
        with torch.no_grad():
            _ = self.model.predict_action_chunk(batch, num_inference_steps=1)
        torch.cuda.synchronize()
    
    def update_observation(self, front, left, right, state, task: str):
        """更新当前观测"""
        with self.obs_lock:
            self.current_obs = {
                'front': self._process_image(front),
                'left': self._process_image(left),
                'right': self._process_image(right),
                'state': self._process_state(state),
                'task': task,
            }
    
    def get_action(self, timeout: float = 0.01) -> Optional[np.ndarray]:
        """获取下一步动作"""
        try:
            return self.action_cache.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def shutdown(self):
        """关闭引擎"""
        self.running = False
        print("引擎已关闭")

set_deterministic(0)

def main():
    MODEL_PATH = "/home/wwh/work/hyf/ETARS-master/smolvla_base"
    DATA_PATH = "/home/wwh/work/hyf/pick_up_long"
    
    print("=" * 60)
    print("流水线推理演示")
    print("=" * 60)
    
    # 初始化引擎
    engine = PipelineSmolVLA(
        model_path=MODEL_PATH,
        cache_size=50,  # 缓存 50 步动作
        num_inference_steps=1
    )
    
    # 加载数据
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset(
        repo_id=DATA_PATH,
        root=DATA_PATH,
        episodes=[0],
        video_backend="pyav"
    )
    sample = dataset[0]
    task = sample['task']
    
    print(f"任务: {task}")
    print("\n预生成动作块...")
    
    # 更新观测并等待缓存填满
    engine.update_observation(
        front=sample['observation.images.front'],
        left=sample['observation.images.left'],
        right=sample['observation.images.right'],
        state=sample['observation.state'],
        task=task
    )
    
    # 等待缓存填满
    time.sleep(5)
    
    # 模拟执行
    print("\n开始执行动作...")
    print("=" * 60)
    
    start_time = time.time()
    steps_taken = 0
    
    for i in range(60):  # 执行 60 步
        action = engine.get_action(timeout=0.01)
        
        if action is not None:
            steps_taken += 1
            elapsed = time.time() - start_time
            print(f"步 {i+1}: 动作前3维={action[:3]}, 时间={elapsed:.2f}s")
        else:
            print(f"步 {i+1}: 无动作（缓存空）")
        
        # 模拟执行时间
        time.sleep(0.02)  # 50Hz 控制频率
    
    print(f"\n共执行 {steps_taken} 步动作")
    
    engine.shutdown()
    print("=" * 60)


if __name__ == "__main__":
    from typing import Optional
    import numpy as np
    main()
