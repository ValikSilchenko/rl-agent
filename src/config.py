from pydantic import BaseModel
from typing import Optional, List

class EnvConfig(BaseModel):
    map_size: List[int] = [100, 100]
    max_obstacles: int = 15
    max_dynamic_objects: int = 5
    sensor_range: float = 10.0

class RobotConfig(BaseModel):
    max_linear_velocity: float = 1.0
    max_angular_velocity: float = 1.0
    max_linear_accel: float = 0.5
    max_angular_accel: float = 0.5

class PlannersConfig(BaseModel):
    available: List[str] = ["A*", "D* Lite", "RRT*", "DWA", "TEB"]
    safety_fallback: str = "DWA"

class ModelConfig(BaseModel):
    rssm_hidden: int = 256
    stochastic_size: int = 32
    discrete_categories: int = 32
    rollout_horizon: int = 8
    learning_rate: float = 1e-4

class AgentConfig(BaseModel):
    state_dim: Optional[int] = None   # вычисляется динамически
    action_dim: int = 5
    horizon: int = 5
    discount: float = 0.99
    model: ModelConfig = ModelConfig()
    safety_threshold: float = 0.1

class TrainingConfig(BaseModel):
    total_steps: int = 1_000_000
    buffer_capacity: int = 500_000
    batch_size: int = 64
    collect_steps_per_update: int = 1000
    dreamer_ratio: int = 4

class Config(BaseModel):
    env: EnvConfig = EnvConfig()
    robot: RobotConfig = RobotConfig()
    planners: PlannersConfig = PlannersConfig()
    agent: AgentConfig = AgentConfig()
    training: TrainingConfig = TrainingConfig()
