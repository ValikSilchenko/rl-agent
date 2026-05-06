import yaml

from src.config import Config
from src.environment.env import NavigationEnv
from src.agent.dreamer_trainer import DreamerTrainer

def main():
    with open('config/default.yaml', 'r') as f:
        data = yaml.safe_load(f)

    config = Config(**data)
    env = NavigationEnv(config)
    trainer = DreamerTrainer(env, config)
    trainer.train(num_steps=config.training.total_steps)

if __name__ == '__main__':
    main()
