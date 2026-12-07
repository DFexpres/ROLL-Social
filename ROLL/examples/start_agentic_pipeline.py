import argparse
from typing import Union

from dacite import from_dict
from hydra import compose, initialize
from omegaconf import OmegaConf

from roll.distributed.scheduler.initialize import init
from roll.pipeline.agentic.agentic_config import AgenticConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", help="The path of the main configuration file", default="config")
    parser.add_argument(
        "--config_name", help="The name of the main configuration file (without extension).", default="sppo_config"
    )
    parser.add_argument("--resume_from_checkpoint", default=False)
    parser.add_argument("--max_steps", type=int, default=1<<6)
    parser.add_argument("--save_steps", type=int, default=1<<4)
    args = parser.parse_args()

    initialize(config_path=args.config_path, job_name="app")
    cfg = compose(config_name=args.config_name)
    cfg['resume_from_checkpoint'] = args.resume_from_checkpoint
    cfg['max_steps'] = args.max_steps
    cfg['save_steps'] = args.save_steps

    print(OmegaConf.to_yaml(cfg, resolve=True))

    ppo_config = from_dict(data_class=AgenticConfig, data=OmegaConf.to_container(cfg, resolve=True))

    init()
    from roll.pipeline.agentic.agentic_pipeline import AgenticPipeline

    pipeline = AgenticPipeline(pipeline_config=ppo_config)

    pipeline.run()


if __name__ == "__main__":
    main()
