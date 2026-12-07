"""Train on ScrapBench with Halo's environmental GRPO: registers `environment_type: scrapbench`, then runs Halo's own
training script on the config given."""

from halo.entrypoints.script import with_distributed_teardown
from scrapbench.environment import register_scrapbench
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    register_scrapbench()
    with_distributed_teardown(main)()
