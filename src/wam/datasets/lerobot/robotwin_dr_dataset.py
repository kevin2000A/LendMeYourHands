"""RoboTwin 2.0 clean demonstrations with clean-to-random domain randomization drawn per training sample.

Training reads the clean demonstrations of every task and randomizes each sample with probability `p`, so the
policy is trained on clean data and evaluated in the randomized scenes of the benchmark. The randomization and
the keyword it takes are described in `wam.datasets.lerobot.online_domain_randomization`.
"""
from wam.datasets.lerobot.online_domain_randomization import OnlineDomainRandomization
from wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset


class RobotwinDrDataset(OnlineDomainRandomization, RobotVideoDataset):
    pass
