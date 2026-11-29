"""Load the team's ACT variant, then run LeRobot's audited training CLI."""

from policy.backends import configuration_goal_act as _register_goal_act
from lerobot.scripts.lerobot_train import main

if __name__ == '__main__':
    main()
