"""Keep the goal-grounded fixture policy and use the tested tray executors."""
from bolt_transport.entrypoint import TrayExecutors
from fastener_goals.policy import FastenerPolicy


class CombinedPolicy(FastenerPolicy):
    def load(self):
        super().load()
        self.baseline.executor = TrayExecutors(self.baseline.executor)
