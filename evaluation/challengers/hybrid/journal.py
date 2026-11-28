"""Write viewer-compatible native policy observations/actions at their actual cadence."""
import json
from time import perf_counter


class NativeJournal:
    def __init__(self, stream, policy, task_id, seed):
        self.stream = stream
        self.policy = policy
        self.pending = None
        self.write({"type": "episode_start", "task_id": task_id, "seed": seed,
                    "camera_configuration": "three_view", "protocol": "native_in_process"})

    def write(self, record):
        self.stream.write(json.dumps(record, separators=(",", ":")) + "\n")

    def flush_action(self, next_step):
        if self.pending is not None:
            self.pending["applied"] = next_step - self.pending["step"]
            self.write(self.pending)

    def act(self, packet):
        step = packet["step"]
        self.flush_action(step)
        # Goal images stay fixed. The viewer needs them once. Current JPEGs
        # and proprio remain at the native policy decision cadence.
        observation = packet if step == 0 else {k: v for k, v in packet.items() if k != "goal"}
        self.write({"type": "policy_request_full", "step": step, "body": json.dumps(observation)})
        begin = perf_counter()
        response = self.policy.act(packet)
        self.pending = {"type": "step", "step": step, "action": response,
                        "act_ms": {"total": (perf_counter() - begin) * 1000},
                        "policy_diagnostics": self.policy.diagnostics()}
        return response

    def finish(self, row):
        self.flush_action(row["steps"])
        self.write({"type": "episode_end", "success": row["success"], "score": row["score"],
                    "outcome": "success" if row["success"] else "incomplete",
                    "steps": row["steps"], "end_reason": "done" if row["success"] else "step_limit"})
