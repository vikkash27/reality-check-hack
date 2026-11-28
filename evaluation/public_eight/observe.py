"""Evaluator-only observers. Never imported or mounted in participant source."""

import json
from pathlib import Path


def note(env, event, data):
    if env.episode is not None:
        with Path("/scratch/public-observations.jsonl").open("a") as stream:
            print(
                json.dumps(
                    [env.task.task_id, env.episode.seed, env.step_count, event, data]
                ),
                file=stream,
            )


def force(env, means):
    if means["tcp_force_n"] > 150:
        note(env, "force_next_step", means["tcp_force_n"])


def placement(env, ev, result):
    wrong = {g.goal.part: g.wrong_seat for g in ev.goals if g.wrong_seat}
    if wrong or ev.violations or result.done:
        note(
            env,
            "placement",
            {
                "wrong": wrong,
                "violations": ev.violations,
                "done": result.done,
                "goals": [
                    {
                        "part": g.goal.part,
                        "met": g.met,
                        "distance": g.distance,
                        "released": g.released,
                        "at_rest": g.at_rest,
                    }
                    for g in ev.goals
                ],
            },
        )
