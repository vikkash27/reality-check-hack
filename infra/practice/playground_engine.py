"""Run the participant engine HTTP API with one resident MuJoCo scene at a time."""
import argparse
import gc
from http.server import HTTPServer
from types import SimpleNamespace

from rc_engine.episode import EngineError, EpisodeManager
from rc_engine.packs import load_packs
from rc_engine.server import EngineServer, _Handler
from rc_engine.tasks import builtin_catalog


class CachedSpec:
    def __init__(self, data):
        self.data = data

    def to_json(self, jpeg_quality):
        return self.data


class PlaygroundEpisodes:
    def __init__(self, catalog, jpeg_quality):
        self.catalog = catalog
        self.jpeg_quality = jpeg_quality
        self.envs = {}
        self.active = None
        self.active_id = None
        for task_id in catalog.defaults:
            env = catalog.make(task_id)
            try:
                env.reset(0)
                description = env.spec.to_json(jpeg_quality=jpeg_quality)
                self.envs[task_id] = SimpleNamespace(spec=CachedSpec(description))
            finally:
                env.close()
                del env
                gc.collect()

    def close(self):
        if self.active is not None:
            self.active.envs[self.active_id].close()
            self.active = self.active_id = None
            gc.collect()

    def reset(self, body):
        task = body.get("task_id")
        if not isinstance(task, str) or task not in self.envs:
            raise EngineError(400, "unknown_task", "Choose a task listed by GET /tasks")
        if task != self.active_id:
            self.close()
            self.active = EpisodeManager({task: self.catalog.make(task)}, self.jpeg_quality)
            self.active_id = task
        return self.active.reset(body)

    def step(self, body):
        if self.active is None:
            raise EngineError(409, "unknown_episode", "Reset a task before stepping")
        return self.active.step(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-packs", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18094)
    args = parser.parse_args()
    catalog = builtin_catalog()
    load_packs(args.task_packs, catalog)
    # Keep the pinned HTTP handler, episode semantics and native scene implementations.
    # The stock engine eagerly retains every scene; that exhausts Docker Desktop RAM.
    with HTTPServer((args.host, args.port), _Handler) as server:
        server.task_ids = catalog.defaults
        server.jpeg_quality = 90
        server.replay_enabled = False
        server.load_error = None
        server.manager = PlaygroundEpisodes(catalog, server.jpeg_quality)
        server.readiness = lambda: EngineServer.readiness(server)
        try:
            server.serve_forever()
        finally:
            server.manager.close()


if __name__ == "__main__":
    main()
