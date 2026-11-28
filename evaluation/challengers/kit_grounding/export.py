"""Apply the small opt-in adapter to a new copy of the integrated Run 88 handoff."""
import argparse
from pathlib import Path
import shutil


def replace(path, old, new):
    data = path.read_text()
    if data.count(old) != 1:
        raise ValueError(f"Unexpected upstream source in {path.name}: {old!r}")
    path.write_text(data.replace(old, new))


def export(source, target):
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    shutil.copyfile(Path(__file__).with_name("kit_choice.py"), target / "kit_choice.py")
    module = target / "fastener_goals/grounding.py"
    replace(module, "def classify(pixels, camera):", "def classify(pixels, camera, model_rows=None):")
    replace(module, "in models():", "in (models() if model_rows is None else model_rows):")
    replace(module, "def inventory(obs):", "def inventory(obs, outlines=None):")
    replace(module, "= classify(pixels, camera)", "= classify(pixels, camera, outlines)")
    replace(module, "    if seats is None or tray is None:", """    if tray is None and seats is not None:
        from kit_choice import tray_from_registration
        tray = tray_from_registration(obs['goal']['wrist'])
    if seats is None or tray is None:""")
    policy = target / "fastener_goals/policy.py"
    old = '''        plan = route_instruction(self.instruction)
        if not plan.ok:
            return
        self.constraints, self.inventory, self.grounding_reason = ground(plan, obs)'''
    replace(policy, old, '''        from kit_choice import request, nut_placement
        selector = request(self.instruction)
        if selector:
            grounded = nut_placement(obs, selector)
        else:
            plan = route_instruction(self.instruction)
            if not plan.ok:
                return
            grounded = ground(plan, obs)
        self.constraints, self.inventory, self.grounding_reason = grounded''')


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("handoff", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    export(args.handoff, args.destination)
