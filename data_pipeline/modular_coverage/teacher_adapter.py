"""Conservative reuse of existing privileged teachers, never an entrant policy."""
from dataclasses import replace
import numpy as np
from data_pipeline.sim.teacher import BoltToTrayTeacher, UnsupportedScene
from data_pipeline.sim.fixture_bolt_teacher import FixtureBoltTeacher
from data_pipeline.sim.nut_teacher import NutToPocketTeacher


def teacher_for_goal(part, goal):
    if goal.on or goal.pose: return None
    if goal.seat == 'tray' and part.shape == 'bolt': return BoltToTrayTeacher
    if goal.seat.startswith('bore_') and part.part_id == 'bolt_m16x50': return FixtureBoltTeacher
    if goal.seat.startswith('hex_') and part.shape == 'nut': return NutToPocketTeacher
    return None


class OneGoalEnvironment:
    def __init__(self, world, goal):
        self.world=world
        self.task=replace(world.task,parts=(world.task.part(goal.part),),goals=(goal,))
    def __getattr__(self,name): return getattr(self.world,name)


class ExistingTeachers:
    """Attempt supported goals in declared order; future goals require new measured skills.

    Flat nuts and lying bolts only. Reused generic sizes are experimental until
    this exact pack/profile passes an actual rollout. Every attempt is retained.
    """
    def __init__(self,env,mujoco):
        self.env,self.mj=env,mujoco;self.index=0;self.teacher=None;self.met_hold=0
        for goal in env.task.goals:
            part=env.task.part(goal.part).part
            if teacher_for_goal(part,goal) is None:
                raise UnsupportedScene(f'No existing skill: {part.part_id} -> {goal}')
            _,rotation=env.part_pose(goal.part)
            if part.shape=='bolt' and abs(rotation[2,0])>.25:
                raise UnsupportedScene('Existing privileged teachers require a lying bolt')
            if part.shape=='nut' and abs(rotation[2,2])<.9:
                raise UnsupportedScene('Existing privileged teacher requires a flat nut')
        self._start()
    def _start(self):
        goal=self.env.task.goals[self.index]
        cls=teacher_for_goal(self.env.task.part(goal.part).part,goal)
        self.teacher=cls(OneGoalEnvironment(self.env,goal),self.mj)
        self.met_hold=0
    def act(self,step):
        goal=self.env.task.goals[self.index]
        state=next(g for g in self.env.evaluate().goals if g.goal.part==goal.part)
        self.met_hold=self.met_hold+1 if state.met else 0
        if self.teacher.phase.name=='hold' and self.met_hold>=6 and self.index+1<len(self.env.task.goals):
            self.index+=1;self._start();goal=self.env.task.goals[self.index]
        self.teacher.observe(self.env.target)
        delta,grip,phase=self.teacher.act(step)
        return np.r_[delta,grip],f'{goal.part}.{phase}'
