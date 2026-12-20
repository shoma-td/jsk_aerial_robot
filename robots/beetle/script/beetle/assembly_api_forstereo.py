#!/usr/bin/env python3
"""SMACH assembly workflow with the stereo relative pose (stage 4).

Same states and transitions as assembly_api_forapriltag; only the motion class differs.
"""
import smach

from beetle.assembly_alignment_forstereo import StereoDockingMotion
from beetle.assembly_api_forapriltag import AssemblyState, DockingStandbyState, MotionState
from beetle.assembly_hardware import AssemblyHardware


def build_assembly_pair(leader_id, follower_id, real_machine, direction=1):
    suffix = '%s_%s' % (follower_id, leader_id)
    motion = StereoDockingMotion('beetle'+str(leader_id), 'beetle'+str(follower_id), direction)
    hardware = AssemblyHardware(robot_name=motion.follower, robot_id=follower_id,
                                leader=motion.leader, leader_id=leader_id,
                                real_machine=real_machine, attach_dir=direction, motion=motion)
    machine = smach.StateMachine(outcomes=['succeeded', 'interupted'])
    standby, prealign, approach, assembly = [name+suffix for name in
        ('StandbyState', 'PreAlignState', 'ApproachState', 'AssemblyState')]
    with machine:
        smach.StateMachine.add(standby, DockingStandbyState(motion, hardware),
                               transitions={'done': prealign, 'in_process': standby, 'emergency': 'interupted'})
        smach.StateMachine.add(prealign, MotionState(motion, {'approach': 'done'}),
                               transitions={'done': approach, 'in_process': prealign, 'emergency': 'interupted'})
        smach.StateMachine.add(approach, MotionState(motion, {'complete': 'done'}),
                               transitions={'done': assembly, 'in_process': approach, 'emergency': 'interupted'})
        smach.StateMachine.add(assembly, AssemblyState(hardware),
                               transitions={'done': 'succeeded', 'emergency': 'interupted'})
    return machine, motion
