"""A small 17-hinge teaching biped. Entirely synthetic, with no vendor geometry."""

import numpy as np

# Motor order equals the order of the hinge joints in the compiled tree.
LIMITS = np.array([80, 80, 70] + [40, 35, 30] * 2 + [100, 130, 135, 70] * 2)
DT, REPEAT = 0.002, 10


def xml(mass_scale=1.0):
    joints = []

    def hinge(name, axis, limits):
        joints.append(name)
        return f'<joint name="{name}" axis="{axis}" range="{limits}"/>'

    spine = (
        hinge("roll", "1 0 0", "-0.4 0.4")
        + hinge("pitch", "0 1 0", "-0.5 0.5")
        + hinge("yaw", "0 0 1", "-0.6 0.6")
    )
    legs = arms = ""
    for side, sign in [("right", -1), ("left", 1)]:
        legs += f"""
        <body name="{side}_thigh" pos="0 {sign * 0.105} -.08">
          {hinge(side + "_hip_roll", "1 0 0", "-.6 .6")}
          {hinge(side + "_hip_pitch", "0 1 0", "-1.3 1.0")}
          <geom fromto="0 0 0 0 0 -.38" size=".065" mass="5"/>
          <body name="{side}_calf" pos="0 0 -.38">
            {hinge(side + "_knee", "0 1 0", "-.06 2.2")}
            <geom fromto="0 0 0 0 0 -.37" size=".05" mass="3"/>
            <body name="{side}_foot" pos="0 0 -.37">
              {hinge(side + "_ankle", "0 1 0", "-.75 .75")}
              <geom fromto="-.055 0 -.04 .115 0 -.04" size=".04" mass=".8" rgba=".12 .25 .32 1"/>
              <geom class="contact" pos="-.055 0 -.04"/>
              <geom class="contact" pos=".115 0 -.04"/>
            </body>
          </body>
        </body>"""
    for side, sign in [("right", -1), ("left", 1)]:
        arms += f"""
        <body name="{side}_upper" pos="0 {sign * 0.225} .24">
          {hinge(side + "_shoulder_pitch", "0 1 0", "-2.4 1.5")}
          {hinge(side + "_shoulder_roll", "1 0 0", "-1.45 1.45")}
          <geom fromto="0 0 0 0 0 -.27" size=".043" mass="1.7"/>
          <body name="{side}_forearm" pos="0 0 -.27">
            {hinge(side + "_elbow", "0 1 0", "-2.3 .08")}
            <geom fromto="0 0 0 0 0 -.25" size=".035" mass="1.1"/>
            <site name="{side}_hand" pos="0 0 -.25" size=".043" rgba="1 .48 .12 1"/>
          </body>
        </body>"""
    joints = joints[:3] + joints[11:] + joints[3:11]
    motors = "".join(
        f'<motor joint="{j}" gear="{v}" ctrllimited="true" ctrlrange="-1 1"/>'
        for j, v in zip(joints, LIMITS, strict=True)
    )
    return f"""<mujoco model="Stridecheck">
    <compiler angle="radian"/>
    <option timestep="{DT}" integrator="Euler" solver="Newton" iterations="5" ls_iterations="5" cone="pyramidal">
      <flag warmstart="disable"/>
    </option>
    <default>
      <joint type="hinge" limited="true" armature=".06" damping="1.4"/>
      <geom type="capsule" contype="0" conaffinity="0" rgba=".08 .54 .53 1"/>
      <default class="contact"><geom type="sphere" size=".045" mass=".02" contype="2" conaffinity="1" rgba=".13 .28 .35 1"/></default>
    </default>
    <worldbody>
      <light pos="0 0 4" dir="0 0 -1"/>
      <geom name="floor" type="plane" size="0 0 .1" contype="1" conaffinity="2" rgba=".84 .88 .90 1"/>
      <body name="pelvis" pos="0 0 .92">
        <freejoint/>
        <geom fromto="0 -.105 0 0 .105 0" size=".09" mass="7"/>
        <body name="chest" pos="0 0 .08">
         {spine}
         <geom fromto="0 -.11 .16 0 .11 .16" size=".145" mass="{11 * mass_scale}"/>
         <geom type="sphere" pos="0 0 .42" size=".10" mass="3"/>
         {arms}
        </body>
        {legs}
      </body>
    </worldbody>
    <actuator>{motors}</actuator></mujoco>"""
