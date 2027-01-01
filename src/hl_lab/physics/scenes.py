"""Shared MJCF presentation and fixed-step experiment conventions."""

from typing import Protocol

import mujoco


class Task(Protocol):
    name: str
    xml: str
    model: mujoco.MjModel
    data: mujoco.MjData
    duration: float
    period: float
    phase: str

    def command(self) -> None:
        """Observe the plant and write this tick's actuator commands."""

    def observe(self) -> None:
        """Update independent task measurements after integration."""

    def metrics(self) -> dict:
        """Score the resulting trajectory."""


def appearance(center: str, axis: str) -> str:
    return f"""
    <visual>
      <global offwidth="960" offheight="540"/>
      <headlight ambient="0.32 0.32 0.35" diffuse="0.65 0.65 0.65" specular="0.15 0.15 0.15"/>
      <quality shadowsize="2048"/>
      <map fogstart="4" fogend="10"/>
    </visual>
    <asset>
      <texture name="sky" type="skybox" builtin="gradient" rgb1="0.19 0.25 0.33" rgb2="0.045 0.065 0.085"
               width="256" height="1024"/>
      <texture name="grid" type="2d" builtin="checker" rgb1="0.18 0.22 0.27" rgb2="0.23 0.28 0.34"
               width="256" height="256"/>
      <material name="deck" texture="grid" texrepeat="6 6" texuniform="true" reflectance="0.07"/>
      <material name="frame" rgba="0.30 0.38 0.48 1"/>
      <material name="accent" rgba="0.12 0.81 0.75 1"/>
      <material name="hazard" rgba="0.92 0.56 0.20 1"/>
    </asset>
    <worldbody>
      <camera name="experiment" pos="{center}" xyaxes="{axis}"/>
      <light name="key" pos="0 -1.5 2" dir="0 0.7 -1" diffuse="0.8 0.82 0.88" directional="true"/>
    </worldbody>"""
