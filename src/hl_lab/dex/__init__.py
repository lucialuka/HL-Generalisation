"""Dexterous in-hand manipulation stack on the native ADROIT plant.

The package is organised as the layers of the control system:

``plant``    the physical model: frames, kinematics, contacts, tactile readout
``measure``  observers and the spin audit that defines task success
``gait``     the closed-loop finger-gaiting controller
``tune``     evidence-gated parameter adaptation over the controller manifold
``verify``   physics-engine validation against analytic references
"""

from .plant import HandPlant, PalmFrame, PenState

__all__ = ["HandPlant", "PalmFrame", "PenState"]
