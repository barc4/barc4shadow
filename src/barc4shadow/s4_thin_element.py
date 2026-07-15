# SPDX-License-Identifier: CECILL-2.1
# Copyright (c) 2026 ESRF - the European Synchrotron

"""
Shadow4-style thin transmission element API.
"""

from barc4shadow.thin_element import (
    S4ThinTransmission,
    S4ThinTransmissionElement,
    apply_thin_transmission_element,
)

__all__ = [
    "S4ThinTransmission",
    "S4ThinTransmissionElement",
    "apply_thin_transmission_element",
]
