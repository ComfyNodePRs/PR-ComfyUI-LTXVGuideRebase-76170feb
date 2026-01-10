"""Register ComfyUI-LTXVGuideRebase custom nodes.

This package is intended to be copied/symlinked into:
  ComfyUI/custom_nodes/ComfyUI-LTXVGuideRebase
"""

import os
import sys

_PACKAGE_ROOT = os.path.dirname(__file__)
if _PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, _PACKAGE_ROOT)

from .nodes.ltxv_rebase_guides import LTXVRebaseGuides


NODE_CLASS_MAPPINGS = {
    "LTXVRebaseGuides": LTXVRebaseGuides,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LTXVRebaseGuides": "LTXV Rebase Guides (segment-safe)",
}

