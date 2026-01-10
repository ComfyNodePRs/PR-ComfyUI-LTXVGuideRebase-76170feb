"""Node package for ComfyUI-LTXVGuideRebase."""

from .ltxv_rebase_guides import LTXVRebaseGuides

NODE_CLASS_MAPPINGS = {
    "LTXVRebaseGuides": LTXVRebaseGuides,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LTXVRebaseGuides": "LTXV Rebase Guides (segment-safe)",
}

