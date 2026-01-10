"""ComfyUI custom node: LTXVRebaseGuides

Purpose
-------
When chaining LTX segments (FLF-style) you may want to carry forward LTX guide
conditioning ("keyframe_idxs") but rebase it to a new segment timeline, or drop
out-of-window guides so indexes don't exceed the current latent/video length.

This node does NOT modify any latents. It only rewrites the conditioning metadata
field used by Comfy-Org's LTX nodes:
  - conditioning[*][1]["keyframe_idxs"] : torch.Tensor | None

References
----------
Comfy-Org LTX implementation (keyframe_idxs):
  comfy_extras/nodes_lt.py (LTXVAddGuide, LTXVCropGuides)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

try:
    # Available in a real ComfyUI runtime.
    import node_helpers  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    node_helpers = None

Conditioning = List[Tuple[Any, Dict[str, Any]]]


def _conditioning_get_any_value(conditioning: Conditioning, key: str, default=None):
    for t in conditioning:
        if key in t[1]:
            return t[1][key]
    return default


def _get_keyframe_idxs(cond: Conditioning) -> Optional[torch.Tensor]:
    return _conditioning_get_any_value(cond, "keyframe_idxs", None)


def _set_keyframe_idxs(cond: Conditioning, keyframe_idxs: Optional[torch.Tensor]) -> Conditioning:
    values = {"keyframe_idxs": keyframe_idxs}

    # In ComfyUI, prefer the official helper (handles internal conditioning conventions).
    if node_helpers is not None:
        return node_helpers.conditioning_set_values(cond, values)  # type: ignore[attr-defined]

    # Fallback: shallow-copy conditioning dicts and set value.
    out: Conditioning = []
    for token, meta in cond:
        new_meta = dict(meta)
        new_meta.update(values)
        out.append((token, new_meta))
    return out


def _rebase_and_filter_keyframe_idxs(
    keyframe_idxs: torch.Tensor,
    *,
    segment_start_frame: int,
    segment_length_frames: int,
    mode: str,
) -> Optional[torch.Tensor]:
    """Rebase and/or filter the LTX keyframe_idxs tensor.

    Expected shape is the one produced by Comfy-Org LTX nodes_lt.py:
      keyframe_idxs[:, 0, :, 0] -> start frame positions
      keyframe_idxs[:, 0, :, 1] -> end frame positions (start_end=True)
    where dim=1 index 0 holds the temporal coordinate.

    If shape is unexpected, returns the original tensor (best-effort safety).
    """

    if not torch.is_tensor(keyframe_idxs):
        return keyframe_idxs

    if keyframe_idxs.ndim < 4:
        # Unknown format; don't mutate.
        return keyframe_idxs

    # If mode requests clearing, do it early.
    if mode == "clear_all":
        return None

    result = keyframe_idxs

    # Filter to the segment window if requested and length is provided.
    if segment_length_frames > 0 and mode in ("drop_outside", "rebase_and_drop_outside"):
        seg_start = int(segment_start_frame)
        seg_end = int(segment_start_frame + segment_length_frames)

        try:
            starts = result[:, 0, :, 0]
            ends = result[:, 0, :, 1] if result.shape[-1] >= 2 else starts
        except Exception:
            return keyframe_idxs

        # Keep entries that overlap [seg_start, seg_end)
        mask = (ends > seg_start) & (starts < seg_end)

        # Most workflows run batch=1; if batch>1 and masks differ, use the first batch's mask.
        if mask.ndim == 2 and mask.shape[0] > 1:
            if not torch.all(mask == mask[0:1, :]):
                mask = mask[0:1, :].expand_as(mask)

        # Apply mask along the "entries" dimension (dim=2)
        try:
            # mask is [B, N] -> use first batch if necessary to build an index list
            mask_1d = mask[0].to(torch.bool)
            kept = result[:, :, mask_1d, :]
        except Exception:
            return keyframe_idxs

        if kept.shape[2] == 0:
            return None

        result = kept

    # Rebase timestamps if requested.
    if mode in ("rebase_only", "rebase_and_drop_outside"):
        seg_start = int(segment_start_frame)
        rebased = result.clone()
        try:
            rebased[:, 0, :, :] = rebased[:, 0, :, :] - seg_start
        except Exception:
            return keyframe_idxs
        result = rebased

    return result


class LTXVRebaseGuides:
    """Rewrite LTX guide metadata for segment chaining."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "segment_start_frame": ("INT", {"default": 0, "min": -999999, "max": 999999}),
                "segment_length_frames": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 999999,
                        "tooltip": "If > 0, used as the window length for dropping out-of-range guides. "
                                   "If -1, no window filtering is applied.",
                    },
                ),
                "mode": (
                    "COMBO",
                    {
                        "default": "rebase_and_drop_outside",
                        "options": [
                            "rebase_and_drop_outside",
                            "drop_outside",
                            "rebase_only",
                            "clear_all",
                        ],
                    },
                ),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "negative")
    FUNCTION = "execute"
    CATEGORY = "conditioning/video_models"

    def execute(
        self,
        positive: Conditioning,
        negative: Conditioning,
        segment_start_frame: int,
        segment_length_frames: int,
        mode: str,
    ):
        pos_kf = _get_keyframe_idxs(positive)
        neg_kf = _get_keyframe_idxs(negative)

        # Prefer consistent transforms; if only one side has keyframes, transform that side only.
        new_pos_kf = (
            _rebase_and_filter_keyframe_idxs(
                pos_kf,
                segment_start_frame=segment_start_frame,
                segment_length_frames=segment_length_frames,
                mode=mode,
            )
            if pos_kf is not None
            else None
        )

        new_neg_kf = (
            _rebase_and_filter_keyframe_idxs(
                neg_kf,
                segment_start_frame=segment_start_frame,
                segment_length_frames=segment_length_frames,
                mode=mode,
            )
            if neg_kf is not None
            else None
        )

        # If one side existed and the other didn't, keep them aligned by mirroring when reasonable.
        if pos_kf is not None and neg_kf is None:
            new_neg_kf = new_pos_kf
        elif pos_kf is None and neg_kf is not None:
            new_pos_kf = new_neg_kf

        positive_out = _set_keyframe_idxs(positive, new_pos_kf)
        negative_out = _set_keyframe_idxs(negative, new_neg_kf)

        return (positive_out, negative_out)

