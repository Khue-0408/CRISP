"""
Teacher model wrappers and ensemble execution helpers.

Teachers are used only during training to form the boundary-local posterior target.
At inference, teachers are not used.

"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from crisp.utils.model_loading import load_model_checkpoint


class FrozenTeacher(nn.Module):
    """
    Thin wrapper around a pretrained segmentation model used as a frozen teacher.

    Responsibilities
    ----------------
    - load teacher checkpoint,
    - enforce evaluation mode,
    - expose raw logits or probability maps,
    - ensure gradients are never computed through teacher parameters.

    """

    def __init__(
        self,
        model: nn.Module,
        checkpoint_path: str,
        checkpoint_loading: Dict | None = None,
        auto_download: bool = False,
        download_url: str | None = None,
        teacher_name: str | None = None,
        allow_uninitialized_for_testing: bool = False,
    ) -> None:
        super().__init__()
        self.model = model
        self.checkpoint_path = checkpoint_path
        self.checkpoint_loading = checkpoint_loading or {}
        self.auto_download = auto_download
        self.download_url = download_url
        self.teacher_name = teacher_name or type(model).__name__
        self.allow_uninitialized_for_testing = allow_uninitialized_for_testing
        self._load_and_freeze()

    def _load_and_freeze(self) -> None:
        """Load checkpoint, freeze all parameters, and set eval mode."""
        if not self.checkpoint_path or not str(self.checkpoint_path).strip():
            if not self.allow_uninitialized_for_testing:
                raise ValueError(
                    f"Teacher '{self.teacher_name}' requires a nonempty pretrained checkpoint artifact path."
                )
        else:
            if not bool(self.checkpoint_loading.get("strict", True)):
                raise ValueError(f"Teacher '{self.teacher_name}' requires strict checkpoint loading.")
            load_model_checkpoint(
                self.model,
                self.checkpoint_path,
                strict=True,
                state_dict_keys=self.checkpoint_loading.get("state_dict_keys"),
                prefixes_to_strip=self.checkpoint_loading.get("prefixes_to_strip"),
                auto_download=self.auto_download,
                download_url=self.download_url,
                description=f"teacher checkpoint for '{self.teacher_name}'",
            )
        # Freeze all parameters.
        for param in self.model.parameters():
            param.requires_grad = False
        super().train(False)

    def train(self, mode: bool = True) -> "FrozenTeacher":
        """Override train to always stay in eval mode."""
        # Teachers are always frozen — never switch to training mode.
        return super().train(False)

    @torch.no_grad()
    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run the frozen teacher and return its foreground logits.

        Parameters
        ----------
        x:
            Input batch of images [B, 3, H, W].

        Returns
        -------
        torch.Tensor
            Foreground logit tensor of shape [B, 1, H, W], detached.
        """
        out = self.model(x)
        # Support SegmentationOutput, raw tensors, baseline dict outputs, and
        # multi-output baseline tuples/lists.
        if hasattr(out, "logits"):
            logits = out.logits
        elif isinstance(out, dict):
            if "pred" not in out:
                raise ValueError(
                    f"Teacher dict output must contain `pred`, got keys={list(out)}."
                )
            logits = out["pred"]
        elif isinstance(out, (tuple, list)):
            if not out:
                raise ValueError("Teacher returned an empty tuple/list.")
            tensor_outputs = [item for item in out if torch.is_tensor(item)]
            if not tensor_outputs:
                raise ValueError("Teacher tuple/list output did not contain tensors.")
            logits = tensor_outputs[0]
            for item in tensor_outputs[1:]:
                logits = logits + item
        elif isinstance(out, torch.Tensor):
            logits = out
        else:
            raise ValueError(f"Unexpected teacher output type: {type(out)}")

        if logits.shape[2:] != x.shape[2:]:
            logits = F.interpolate(
                logits,
                size=x.shape[2:],
                mode="bilinear",
                align_corners=False,
            )
        # Teachers may run under autocast; everything built from their output
        # (entropy weights, p_T, t*) must be float32, otherwise sigmoid saturates
        # to exactly 1.0 in float16 and the entropy becomes 0*log(0) = NaN.
        return logits.detach().float()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the unchanged foreground-probability interface."""
        return torch.sigmoid(self.forward_logits(x)).detach()


class TeacherEnsemble(nn.Module):
    """
    Container for multiple frozen teacher models.

    This class centralizes all teacher execution so the training loop can request
    a list or stacked tensor of teacher probability maps in one call.
    """

    def __init__(self, teachers: List[FrozenTeacher]) -> None:
        super().__init__()
        self.teachers = nn.ModuleList(teachers)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Run all teachers on the input batch.

        Returns
        -------
        List[torch.Tensor]
            List of probability maps [B, 1, H, W], one per teacher.
            All outputs are detached.
        """
        return [teacher(x) for teacher in self.teachers]

    @torch.no_grad()
    def forward_logits(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Expose raw logits for opt-in pre-sigmoid robustness corruption."""
        return [teacher.forward_logits(x) for teacher in self.teachers]
