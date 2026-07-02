"""
Contains all the types of interaction related to the GUI
Not related to automatic evaluation in the DAVIS dataset

You can inherit the Interaction class to create new interaction types
undo is (sometimes partially) supported
"""
from typing import Tuple
import torch
import torch.nn.functional as F

from TraXie.controllers.click_controller import ClickController


def aggregate_wbg(prob: torch.Tensor, keep_bg: bool = False, hard: bool = False) -> torch.Tensor:
    k, h, w = prob.shape
    new_prob = torch.cat([torch.prod(1 - prob, dim=0, keepdim=True), prob], 0).clamp(1e-7, 1 - 1e-7)
    logits = torch.log((new_prob / (1 - new_prob)))

    if hard:
        # Very low temperature o((⊙﹏⊙))o 🥶
        logits *= 1000

    if keep_bg:
        return F.softmax(logits, dim=0)
    else:
        return F.softmax(logits, dim=0)[1:]


class Interaction:
    def __init__(self, image: torch.Tensor, prev_mask: torch.Tensor, true_size: Tuple[int, int],
                 controller: ClickController):
        self.image = image
        self.prev_mask = prev_mask
        self.controller = controller

        self.h, self.w = true_size

        self.out_prob = None
        self.out_mask = None

    def predict(self):
        pass


class ClickInteraction(Interaction):
    def __init__(self, image: torch.Tensor, prev_mask: torch.Tensor, true_size: Tuple[int, int],
                 controller: ClickController, tar_obj: int):
        """
        prev_mask in a prob. form
        """
        super().__init__(image, prev_mask, true_size, controller)
        self.tar_obj = tar_obj

        # Ordered list of strokes. Each stroke is a dict with
        # 'points' (list of (x, y)) and 'is_neg' (bool). In point mode every
        # stroke holds exactly one point; in brush mode a stroke is a full drag.
        self.strokes: list[dict] = []
        self._current_stroke: dict | None = None

        self.first_click = True
        self.out_prob = self.prev_mask.clone()
        # initialised so predict() is safe before any click is placed
        self.obj_mask = self.prev_mask[self.tar_obj].clone()

    @property
    def pos_clicks(self) -> list:
        return [p for s in self.strokes if not s['is_neg'] for p in s['points']]

    @property
    def neg_clicks(self) -> list:
        return [p for s in self.strokes if s['is_neg'] for p in s['points']]

    def _interact_point(self, x: int, y: int, is_neg: bool) -> None:
        # Feed one click to RITM. The first click of the interaction seeds the
        # predictor with the previous mask so the model has a prior to refine.
        if self.first_click:
            last_obj_mask = self.prev_mask[self.tar_obj].unsqueeze(0).unsqueeze(0)
            self.obj_mask = self.controller.interact(self.image.unsqueeze(0),
                                                     x,
                                                     y,
                                                     not is_neg,
                                                     prev_mask=last_obj_mask)
            self.first_click = False
        else:
            self.obj_mask = self.controller.interact(self.image.unsqueeze(0),
                                                     x,
                                                     y,
                                                     not is_neg,
                                                     prev_mask=None)

    # --- point mode: a single click is a single-point stroke ---
    def push_point(self, x: int, y: int, is_neg: bool) -> None:
        self.begin_stroke(is_neg)
        self.add_to_stroke(x, y)
        self.end_stroke()

    # --- brush mode: a drag is one multi-point stroke ---
    def begin_stroke(self, is_neg: bool) -> None:
        self._current_stroke = {'points': [], 'is_neg': is_neg}
        self.strokes.append(self._current_stroke)

    def add_to_stroke(self, x: int, y: int) -> None:
        if self._current_stroke is None:
            return
        self._current_stroke['points'].append((x, y))
        self._interact_point(x, y, self._current_stroke['is_neg'])

    def end_stroke(self) -> None:
        self._current_stroke = None

    def undo_last_stroke(self) -> bool:
        # Returns True if a stroke was removed. Pops the stroke's clicks off
        # RITM's snapshot stack (O(1) per click) and refreshes obj_mask.
        if not self.strokes:
            return False
        last = self.strokes.pop()
        n = len(last['points'])
        new_prob = self.controller.undo_clicks(n)
        if new_prob is not None:
            self.obj_mask = new_prob
        else:
            # back to zero clicks: restore pre-interaction state
            self.obj_mask = self.prev_mask[self.tar_obj].clone()
            self.first_click = True
        self._current_stroke = None
        return True

    def predict(self) -> torch.Tensor:
        self.out_prob = self.prev_mask.clone()
        # a small hack to allow the interacting object to overwrite existing masks
        # without remembering all the object probabilities
        self.out_prob = torch.clamp(self.out_prob, max=0.9)
        self.out_prob[self.tar_obj] = self.obj_mask
        self.out_prob = aggregate_wbg(self.out_prob[1:], keep_bg=True, hard=True)
        return self.out_prob
