import os
from os import path
import logging
import time
from threading import Thread
from typing import Literal

import cv2
# fix conflicts between qt5 and cv2
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

import torch
try:
    from torch import mps
except:
    print('torch.MPS not available.')
from torch import autocast
from torchvision.transforms.functional import to_tensor
import numpy as np
from omegaconf import DictConfig, open_dict

from cutie.model.cutie import CUTIE
from cutie.inference.inference_core import InferenceCore

from TraXie.tracking.interaction import *
from TraXie.tracking.interactive_utils import *
from TraXie.tracking.resource_manager import ResourceManager
from TraXie.ui.gui import GUI
from TraXie.controllers.click_controller import ClickController
from TraXie.tracking.reader import PropagationReader, get_data_loader
from TraXie.io.exporter import export_tracking_data, import_tracking_data
from TraXie.ui.object_manager import ManagedObject
from TraXie.models.model_downloader import ensure_weights

log = logging.getLogger()


class MainController():

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()

        self.initialized = False
        self.media_loaded = False
        self.scratch_purged = False
        self.res_man = None
        self.cutie = None
        self.click_ctrl = None
        self.processor = None
        self.models_ready = False
        self.loading_media = False
        self.length: int = 0
        self.curr_ti: int = 0
        self.interaction: Interaction = None
        self.interaction_type: str = 'Click'
        self.tool: str = 'point'
        self.curr_object: int | None = None
        self.objects: dict[int, ManagedObject] = {}
        self.next_object_id: int = 1
        self.hidden_objects: set[int] = set()
        self.box_objects: set[int] = set()
        self.propagation_compact_to_real: dict[int, int] = {}
        self.propagation_real_to_compact: dict[int, int] = {}
        self.propagation_needs_remap: bool = False
        self.compact_to_real_lut: np.ndarray = np.arange(256, dtype=np.uint8)
        self.real_to_compact_lut: np.ndarray = np.arange(256, dtype=np.uint8)
        self.propagation_ui_every: int = 15
        self.propagating: bool = False
        self.propagation_completed: bool = False
        self.propagate_direction: Literal['forward', 'backward', 'none'] = 'none'
        self.last_ex = self.last_ey = 0
        self.output_fps = cfg['output_fps']
        self._placeholder_h = 540
        self._placeholder_w = 960
        self._placeholder_t = 1

        # reading arguments
        self.cfg = cfg
        self.device = cfg['device']
        self.amp = cfg['amp']

        self.gui = GUI(self, self.cfg)
        self.gui.on_mouse_motion_xy = self.on_mouse_motion_xy
        self.gui.click_fn = self.click_fn
        self.gui.models_ready.connect(self._on_models_ready)
        self.gui.download_progress.connect(self._on_download_progress)
        self.gui.show()
        self.gui.set_media_loaded(False)
        # Load-video stays disabled until the model weights are ready
        # (download + torch.load may take a while on first launch).
        self.gui.set_load_video_enabled(False)
        self.gui.text('Loading model…')
        self.gui.show_empty_canvas()

        self.initialized = True

        # load the networks off the UI thread; the window is already visible
        Thread(target=self._load_models_async, daemon=True).start()

    def _load_models_async(self):
        try:
            self.initialize_networks()
        except Exception as e:
            self.gui.models_ready.emit()
            self.gui.text(f'Model load failed: {e}')
            return
        self.gui.models_ready.emit()

    def _on_models_ready(self):
        self.models_ready = True
        self.gui.set_load_video_enabled(True)
        self.gui.progressbar_update(0)
        self.gui.text('Load a video to begin.')

    def _on_download_progress(self, done, total, filename):
        # Called on the UI thread via the download_progress signal so the
        # progress bar reflects the weight download that precedes torch.load.
        if total and total > 0:
            self.gui.progressbar_update(done, maximum=total)
            self.gui.text(
                f'Downloading {filename}: {done / (1 << 20):.0f}/{total / (1 << 20):.0f} MB')
        else:
            self.gui.progressbar.setRange(0, 0)
            self.gui.text(f'Downloading {filename}…')

    def prepare_workspace(self,
                          video: str = None,
                          workspace: str = None,
                          fresh_workspace: bool = False,
                          progress_callback=None) -> ResourceManager:
        if workspace is None:
            if video is not None:
                basename = path.splitext(path.basename(video))[0]
            else:
                raise NotImplementedError('Either video or workspace has to be specified')
            workspace = path.join(self.cfg['workspace_root'], basename)
            if fresh_workspace:
                base_workspace = workspace
                index = 1
                while path.exists(workspace):
                    if not self.workspace_has_files(workspace):
                        ResourceManager.purge_workspace_scratch_path(workspace)
                        break
                    workspace = f'{base_workspace}_{index:02d}'
                    index += 1

        with open_dict(self.cfg):
            self.cfg['images'] = None
            self.cfg['video'] = video
            self.cfg['workspace'] = workspace

        return ResourceManager(self.cfg, progress_callback=progress_callback)

    @staticmethod
    def workspace_has_files(workspace: str) -> bool:
        for _, _, files in os.walk(workspace):
            if files:
                return True
        return False

    def load_media(self, video: str = None, workspace: str = None, fresh_workspace: bool = False) -> None:
        if not self.models_ready:
            self.gui.text('Model still loading, please wait…')
            return
        if self.loading_media:
            return
        self.loading_media = True
        if self.propagating:
            self.propagating = False

        self.gui.set_media_loaded(False)

        def on_extract_progress(done, total):
            if total:
                self.gui.progressbar_update(done, maximum=total)
                self.gui.text(f'Extracting frames… {done}/{total}')
            else:
                self.gui.progressbar.setRange(0, 0)
                self.gui.text(f'Extracting frames… {done}')
            self.gui.process_events()

        self.gui.text('Loading media…')
        self.gui.process_events()
        try:
            self.res_man = self.prepare_workspace(video, workspace, fresh_workspace=fresh_workspace,
                                                  progress_callback=on_extract_progress)
        except Exception:
            self.loading_media = False
            self.gui.progressbar.setRange(0, 100)
            self.gui.progressbar_update(0)
            self.gui.text('Failed to load media.')
            return
        self.gui.progressbar.setRange(0, 100)
        self.gui.progressbar_update(0)
        self.processor = InferenceCore(self.cutie, self.cfg)

        # initialize control info
        self.length: int = self.res_man.length
        self.prop_range = (0, self.length - 1)
        self.interaction: Interaction = None
        self.interaction_type: str = 'Click'
        self.curr_ti: int = 0
        self.curr_object: int | None = None
        self.objects = {}
        self.next_object_id = 1
        self.hidden_objects = set()
        self.box_objects = set()
        self.frame_coverage: dict[int, set[int]] = {}
        self.propagation_compact_to_real = {}
        self.propagation_real_to_compact = {}
        self.propagation_needs_remap = False
        self.compact_to_real_lut = np.arange(256, dtype=np.uint8)
        self.real_to_compact_lut = np.arange(256, dtype=np.uint8)
        self.propagating: bool = False
        self.propagation_completed: bool = False
        self.propagate_direction: Literal['forward', 'backward', 'none'] = 'none'
        self.propagate_mode: Literal['forward', 'backward', 'both'] = 'both'
        self.prop_range: tuple[int, int] = (0, 0)
        self.last_ex = self.last_ey = 0

        # current frame info
        self.curr_frame_dirty: bool = False
        self.curr_image_np: np.ndarray = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        self.curr_image_torch: torch.Tensor = None
        self.curr_mask: np.ndarray = np.zeros((self.h, self.w), dtype=np.uint8)
        self.curr_prob: torch.Tensor = torch.zeros((1, self.h, self.w), dtype=torch.float).to(
            self.device)
        self.curr_prob[0] = 1

        # visualization info
        self.vis_mode: str = 'davis'
        self.vis_image: np.ndarray = None
        self.interacted_prob: torch.Tensor = None
        self.overlay_layer: np.ndarray = None
        self.overlay_layer_torch: torch.Tensor = None

        # the object id used for popup/layer overlay
        self.vis_target_objects = []

        self.media_loaded = True
        self.scratch_purged = False
        self.gui.update_media_info()
        self.load_current_image_mask()
        self.show_current_frame()
        self.gui.fit_canvas()

        # initialize stuff
        self.update_memory_gauges()
        self.update_gpu_gauges()
        was_initialized = self.initialized
        self.initialized = False
        self.gui.work_mem_min.setValue(self.processor.memory.min_mem_frames)
        self.gui.work_mem_max.setValue(self.processor.memory.max_mem_frames)
        self.gui.long_mem_max.setValue(self.processor.memory.max_long_tokens)
        self.gui.mem_every_box.setValue(self.processor.mem_every)
        self.initialized = was_initialized

        # for exporting videos
        self.output_fps = self.cfg['output_fps']

        # set callbacks
        self.gui.on_mouse_motion_xy = self.on_mouse_motion_xy
        self.gui.click_fn = self.click_fn

        self.gui.set_media_loaded(True)
        self.gui.refresh_objects()
        self._refresh_undo_enabled()
        self._refresh_add_button_state()
        self.gui.text('Initialized.')

        self.update_config()

        # index existing masks
        self._build_coverage_async()
        self.loading_media = False

    def on_add_object(self):
        if self.propagating:
            self.gui.text('Pause propagation before adding objects.')
            return
        if self.propagation_completed:
            self.gui.text('Adding objects is disabled after committing or propagation. Reset all memory to add more objects.')
            return
        obj_id = self.next_object_id
        self.next_object_id += 1
        color = self.gui.object_manager.color_for_id(
            obj_id, [o.color for o in self.objects.values()])
        self.objects[obj_id] = ManagedObject(obj_id, f'Object_{obj_id}', color)
        self.curr_object = obj_id
        self.vis_target_objects = sorted(self.objects)
        self.gui.refresh_objects()
        self._push_coverage()
        self.gui.text(f'Added Object {obj_id}.')

    def on_remove_object(self, obj_id: int):
        if self.propagating:
            self.gui.text('Pause propagation before removing objects.')
            return
        if obj_id not in self.objects:
            return
        self.objects.pop(obj_id)
        self.curr_mask[self.curr_mask == obj_id] = 0
        self.curr_prob = None
        if self.processor is not None:
            try:
                self.processor.delete_objects([obj_id])
            except KeyError:
                pass
        if self.curr_object == obj_id:
            self.curr_object = next(iter(self.objects), None)
        self.vis_target_objects = sorted(self.objects)
        self.save_current_mask()
        self.reset_this_interaction()
        self.gui.refresh_objects()
        self.show_current_frame()
        self.gui.text(f'Removed Object {obj_id}.')

    def on_select_object(self, obj_id: int):
        self.hit_number_key(obj_id)

    def on_rename_object(self, obj_id: int, name: str):
        if obj_id in self.objects:
            self.objects[obj_id].name = name
            if self.curr_object == obj_id:
                self.gui.set_object_color(obj_id)

    def on_toggle_visibility(self, obj_id: int, visible: bool):
        if visible:
            self.hidden_objects.discard(obj_id)
        else:
            self.hidden_objects.add(obj_id)
        self.show_current_frame()

    def on_toggle_box(self, obj_id: int, visible: bool):
        if visible:
            self.box_objects.add(obj_id)
        else:
            self.box_objects.discard(obj_id)
        self.show_current_frame()

    def object_ids_in_mask(self) -> list[int]:
        if self.curr_mask is None:
            return []
        return sorted(int(v) for v in np.unique(self.curr_mask) if int(v) > 0)

    def sidebar_object_ids(self) -> list[int]:
        return sorted(self.objects)

    def ensure_objects_for_mask(self, refresh_ui: bool = True):
        changed = False
        for obj_id in self.object_ids_in_mask():
            if obj_id not in self.objects:
                color = self.gui.object_manager.color_for_id(
                    obj_id, [o.color for o in self.objects.values()])
                self.objects[obj_id] = ManagedObject(obj_id, f'Object_{obj_id}', color)
                self.next_object_id = max(self.next_object_id, obj_id + 1)
                changed = True
        if self.curr_object is None and self.objects:
            self.curr_object = next(iter(self.objects))
            changed = True
        self.vis_target_objects = sorted(self.objects)
        if refresh_ui and changed:
            self.gui.refresh_objects()
            self._push_coverage()

    def apply_imported_tracking_metadata(self, result):
        if getattr(result, 'frame_times_sec', None) is not None:
            self.res_man.frame_times_sec = result.frame_times_sec

        imported_objects = getattr(result, 'objects', None)
        if not imported_objects:
            return

        self.objects = {}
        for obj_id, metadata in sorted(imported_objects.items()):
            name = str(metadata.get('name') or f'Object_{obj_id}')
            color = metadata.get('color')
            if color is None:
                color = self.gui.object_manager.color_for_id(
                    obj_id, [o.color for o in self.objects.values()])
            r, g, b = color
            self.objects[obj_id] = ManagedObject(obj_id, name, (int(r), int(g), int(b)))

        self.next_object_id = max(self.objects, default=0) + 1
        if self.curr_object not in self.objects:
            self.curr_object = next(iter(self.objects), None)
        self.vis_target_objects = sorted(self.objects)

    def mask_to_prob_for_objects(self, object_ids: list[int]) -> torch.Tensor:
        if not object_ids:
            return torch.zeros((0, self.h, self.w), dtype=torch.float, device=self.device)
        masks = np.stack([(self.curr_mask == obj_id) for obj_id in object_ids], axis=0).astype(
            np.float32)
        return torch.from_numpy(masks).to(self.device, non_blocking=True)

    def build_compact_maps(self, object_ids: list[int]):
        self.propagation_needs_remap = object_ids != list(range(1, len(object_ids) + 1))
        self.propagation_real_to_compact = {
            real_id: compact_id
            for compact_id, real_id in enumerate(object_ids, start=1)
        }
        self.propagation_compact_to_real = {
            compact_id: real_id
            for real_id, compact_id in self.propagation_real_to_compact.items()
        }
        self.real_to_compact_lut = np.zeros(256, dtype=np.uint8)
        self.compact_to_real_lut = np.zeros(256, dtype=np.uint8)
        for real_id, compact_id in self.propagation_real_to_compact.items():
            if real_id >= len(self.real_to_compact_lut) or compact_id >= len(self.compact_to_real_lut):
                raise ValueError('Object IDs above 255 are not supported by uint8 mask export.')
            self.real_to_compact_lut[real_id] = compact_id
            self.compact_to_real_lut[compact_id] = real_id

    def real_mask_to_compact(self, object_ids: list[int]) -> np.ndarray:
        if not self.propagation_needs_remap:
            return self.curr_mask
        return self.real_to_compact_lut[self.curr_mask]

    def compact_prob_to_real_mask(self, output_prob: torch.Tensor) -> np.ndarray:
        compact_mask = torch_prob_to_numpy_mask(output_prob)
        if not self.propagation_needs_remap:
            return compact_mask
        return self.compact_to_real_lut[compact_mask]

    def apply_processor_output(self,
                               output_prob: torch.Tensor,
                               compact_mapping: bool = False,
                               discover_objects: bool = True):
        if compact_mapping:
            self.curr_mask = self.compact_prob_to_real_mask(output_prob)
        else:
            self.curr_mask = self.processor.output_prob_to_mask(output_prob).cpu().numpy().astype(np.uint8)
        if discover_objects:
            self.ensure_objects_for_mask(refresh_ui=False)
        self.curr_prob = output_prob

    def prepare_compact_propagation_prob(self, object_ids: list[int]) -> torch.Tensor:
        self.build_compact_maps(object_ids)
        compact_mask = self.real_mask_to_compact(object_ids)
        compact_prob = index_numpy_to_one_hot_torch(compact_mask, len(object_ids) + 1).to(
            self.device, non_blocking=True)
        return compact_prob

    def current_mask_to_one_hot(self) -> torch.Tensor:
        max_id = max([0, *self.objects.keys(), int(self.curr_mask.max(initial=0))])
        prob = index_numpy_to_one_hot_torch(self.curr_mask, max_id + 1).to(self.device,
                                                                           non_blocking=True)
        return prob

    def ensure_current_prob_for_object(self, obj_id: int):
        if self.curr_prob is None:
            self.curr_prob = self.current_mask_to_one_hot()
        if self.curr_prob.shape[0] <= obj_id:
            extra = torch.zeros((obj_id + 1 - self.curr_prob.shape[0], self.h, self.w),
                                dtype=self.curr_prob.dtype,
                                device=self.curr_prob.device)
            self.curr_prob = torch.cat([self.curr_prob, extra], dim=0)

    def on_load_video(self):
        if not self.models_ready:
            self.gui.text('Model still loading, please wait…')
            return
        if self.loading_media:
            return
        file_name = self.gui.open_video_file()
        if len(file_name) == 0:
            return
        self.load_media(video=file_name, fresh_workspace=True)

    def require_media(self) -> bool:
        if self.media_loaded:
            return True
        if hasattr(self, 'gui'):
            self.gui.text('Load a video first.')
        return False

    def initialize_networks(self) -> None:
        weights_dir = path.dirname(self.cfg.weights)
        # ensure_weights streams the .pth files into TraXie/weights/ (the
        # folder cfg.weights/cfg.ritm_weights actually point at) and reports
        # per-chunk progress through the GUI's progress bar.
        ensure_weights(weights_dir, progress_callback=self._emit_download_progress)
        self.cutie = CUTIE(self.cfg).eval().to(self.device)
        model_weights = torch.load(self.cfg.weights, map_location=self.device)
        self.cutie.load_weights(model_weights)

        self.click_ctrl = ClickController(self.cfg.ritm_weights, device=self.device)

    def _emit_download_progress(self, done, total, filename):
        # Called from the background model-loading thread; hand off to the Qt
        # signal so the progress bar is updated on the UI thread.
        self.gui.download_progress.emit(int(done), int(total), str(filename))

    def on_gui_close(self):
        self.media_loaded = False
        self.loading_media = False
        if self.propagating:
            self.propagating = False
            self.propagate_direction = 'none'
        if hasattr(self, 'gui') and self.gui.timer.isActive():
            self.gui.timer.stop()
        if self.res_man is None:
            return
        try:
            removed = self.res_man.purge_workspace_scratch()
            if removed:
                print(f'Workspace scratch wiped on close ({removed} file(s)).')
        except Exception:
            log.exception('Workspace scratch cleanup on close failed')

    def hit_number_key(self, number: int):
        if number not in self.objects:
            return
        if number == self.curr_object:
            return
        self.curr_object = number
        if self.click_ctrl is not None:
            self.click_ctrl.unanchor()
        self.gui.text(f'Current object changed to {self.objects[number].name}.')
        self.gui.refresh_objects()
        self.gui.set_object_color(number)
        self.show_current_frame()

    def click_fn(self, action, x, y):
        if not self.require_media():
            return
        if self.curr_object is None:
            self.gui.text('Add an object first.')
            return
        if self.propagating:
            return
        if action not in ('left', 'right'):
            return

        with autocast(self.device, enabled=(self.amp and self.device == 'cuda')):
            self._ensure_interaction()
            self.interaction.push_point(x, y, is_neg=(action == 'right'))
            self.interacted_prob = self.interaction.predict().to(self.device, non_blocking=True)
            self.update_interacted_mask()
            self.update_gpu_gauges()
            self._refresh_undo_enabled()

    def _ensure_interaction(self):
        # Convert the current frame/mask to torch and (re)create the interaction
        # object when the target object changes.
        self.convert_current_image_mask_torch()
        self.ensure_current_prob_for_object(self.curr_object)
        if (self.interaction is None or self.interaction.tar_obj != self.curr_object):
            self.complete_interaction()
            self.click_ctrl.unanchor()
            self.interaction = ClickInteraction(self.curr_image_torch, self.curr_prob,
                                                (self.h, self.w), self.click_ctrl, self.curr_object)

    def load_current_image_mask(self, no_mask: bool = False):
        if not self.require_media():
            return
        self.curr_image_np = self.res_man.get_image(self.curr_ti)
        self.curr_image_torch = None

        if not no_mask:
            loaded_mask = self.res_man.get_mask(self.curr_ti)
            if loaded_mask is None:
                self.curr_mask.fill(0)
            else:
                self.curr_mask = loaded_mask.copy()
                self.ensure_objects_for_mask()
            self.curr_prob = None

    def convert_current_image_mask_torch(self, no_mask: bool = False):
        if self.curr_image_torch is None:
            self.curr_image_torch = to_tensor(self.curr_image_np).to(self.device, non_blocking=True)

        if self.curr_prob is None and not no_mask:
            self.curr_prob = self.current_mask_to_one_hot()

    def compose_current_im(self):
        mask = self.curr_mask
        targets = self.vis_target_objects
        if self.hidden_objects and mask is not None:
            mask = self.curr_mask.copy()
            for hid in self.hidden_objects:
                mask[mask == hid] = 0
            targets = [o for o in self.vis_target_objects if o not in self.hidden_objects]
        self.vis_image = get_visualization(self.vis_mode, self.curr_image_np, mask,
                                           self.overlay_layer, targets)

    def update_canvas(self):
        self.gui.set_canvas(self.vis_image)

    def update_current_image_fast(self):
        # fast path, uses gpu. Changes the image in-place to avoid copying
        # thus current_image_torch must be voided afterwards
        self.vis_image = get_visualization_torch(self.vis_mode, self.curr_image_torch,
                                                 self.curr_prob, self.overlay_layer_torch,
                                                 self.vis_target_objects)
        self.curr_image_torch = None
        self.vis_image = np.ascontiguousarray(self.vis_image)
        self.gui.set_canvas(self.vis_image)

    def show_current_frame(self, fast: bool = False):
        if not self.media_loaded:
            if hasattr(self, 'gui'):
                self.gui.show_empty_canvas()
            return
        # Re-compute overlay and show the image
        if fast:
            self.update_current_image_fast()
        else:
            self.compose_current_im()
            self.update_canvas()

        self.gui.update_slider(self.curr_ti)
        self.gui.frame_name.setText(self.res_man.names[self.curr_ti] + '.jpg')
        self._update_object_centroids()

    def _update_object_centroids(self):
        # Show each object's mask centroid (x, y) for the current frame in the sidebar.
        if not self.media_loaded or self.curr_mask is None or not hasattr(self, 'gui'):
            return
        centroids: dict[int, tuple[float, float] | None] = {}
        for obj_id in self.objects:
            ys, xs = np.nonzero(self.curr_mask == obj_id)
            if len(xs) > 0:
                centroids[obj_id] = (float(xs.mean()), float(ys.mean()))
            else:
                centroids[obj_id] = None
        self.gui.object_manager.update_centroids(centroids)

    def set_vis_mode(self):
        self.vis_mode = 'davis'
        if not self.media_loaded:
            return
        self.show_current_frame()

    def save_current_mask(self):
        if not self.require_media():
            return
        # save mask to hard disk
        self.res_man.save_mask(self.curr_ti, self.curr_mask)
        # Avoid per-frame coverage scans during propagation; rebuild once at the end.
        if not self.propagating:
            self._note_coverage(self.curr_ti)
            self._push_coverage()

    def on_slider_update(self):
        if not self.media_loaded:
            return
        # if we are propagating, the on_run function will take care of everything
        # don't do duplicate work here
        self.curr_ti = self.gui.tl_slider.value()
        if not self.propagating:
            # with self.vis_cond:
            #     self.vis_cond.notify()
            if self.curr_frame_dirty:
                self.save_current_mask()
            self.curr_frame_dirty = False

            self.reset_this_interaction()
            self.curr_ti = self.gui.tl_slider.value()
            self.load_current_image_mask()
            self.show_current_frame()

    def on_forward_propagation(self):
        if self.propagating:
            # acts as a pause button
            self.propagating = False
            self.propagate_direction = 'none'
            return
        if not self.require_media():
            return
        self._run_propagation('forward')

    def on_backward_propagation(self):
        if self.propagating:
            # acts as a pause button
            self.propagating = False
            self.propagate_direction = 'none'
            return
        if not self.require_media():
            return
        self._run_propagation('backward')

    def on_propagate_button(self):
        # Main propagate button: run the selected mode, or pause if running.
        if self.propagating:
            self.propagating = False
            self.propagate_direction = 'none'
            return
        if not self.require_media():
            return
        self._run_propagation(self.propagate_mode)

    def on_set_propagate_mode(self, mode: str):
        self.propagate_mode = mode
        self.gui.refresh_propagate_label()
        self.gui.text(f'Propagation mode: {mode}')

    def on_range_changed(self, lo: int, hi: int):
        self.prop_range = (lo, hi)

    def on_propagation_ui_every_change(self, value: int):
        self.propagation_ui_every = max(1, int(value))

    def _end_ti_for(self, direction: str) -> int:
        lo, hi = self.prop_range
        return hi if direction == 'forward' else lo

    def on_pause(self):
        self.propagating = False
        self.gui.text(f'Propagation stopped at t={self.curr_ti}.')
        self.gui.pause_propagation()
        # Masks were written throughout the run; rebuild the coverage index once
        # after propagation so timeline ticks refresh without per-frame overhead.
        self._build_coverage_async()
        # keep the add button shaded after committing/propagation (no new objects allowed)
        self._refresh_add_button_state()

    def _refresh_add_button_state(self):
        if not hasattr(self, 'gui') or self.gui is None:
            return
        self.gui.object_manager.set_add_enabled(not self.propagation_completed)

    def _run_propagation(self, mode):
        object_ids = self.sidebar_object_ids()
        if len(object_ids) == 0:
            self.gui.text('Add at least one object before propagation.')
            return

        seed_ti = self.curr_ti
        lo, hi = self.prop_range
        if mode in ('forward', 'both') and seed_ti >= hi:
            self.gui.text(f'Seed {seed_ti} is at/above range end {hi}; forward leg is a no-op.')
        if mode in ('backward', 'both') and seed_ti <= lo:
            self.gui.text(f'Seed {seed_ti} is at/below range start {lo}; backward leg is a no-op.')
        self.propagating = True
        self.propagation_completed = True
        self.gui.propagation_start(mode)
        self.gui.clear_all_mem_button.setEnabled(False)
        self.gui.clear_non_perm_mem_button.setEnabled(False)
        self.gui.tl_slider.setEnabled(False)
        self.gui.set_annotation_enabled(False)

        try:
            if mode == 'forward':
                self._propagate_direction('forward', seed_ti)
            elif mode == 'backward':
                self._propagate_direction('backward', seed_ti)
            elif mode == 'both':
                # Run the shorter leg first so the user gets results sooner, then
                # re-seed at the original frame and clear non-permanent memory
                # (Option A) before running the longer leg. Permanent memory
                # (committed frames) is preserved. Equal lengths go forward first.
                fwd_len = hi - seed_ti
                bwd_len = seed_ti - lo
                first_dir = 'forward' if bwd_len >= fwd_len else 'backward'
                second_dir = 'backward' if first_dir == 'forward' else 'forward'
                done = self._propagate_direction(first_dir, seed_ti)
                if done and self.propagating:
                    self.curr_ti = seed_ti
                    self.gui.update_slider(self.curr_ti)
                    self.load_current_image_mask()
                    self.on_clear_non_permanent_memory()
                    self._propagate_direction(second_dir, seed_ti)
        finally:
            completed_cleanly = self.propagating
            self.propagating = False
            self.curr_frame_dirty = False
            if mode == 'both' and completed_cleanly:
                # land back on the seed frame only when not paused mid-run
                self.curr_ti = seed_ti
                self.gui.update_slider(self.curr_ti)
                self.load_current_image_mask()
            self.on_pause()
            self.on_slider_update()
            self.gui.process_events()

    def _propagate_direction(self, direction, seed_ti):
        # Run one propagation direction from seed_ti (which must already be loaded).
        # Returns True if it ran to completion without being paused.
        with autocast(self.device, enabled=(self.amp and self.device == 'cuda')):
            self.propagate_direction = direction
            self.propagate_fn = self.on_next_frame if direction == 'forward' else self.on_prev_frame
            end_ti = self._end_ti_for(direction)
            total_steps = max(1, abs(end_ti - seed_ti))

            self.convert_current_image_mask_torch()
            object_ids = self.sidebar_object_ids()
            visible_ids = self.object_ids_in_mask()
            self.curr_prob = self.prepare_compact_propagation_prob(object_ids)
            if self.propagation_needs_remap:
                self.gui.text(f'Propagating objects: {object_ids} as compact IDs 1..{len(object_ids)}')
            else:
                self.gui.text(f'Propagating objects: {object_ids}')
            if len(visible_ids) == 0:
                self.gui.text(f'No objects visible on seed frame; propagating absence for {object_ids}.')
            elif visible_ids != object_ids:
                self.gui.text(f'Visible mask labels on seed frame: {visible_ids}')
            os.makedirs(self.res_man.mask_dir, exist_ok=True)

            self.gui.text(f'{direction.capitalize()} propagation started at t={seed_ti}.')
            self.processor.clear_sensory_memory()
            self.curr_prob = self.processor.step(self.curr_image_torch,
                                                 self.curr_prob[1:],
                                                 idx_mask=False)
            self.apply_processor_output(self.curr_prob,
                                        compact_mapping=True,
                                        discover_objects=False)
            # clear any in-progress click interaction
            self.interacted_prob = None
            self.reset_this_interaction()
            # override this for #41
            self.show_current_frame(fast=True)

            dataset = PropagationReader(self.res_man, seed_ti, direction, end_ti=end_ti)
            loader = get_data_loader(dataset, self.cfg.num_read_workers)

            start_time = time.perf_counter()
            completed = True

            try:
                # propagate till the end of this direction
                for step, data in enumerate(loader, start=1):
                    if not self.propagating:
                        completed = False
                        break
                    self.curr_image_np, self.curr_image_torch = data
                    self.curr_image_torch = self.curr_image_torch.to(self.device, non_blocking=True)
                    self.propagate_fn()

                    self.curr_prob = self.processor.step(self.curr_image_torch)
                    self.apply_processor_output(self.curr_prob,
                                                compact_mapping=True,
                                                discover_objects=False)

                    self.save_current_mask()
                    should_update_ui = (step % self.propagation_ui_every == 0 or self.curr_ti == 0
                                        or self.curr_ti == self.T - 1 or self.curr_ti == end_ti)
                    if should_update_ui:
                        self.show_current_frame(fast=True)
                        self.update_memory_gauges()
                        elapsed = max(time.perf_counter() - start_time, 1e-6)
                        self.gui.progressbar_update(step, maximum=total_steps)
                        self.gui.set_busy(
                            f'Propagating {step / elapsed:.1f} fps  -  frame {self.curr_ti + 1}/{self.T}')
                        self.gui.process_events()

                    if self.curr_ti == 0 or self.curr_ti == self.T - 1 or self.curr_ti == end_ti:
                        break
            finally:
                if hasattr(loader, 'close'):
                    loader.close()

            return completed

    def pause_propagation(self):
        self.propagating = False

    def on_commit(self):
        if not self.require_media():
            return
        if self.interacted_prob is None:
            # get mask from disk
            self.load_current_image_mask()
        else:
            # get mask from interaction
            self.complete_interaction()
            self.update_interacted_mask()

        with autocast(self.device, enabled=(self.amp and self.device == 'cuda')):
            self.convert_current_image_mask_torch()
            object_ids = self.sidebar_object_ids()
            visible_ids = self.object_ids_in_mask()
            if len(object_ids) == 0:
                self.gui.text('Add at least one object before committing.')
                return
            if len(visible_ids) == 0:
                self.gui.text(f'Committing absence for objects {object_ids} at {self.curr_ti}.')
            self.curr_prob = self.prepare_compact_propagation_prob(object_ids)
            self.gui.text(f'Permanent memory saved at {self.curr_ti}.')
            self.curr_prob = self.processor.step(self.curr_image_torch,
                                                 self.curr_prob[1:],
                                                 idx_mask=False,
                                                 force_permanent=True)
            self.apply_processor_output(self.curr_prob, compact_mapping=True)
            self.propagation_completed = True
            self._refresh_add_button_state()
            self.update_memory_gauges()
            self.update_gpu_gauges()

    def on_play_video_timer(self):
        if not self.media_loaded:
            return
        self.curr_ti += 1
        if self.curr_ti > self.T - 1:
            self.curr_ti = 0
        self.gui.tl_slider.setValue(self.curr_ti)

    def on_export_tracking_data(self):
        if not self.require_media():
            return
        if self.propagating:
            self.gui.text('Pause propagation before exporting tracking data.')
            return
        if self.scratch_purged:
            self.gui.text('Workspace scratch was cleaned after the last export. Load the video into a fresh workspace to resume.')
            return

        if self.interacted_prob is not None:
            self.complete_interaction()
            self.update_interacted_mask()
        elif self.curr_frame_dirty:
            self.save_current_mask()
            self.curr_frame_dirty = False

        video_name = path.splitext(path.basename(self.cfg.get('video') or 'tracking'))[0]
        default_dir = path.dirname(path.dirname(path.dirname(self.res_man.workspace)))
        h5_output_path = self.gui.save_h5_file(path.join(default_dir, f'{video_name}_tracking.h5'))
        if not h5_output_path:
            return
        metadata = {
            'source_video': self.cfg.get('video'),
            'device': self.device,
            'output_fps': self.output_fps,
        }

        self.gui.export_tracking_button.setEnabled(False)
        self.gui.text('Exporting tracking data to H5...')
        self.gui.progressbar_update(0)
        batch_size = getattr(self.gui, 'export_batch_spinbox', None)
        batch_size = int(batch_size.value()) if batch_size is not None else 300
        try:
            result = export_tracking_data(self.res_man,
                                          self.objects,
                                          h5_output_path,
                                          metadata=metadata,
                                          progress_callback=self.gui.progressbar_update,
                                          batch_size=batch_size)
        except Exception as e:
            log.exception('Tracking data export failed')
            self.gui.text(f'Tracking data export failed: {e}')
            self.gui.progressbar_update(0)
        else:
            self.gui.text(
                f'Exported tracking data: {result.frame_count} frames, {result.object_count} objects.'
            )
            self.gui.text(f'H5: {result.h5_path}')
            # auto-clean: scratch (frames + masks) is wiped;
            # the masks now live only inside the H5 archive
            removed = self.res_man.purge_workspace_scratch()
            self.scratch_purged = True
            self.gui.text(
                f'Workspace scratch wiped ({removed} file(s)). H5 saved to {result.h5_path}. '
                f'Session sealed.')
            self.gui.progressbar_update(0)
        finally:
            # keep Export disabled after a purge; re-enabled by Import / new video
            if not self.scratch_purged:
                self.gui.export_tracking_button.setEnabled(True)

    def on_import_tracking_data(self):
        if not self.require_media():
            return
        if self.propagating:
            self.gui.text('Pause propagation before importing tracking data.')
            return
        if self.scratch_purged:
            self.gui.text(
                'Workspace scratch was cleaned after the last export. Load the source video '
                'into a fresh workspace first, then Import H5 to restore masks.')
            return

        file_name = self.gui.open_h5_file()
        if not file_name:
            return

        self.gui.text('Importing tracking data from H5...')
        self.gui.progressbar_update(0)
        try:
            result = import_tracking_data(self.res_man, file_name,
                                          progress_callback=self.gui.progressbar_update)
        except Exception as e:
            log.exception('Tracking data import failed')
            self.gui.text(f'Tracking data import failed: {e}')
            self.gui.progressbar_update(0)
            return

        # reload the current frame and object list from the freshly written masks
        self.curr_prob = None
        self.apply_imported_tracking_metadata(result)
        self.load_current_image_mask()
        self.ensure_objects_for_mask()
        self.show_current_frame()
        self.gui.refresh_objects()
        self._build_coverage_async()
        self.gui.text(
            f'Imported tracking data: {result.frame_count} frames, {result.object_count} objects.')
        self.gui.progressbar_update(0)

    def update_interacted_mask(self, save: bool = True):
        self.curr_prob = self.interacted_prob
        self.curr_mask = torch_prob_to_numpy_mask(self.interacted_prob)
        if save:
            self.save_current_mask()
            self.curr_frame_dirty = False
        else:
            self.curr_frame_dirty = True
        self.show_current_frame()

    def reset_this_interaction(self):
        self.complete_interaction()
        self.interacted_prob = None
        if self.click_ctrl is not None:
            self.click_ctrl.unanchor()
        self._refresh_undo_enabled()

    def on_undo(self):
        if not self.require_media():
            return
        if self.propagating:
            return
        if self.interaction is None:
            self.gui.text('Nothing to undo.')
            return
        removed = self.interaction.undo_last_stroke()
        if not removed:
            self.gui.text('Nothing to undo.')
            return
        self.interacted_prob = self.interaction.predict().to(self.device, non_blocking=True)
        self.update_interacted_mask()
        self.update_gpu_gauges()
        self.gui.text('Undid last stroke.')
        self._refresh_undo_enabled()

    def _refresh_undo_enabled(self):
        if not hasattr(self, 'gui') or self.gui is None:
            return
        enabled = (self.interaction is not None and len(self.interaction.strokes) > 0)
        self.gui.undo_button.setEnabled(enabled)

    def on_reset_mask(self):
        if not self.require_media():
            return
        self.curr_mask.fill(0)
        if self.curr_prob is not None:
            self.curr_prob.fill_(0)
        self.curr_frame_dirty = True
        self.save_current_mask()
        self.reset_this_interaction()
        self.show_current_frame()

    def on_reset_object(self):
        if not self.require_media():
            return
        if self.curr_object is None:
            self.gui.text('No object selected.')
            return
        self.curr_mask[self.curr_mask == self.curr_object] = 0
        if self.curr_prob is not None and self.curr_prob.shape[0] > self.curr_object:
            self.curr_prob[self.curr_object] = 0
        self.curr_frame_dirty = True
        self.save_current_mask()
        self.reset_this_interaction()
        self.show_current_frame()

    def complete_interaction(self):
        if self.interaction is not None:
            self.interaction = None

    def on_prev_frame(self, step=1):
        if not self.media_loaded:
            return
        new_ti = max(0, self.curr_ti - step)
        self.gui.tl_slider.setValue(new_ti)

    def on_next_frame(self, step=1):
        if not self.media_loaded:
            return
        new_ti = min(self.curr_ti + step, self.length - 1)
        self.gui.tl_slider.setValue(new_ti)

    # --- per-frame coverage index (which objects are present on each frame) ---
    def _note_coverage(self, ti: int):
        # update the in-memory index from the current mask (authoritative, no
        # disk read, so it is unaffected by the async save queue)
        if self.curr_mask is None:
            return
        ids = {int(v) for v in np.unique(self.curr_mask) if int(v) > 0}
        if ids:
            self.frame_coverage[ti] = ids
        else:
            self.frame_coverage.pop(ti, None)

    def _push_coverage(self):
        self.gui.set_timeline_coverage(self.frame_coverage, self.objects)

    def _build_coverage_async(self):
        # one-time scan of masks on disk (e.g. from a previous session, or after
        # a propagation run). runs in a background thread; joins the save queue
        # first so every queued mask is on disk before reading.
        res_man = self.res_man

        def work():
            try:
                res_man.save_queue.join()
            except Exception:
                pass
            cov: dict[int, set[int]] = {}
            n = res_man.length
            for ti in range(n):
                m = res_man._get_mask_unbuffered(ti)
                if m is not None:
                    ids = {int(v) for v in np.unique(m) if int(v) > 0}
                    if ids:
                        cov[ti] = ids
                if ti % 100 == 0 and ti:
                    self.gui.text(f'Indexing masks... {ti}/{n}')
            self.frame_coverage = cov
            self.gui.coverage_ready.emit(cov, self.objects, f'Indexed {len(cov)} annotated frame(s).')

        Thread(target=work, daemon=True).start()

    def on_next_annotated(self):
        if not self.media_loaded:
            return
        for ti in range(self.curr_ti + 1, self.length):
            if ti in self.frame_coverage:
                self.gui.tl_slider.setValue(ti)
                return
        self.gui.text('No annotated frame ahead.')

    def on_prev_annotated(self):
        if not self.media_loaded:
            return
        for ti in range(self.curr_ti - 1, -1, -1):
            if ti in self.frame_coverage:
                self.gui.tl_slider.setValue(ti)
                return
        self.gui.text('No annotated frame behind.')

    def update_gpu_gauges(self):
        if 'cuda' in self.device:
            info = torch.cuda.mem_get_info()
            global_free, global_total = info
            global_free /= (2**30)
            global_total /= (2**30)
            global_used = global_total - global_free

            self.gui.gpu_mem_gauge.setFormat(f'{global_used:.1f} GB / {global_total:.1f} GB')
            self.gui.gpu_mem_gauge.setValue(round(global_used / global_total * 100))

            used_by_torch = torch.cuda.max_memory_allocated() / (2**30)
            self.gui.torch_mem_gauge.setFormat(f'{used_by_torch:.1f} GB / {global_total:.1f} GB')
            self.gui.torch_mem_gauge.setValue(round(used_by_torch / global_total * 100 / 1024))
        elif 'mps' in self.device:
            mem_used = mps.current_allocated_memory() / (2**30)
            self.gui.gpu_mem_gauge.setFormat(f'{mem_used:.1f} GB')
            self.gui.gpu_mem_gauge.setValue(0)
            self.gui.torch_mem_gauge.setFormat('N/A')
            self.gui.torch_mem_gauge.setValue(0)
        else:
            self.gui.gpu_mem_gauge.setFormat('N/A')
            self.gui.gpu_mem_gauge.setValue(0)
            self.gui.torch_mem_gauge.setFormat('N/A')
            self.gui.torch_mem_gauge.setValue(0)

    def on_gpu_timer(self):
        self.update_gpu_gauges()

    def update_memory_gauges(self):
        if self.processor is None:
            self.gui.perm_mem_gauge.setFormat('N/A')
            self.gui.work_mem_gauge.setFormat('N/A')
            self.gui.long_mem_gauge.setFormat('N/A')
            self.gui.perm_mem_gauge.setValue(0)
            self.gui.work_mem_gauge.setValue(0)
            self.gui.long_mem_gauge.setValue(0)
            return
        try:
            curr_perm_tokens = self.processor.memory.work_mem.perm_size(0)
            self.gui.perm_mem_gauge.setFormat(f'{curr_perm_tokens} / {curr_perm_tokens}')
            self.gui.perm_mem_gauge.setValue(100)

            max_work_tokens = self.processor.memory.max_work_tokens
            max_long_tokens = self.processor.memory.max_long_tokens

            curr_work_tokens = self.processor.memory.work_mem.non_perm_size(0)
            curr_long_tokens = self.processor.memory.long_mem.non_perm_size(0)

            self.gui.work_mem_gauge.setFormat(f'{curr_work_tokens} / {max_work_tokens}')
            self.gui.work_mem_gauge.setValue(round(curr_work_tokens / max_work_tokens * 100))

            self.gui.long_mem_gauge.setFormat(f'{curr_long_tokens} / {max_long_tokens}')
            self.gui.long_mem_gauge.setValue(round(curr_long_tokens / max_long_tokens * 100))

        except AttributeError as e:
            self.gui.work_mem_gauge.setFormat('Unknown')
            self.gui.long_mem_gauge.setFormat('Unknown')
            self.gui.work_mem_gauge.setValue(0)
            self.gui.long_mem_gauge.setValue(0)

    def on_work_min_change(self):
        if self.initialized:
            self.gui.work_mem_min.setValue(
                min(self.gui.work_mem_min.value(),
                    self.gui.work_mem_max.value() - 1))
            self.update_config()

    def on_work_max_change(self):
        if self.initialized:
            self.gui.work_mem_max.setValue(
                max(self.gui.work_mem_max.value(),
                    self.gui.work_mem_min.value() + 1))
            self.update_config()

    def update_config(self):
        if self.initialized and self.processor is not None:
            with open_dict(self.cfg):
                self.cfg.long_term['min_mem_frames'] = self.gui.work_mem_min.value()
                self.cfg.long_term['max_mem_frames'] = self.gui.work_mem_max.value()
                self.cfg.long_term['max_num_tokens'] = self.gui.long_mem_max.value()
                self.cfg['mem_every'] = self.gui.mem_every_box.value()

            self.processor.update_config(self.cfg)

    def on_clear_memory(self):
        if not self.require_media():
            return
        self.processor.clear_memory()
        if 'cuda' in self.device:
            torch.cuda.empty_cache()
        elif 'mps' in self.device:
            mps.empty_cache()
        self.processor.update_config(self.cfg)
        self.update_gpu_gauges()
        self.update_memory_gauges()
        # clearing all memory resets propagated state, so adding objects is allowed again
        self.propagation_completed = False
        self._refresh_add_button_state()

    def on_clear_non_permanent_memory(self):
        if not self.require_media():
            return
        self.processor.clear_non_permanent_memory()
        if 'cuda' in self.device:
            torch.cuda.empty_cache()
        elif 'mps' in self.device:
            mps.empty_cache()
        self.processor.update_config(self.cfg)
        self.update_gpu_gauges()
        self.update_memory_gauges()

    def on_import_mask(self):
        if not self.require_media():
            return
        file_name = self.gui.open_file('Mask')
        if len(file_name) == 0:
            return

        mask = self.res_man.import_mask(file_name, size=(self.h, self.w))

        shape_condition = ((len(mask.shape) == 2) and (mask.shape[-1] == self.w)
                           and (mask.shape[-2] == self.h))

        if not shape_condition:
            self.gui.text(f'Expected ({self.h}, {self.w}). Got {mask.shape} instead.')
        else:
            self.gui.text(f'Mask file {file_name} loaded.')
            self.curr_image_torch = self.curr_prob = None
            self.curr_mask = mask.astype(np.uint8)
            self.ensure_objects_for_mask()
            self.show_current_frame()
            self.save_current_mask()

    def on_import_layer(self):
        if not self.require_media():
            return
        file_name = self.gui.open_file('Layer')
        if len(file_name) == 0:
            return

        self._try_load_layer(file_name)

    def _try_load_layer(self, file_name):
        if not self.media_loaded:
            return
        try:
            layer = self.res_man.import_layer(file_name, size=(self.h, self.w))

            self.gui.text(f'Layer file {file_name} loaded.')
            self.overlay_layer = layer
            self.overlay_layer_torch = torch.from_numpy(layer).float().to(self.device) / 255
            self.show_current_frame()
        except FileNotFoundError:
            self.gui.text(f'{file_name} not found.')

    def on_mouse_motion_xy(self, x, y):
        self.last_ex = x
        self.last_ey = y

    @property
    def h(self) -> int:
        if self.res_man is None:
            return self._placeholder_h
        return self.res_man.h

    @property
    def w(self) -> int:
        if self.res_man is None:
            return self._placeholder_w
        return self.res_man.w

    @property
    def T(self) -> int:
        if self.res_man is None:
            return self._placeholder_t
        return self.res_man.T
