import os
from os import path
import shutil
import collections
import logging
from dataclasses import dataclass
from queue import Queue
from threading import Lock, Thread
from omegaconf import DictConfig, open_dict
from typing import Dict, Optional, Tuple, Literal, Union
import cv2
from PIL import Image
if not hasattr(Image, 'Resampling'):  # Pillow<9.0
    Image.Resampling = Image
import numpy as np

from cutie.utils.palette import davis_palette
from tqdm import tqdm

log = logging.getLogger()


# https://bugs.python.org/issue28178
# ah python ah why
class LRU:

    def __init__(self, func, maxsize=128):
        self.cache = collections.OrderedDict()
        self.func = func
        self.maxsize = maxsize
        self.lock = Lock()

    def __call__(self, *args):
        with self.lock:
            cache = self.cache
            if args in cache:
                cache.move_to_end(args)
                return cache[args]

        result = self.func(*args)

        with self.lock:
            cache = self.cache
            if args in cache:
                cache.move_to_end(args)
                return cache[args]
            cache[args] = result
            if len(cache) > self.maxsize:
                cache.popitem(last=False)
            return result

    def invalidate(self, key):
        with self.lock:
            self.cache.pop(key, None)

    def clear(self):
        with self.lock:
            self.cache.clear()


@dataclass
class SaveItem:
    type: Literal['mask', 'soft_mask']
    data: Union[Image.Image, np.ndarray]
    name: str = None  # only used for soft_mask


class ResourceManager:

    def __init__(self, cfg: DictConfig, progress_callback=None):
        # determine inputs
        self._progress_callback = progress_callback
        images = cfg['images']
        video = cfg['video']
        self.workspace = cfg['workspace']
        self.max_size = cfg['max_overall_size']
        self.palette = davis_palette
        self.fps = None
        self.frame_times_sec = []

        # create temporary workspace if not specified
        if self.workspace is None:
            if images is not None:
                basename = path.basename(images)
            elif video is not None:
                basename = path.basename(video)[:-4]
            else:
                raise NotImplementedError('Either images, video, or workspace has to be specified')

            self.workspace = path.join('./workspace', basename)

        print(f'Workspace is in: {self.workspace}')
        with open_dict(cfg):
            cfg['workspace'] = self.workspace
        self.frame_times_path = path.join(self.workspace, 'frame_times_sec.npy')

        # determine the location of input images
        need_decoding = False
        need_resizing = False
        if path.exists(path.join(self.workspace, 'images')):
            pass
        elif images is not None:
            need_resizing = True
        elif video is not None:
            # will decode video into frames later
            need_decoding = True

        # create workspace subdirectories
        self.image_dir = path.join(self.workspace, 'images')
        self.mask_dir = path.join(self.workspace, 'masks')
        os.makedirs(self.image_dir, exist_ok=True)

        # convert read functions to be buffered
        self.get_image = LRU(self._get_image_unbuffered, maxsize=cfg['buffer_size'])
        self.get_mask = LRU(self._get_mask_unbuffered, maxsize=cfg['buffer_size'])

        # extract frames from video
        if need_decoding:
            self._extract_frames(video, progress_callback=self._progress_callback)

        # copy/resize existing images to the workspace
        if need_resizing:
            self._copy_resize_frames(images, progress_callback=self._progress_callback)

        # read all frame names
        self.names = sorted(os.listdir(self.image_dir))
        self.names = [f[:-4] for f in self.names]  # remove extensions
        self.length = len(self.names)

        assert self.length > 0, f'No images found! Check {self.workspace}/images. Remove folder if necessary.'

        print(f'{self.length} images found.')

        self.height, self.width = self.get_image(0).shape[:2]

        # create the saver threads for saving the masks
        self.save_queue = Queue(maxsize=cfg['save_queue_size'])
        self.num_save_threads = cfg['num_save_threads']
        self.save_threads = [
            Thread(target=self.save_thread, args=(self.save_queue, ))
            for _ in range(self.num_save_threads)
        ]
        for t in self.save_threads:
            t.daemon = True
            t.start()

    def __del__(self):
        for _ in range(self.num_save_threads):
            self.save_queue.put(None)
        self.save_queue.join()
        for t in self.save_threads:
            t.join()

    def save_thread(self, queue: Queue):
        while True:
            args: SaveItem = queue.get()
            if args is None:
                queue.task_done()
                break
            if args.type == 'mask':
                # PIL image
                os.makedirs(self.mask_dir, exist_ok=True)
                args.data.save(path.join(self.mask_dir, args.name + '.png'))
            elif args.type == 'soft_mask':
                # numpy array, save each channel with cv2
                num_channels = args.data.shape[0]
                # first channel is background -- ignore
                for i in range(1, num_channels):
                    os.makedirs(path.join(self.soft_mask_dir, f'{i}'), exist_ok=True)
                    data = args.data[i]
                    data = (data * 255).astype(np.uint8)
                    cv2.imwrite(path.join(self.soft_mask_dir, f'{i}', args.name + '.png'), data)
            else:
                raise NotImplementedError
            queue.task_done()

    def _extract_frames(self, video: str, progress_callback=None):
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
        self.fps = float(fps) if fps and fps > 0 else None
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        frame_index = 0
        frame_times = []
        print(f'Extracting frames from {video} into {self.image_dir}...')
        with tqdm(total=total or None) as bar:
            while (cap.isOpened()):
                _, frame = cap.read()
                if frame is None:
                    break
                pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                if pos_msec and pos_msec > 0:
                    timestamp_sec = float(pos_msec) / 1000.0
                elif self.fps:
                    timestamp_sec = frame_index / self.fps
                else:
                    timestamp_sec = 0.0
                frame_times.append(timestamp_sec)
                h, w = frame.shape[:2]
                if self.max_size > 0 and min(h, w) > self.max_size:
                    new_w = (w * self.max_size // min(w, h))
                    new_h = (h * self.max_size // min(w, h))
                    frame = cv2.resize(frame, dsize=(new_w, new_h), interpolation=cv2.INTER_AREA)
                cv2.imwrite(path.join(self.image_dir, f'{frame_index:07d}.jpg'), frame)
                frame_index += 1
                bar.update()
                if progress_callback is not None and frame_index % 5 == 0:
                    progress_callback(frame_index, total)
            if progress_callback is not None:
                progress_callback(frame_index, total)
        self.frame_times_sec = frame_times
        print('Done!')

    def _copy_resize_frames(self, images: str, progress_callback=None):
        image_list = os.listdir(images)
        total = len(image_list)
        print(f'Copying/resizing frames into {self.image_dir}...')
        for i, image_name in enumerate(tqdm(image_list), start=1):
            if self.max_size < 0:
                # just copy
                shutil.copy2(path.join(images, image_name), self.image_dir)
            else:
                frame = cv2.imread(path.join(images, image_name))
                h, w = frame.shape[:2]
                if self.max_size > 0 and min(h, w) > self.max_size:
                    new_w = (w * self.max_size // min(w, h))
                    new_h = (h * self.max_size // min(w, h))
                    frame = cv2.resize(frame, dsize=(new_w, new_h), interpolation=cv2.INTER_AREA)
                cv2.imwrite(path.join(self.image_dir, image_name), frame)
            if progress_callback is not None and i % 5 == 0:
                progress_callback(i, total)
        if progress_callback is not None:
            progress_callback(total, total)
        print('Done!')

    def add_to_queue_with_warning(self, item: SaveItem):
        if self.save_queue.full():
            print(
                'The save queue is full! You need more threads or faster IO. Program might pause.')
        self.save_queue.put(item)

    def save_mask(self, ti: int, mask: np.ndarray):
        # mask should be uint8 H*W without channels
        assert 0 <= ti < self.length
        assert isinstance(mask, np.ndarray)

        mask = Image.fromarray(mask)
        mask.putpalette(self.palette)
        self.invalidate(ti)
        self.add_to_queue_with_warning(SaveItem('mask', mask, self.names[ti]))

    def save_soft_mask(self, ti: int, prob: np.ndarray):
        # mask should be float (num_objects+1)*H*W np array
        assert 0 <= ti < self.length
        assert isinstance(prob, np.ndarray)

        self.soft_mask_dir = path.join(self.workspace, 'soft_masks')
        self.add_to_queue_with_warning(SaveItem('soft_mask', prob, self.names[ti]))

    def _get_image_unbuffered(self, ti: int):
        # returns H*W*3 uint8 array
        assert 0 <= ti < self.length

        image = Image.open(path.join(self.image_dir, self.names[ti] + '.jpg')).convert('RGB')
        image = np.array(image)
        return image

    def _get_mask_unbuffered(self, ti: int):
        # returns H*W uint8 array
        assert 0 <= ti < self.length

        mask_path = path.join(self.mask_dir, self.names[ti] + '.png')
        if path.exists(mask_path):
            mask = Image.open(mask_path)
            mask = np.array(mask)
            return mask
        else:
            return None

    def import_mask(self, file_name: str, size: Optional[Tuple[int, int]] = None):
        # read an mask file and resize it to exactly match the canvas size
        image = Image.open(file_name)
        if size is not None:
            # PIL uses (width, height)
            image = image.resize((size[1], size[0]), resample=Image.Resampling.NEAREST)
        image = np.array(image)
        return image

    def import_layer(self, file_name: str, size: Tuple[int, int]):
        # read a RGBA/RGB file and resize it such that the entire layer is visible in the canvas
        # and then pad it to the canvas size (h, w)
        image = Image.open(file_name).convert('RGBA')
        im_w, im_h = image.size
        im_ratio = im_w / im_h
        canvas_ratio = size[1] / size[0]
        if im_ratio < canvas_ratio:
            # fit height
            new_h = size[0]
            new_w = int(new_h * im_ratio)
        else:
            # fit width
            new_w = size[1]
            new_h = int(new_w / im_ratio)
        image = image.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
        image = np.array(image)
        # padding
        pad_h = (size[0] - new_h) // 2
        pad_w = (size[1] - new_w) // 2
        image = np.pad(image,
                       ((pad_h, size[0] - new_h - pad_h), (pad_w, size[1] - new_w - pad_w), (0, 0)),
                       mode='constant',
                       constant_values=0)

        return image

    def invalidate(self, ti: int):
        # the image buffer is never invalidated
        self.get_mask.invalidate((ti, ))

    def purge_workspace_scratch(self) -> int:
        """Delete all working scratch: extracted frames and masks.

        Called after a successful H5 export so only the archive remains in the
        workspace. Afterwards the app can no longer display frames or masks in
        this session — resume by loading the source video into a fresh workspace
        and using Import H5. Returns the number of files removed.
        """
        if hasattr(self, 'save_queue'):
            self.save_queue.join()

        removed = self.purge_workspace_scratch_path(self.workspace)

        # drop cached reads so subsequent get_image/get_mask reflect empty disk
        for cache_attr in ('get_image', 'get_mask'):
            cache = getattr(self, cache_attr, None)
            if cache is not None and hasattr(cache, 'clear'):
                cache.clear()
        return removed

    @staticmethod
    def purge_workspace_scratch_path(workspace) -> int:
        removed = 0
        for name in ('images', 'masks', 'soft_masks'):
            removed += ResourceManager._remove_path(path.join(workspace, name))
        frame_times_path = path.join(workspace, 'frame_times_sec.npy')
        if path.exists(frame_times_path):
            try:
                os.remove(frame_times_path)
                removed += 1
            except OSError:
                pass
        return removed

    @staticmethod
    def purge_workspace_root_scratch(workspace_root) -> int:
        if not workspace_root or not path.isdir(workspace_root):
            return 0
        removed = 0
        for name in os.listdir(workspace_root):
            workspace = path.join(workspace_root, name)
            if path.isdir(workspace):
                removed += ResourceManager.purge_workspace_scratch_path(workspace)
        return removed

    @staticmethod
    def _remove_path(target) -> int:
        if not path.exists(target):
            return 0
        if path.isfile(target):
            try:
                os.remove(target)
                return 1
            except OSError:
                return 0

        count = 0
        for _, _, files in os.walk(target):
            count += len(files)
        try:
            shutil.rmtree(target)
        except OSError:
            return 0
        return count

    def __len__(self):
        return self.length

    @property
    def T(self) -> int:
        return self.length

    @property
    def h(self) -> int:
        return self.height

    @property
    def w(self) -> int:
        return self.width
