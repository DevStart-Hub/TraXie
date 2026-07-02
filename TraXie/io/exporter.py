import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping, Optional

from PIL import Image
import numpy as np
import cv2

try:
    from cutie.utils.palette import davis_palette_np
except ModuleNotFoundError:
    davis_palette_np = np.asarray([
        (0, 0, 0),
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
    ], dtype=np.uint8)


@dataclass(frozen=True)
class TrackingResult:
    h5_path: str
    frame_count: int
    object_count: int
    objects: dict[int, dict] | None = None
    frame_times_sec: list[float] | None = None


def _emit_progress(progress_callback, value: float) -> None:
    if progress_callback is not None:
        progress_callback(max(0.0, min(1.0, value)))


def _compression_kwargs(shape: tuple[int, ...], codec: str = 'gzip') -> dict:
    if any(dim == 0 for dim in shape):
        return {}
    return {'compression': codec, 'shuffle': True}


def _mask_object_ids(mask: Optional[np.ndarray]) -> set[int]:
    if mask is None:
        return set()
    return {int(value) for value in np.unique(mask) if int(value) > 0}


def _measure_all_objects(mask: np.ndarray, object_ids_arr: np.ndarray):
    """Compute bbox + centroid for every object id present in ``mask`` in one
    vectorized pass. Returns (present, x1, y1, x2, y2, centroid_x, centroid_y)
    arrays indexed by object position in ``object_ids_arr`` (int32). Absent
    objects get present=False and zero geometry (caller leaves NaN)."""
    ids = object_ids_arr.astype(np.int64)
    n = ids.shape[0]
    present = np.zeros(n, dtype=bool)
    x1 = np.full(n, np.inf, dtype=np.float32)
    y1 = np.full(n, np.inf, dtype=np.float32)
    x2 = np.full(n, -np.inf, dtype=np.float32)
    y2 = np.full(n, -np.inf, dtype=np.float32)
    cx = np.empty(n, dtype=np.float32); cx.fill(np.nan)
    cy = np.empty(n, dtype=np.float32); cy.fill(np.nan)

    flat = mask.reshape(-1).astype(np.int64, copy=False)
    ys, xs = np.divmod(np.arange(flat.shape[0]), mask.shape[1])
    # Restrict to pixels whose label is one of object_ids (works for any ids).
    idx_map = np.full(int(ids.max()) + 1 if n and ids.max() >= 0 else 0, -1, dtype=np.int64)
    for i, oid in enumerate(ids):
        if 0 <= oid < idx_map.shape[0]:
            idx_map[oid] = i
    code = idx_map[flat] if idx_map.shape[0] > 0 else np.full(flat.shape[0], -1, dtype=np.int64)
    valid = code >= 0
    if not valid.any():
        return present, x1, y1, x2, y2, cx, cy

    c = code[valid]
    yy = ys[valid]
    xx = xs[valid]
    counts = np.bincount(c, minlength=n)
    present[:] = counts > 0
    # bbox via min/max keyed by object position.
    np.minimum.at(x1, c, xx)
    np.maximum.at(x2, c, xx)
    np.minimum.at(y1, c, yy)
    np.maximum.at(y2, c, yy)
    sum_x = np.bincount(c, weights=xx, minlength=n)
    sum_y = np.bincount(c, weights=yy, minlength=n)
    nz = counts > 0
    cx[nz] = sum_x[nz] / counts[nz]
    cy[nz] = sum_y[nz] / counts[nz]
    return present, x1, y1, x2, y2, cx, cy


def _object_name(objects: Mapping[int, object], obj_id: int) -> str:
    obj = objects.get(obj_id) if objects is not None else None
    return str(getattr(obj, 'name', f'Object_{obj_id}'))


def _object_color(objects: Mapping[int, object], obj_id: int) -> tuple[int, int, int]:
    obj = objects.get(obj_id) if objects is not None else None
    if obj is not None and hasattr(obj, 'color'):
        r, g, b = getattr(obj, 'color')
        return int(r), int(g), int(b)

    color = davis_palette_np[obj_id % len(davis_palette_np)]
    return int(color[0]), int(color[1]), int(color[2])


def _decode_h5_string(value) -> str:
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='replace')
    return str(value)


def _measure_object(mask: np.ndarray, obj_id: int) -> dict | None:
    ys, xs = np.nonzero(mask == obj_id)
    if len(xs) == 0:
        return None

    x1 = int(xs.min())
    x2 = int(xs.max())
    y1 = int(ys.min())
    y2 = int(ys.max())

    return {
        'bbox_xyxy': (float(x1), float(y1), float(x2), float(y2)),
        'square_center_xy': ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
        'mask_centroid_xy': (float(xs.mean()), float(ys.mean())),
    }


def _read_mask_png(res_man, ti: int) -> Optional[np.ndarray]:
    path = os.path.join(res_man.mask_dir, res_man.names[ti] + '.png')
    if not os.path.exists(path):
        return None
    return np.array(Image.open(path))


def _process_frame(res_man, ti: int, object_ids_arr: np.ndarray, height: int, width: int,
                   mask_dtype) -> tuple[int, np.ndarray, Optional[tuple]]:
    mask = _read_mask_png(res_man, ti)
    if mask is None:
        mask = np.zeros((height, width), dtype=mask_dtype)
    elif mask.shape != (height, width):
        raise ValueError(
            f'Expected mask shape {(height, width)} for frame {ti}, got {mask.shape}.')
    else:
        mask = mask.astype(mask_dtype, copy=False)

    discovered = {int(v) for v in np.unique(mask) if int(v) > 0}

    if len(object_ids_arr) == 0:
        return ti, mask, None, discovered

    p, x1, y1, x2, y2, cx, cy = _measure_all_objects(mask, object_ids_arr)
    return ti, mask, (p, x1, y1, x2, y2, cx, cy), discovered


def export_tracking_data(res_man,
                         objects: Mapping[int, object],
                         h5_output_path: str,
                         metadata: Optional[Mapping[str, object]] = None,
                         progress_callback=None,
                         batch_size: int = 300,
                         num_workers: int = None) -> TrackingResult:
    """Export masks and object tracks to a compressed HDF5 file (schema v2.0).

    Uses batched parallel PNG reading with single-threaded H5 writing.
    ``batch_size`` controls how many frames are held in memory at once.
    ``num_workers`` controls the thread pool size (default: auto).
    """
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError('h5py is required for H5 export. Install h5py and try again.') from exc

    if hasattr(res_man, 'save_queue'):
        res_man.save_queue.join()

    if num_workers is None:
        num_workers = min(8, os.cpu_count() or 4)

    frame_count = int(res_man.length)
    height = int(res_man.h)
    width = int(res_man.w)
    h5_output_path = os.path.abspath(h5_output_path)
    os.makedirs(os.path.dirname(h5_output_path), exist_ok=True)
    batch_size = max(1, min(batch_size, frame_count))

    # Object IDs come directly from the controller's objects dict.
    # No need to scan all masks first.
    object_ids = sorted(int(obj_id) for obj_id in objects.keys()) if objects is not None else []
    if not object_ids:
        object_ids = [1]
    object_count = len(object_ids)
    max_object_id = max(object_ids, default=0)
    mask_dtype = np.uint16 if max_object_id > np.iinfo(np.uint8).max else np.uint8

    string_dtype = h5py.string_dtype(encoding='utf-8')

    track_dtype = np.dtype([
        ('frame_index', np.int32),
        ('object_id', np.int32),
        ('present', np.bool_),
        ('bbox_x1', np.float32), ('bbox_y1', np.float32),
        ('bbox_x2', np.float32), ('bbox_y2', np.float32),
        ('square_center_x', np.float32), ('square_center_y', np.float32),
        ('centroid_x', np.float32), ('centroid_y', np.float32),
    ])
    row_count = frame_count * object_count
    object_ids_arr = np.asarray(object_ids, dtype=np.int32)

    with h5py.File(h5_output_path, 'w') as h5_file:
        # --- metadata ---
        meta_group = h5_file.create_group('meta')
        meta_attrs = {
            'format_version': '2.0',
            'created_at': datetime.now(timezone.utc).isoformat(),
            'workspace': str(res_man.workspace),
            'width': width,
            'height': height,
            'frame_count': frame_count,
            'object_count': object_count,
        }
        if metadata is not None:
            meta_attrs.update(metadata)
        for key, value in meta_attrs.items():
            meta_group.attrs[key] = '' if value is None else value

        # --- frames ---
        frames_group = h5_file.create_group('frames')
        frames_group.create_dataset('indices', data=np.arange(frame_count, dtype=np.int32))
        frames_group.create_dataset('names',
                                    data=np.asarray(res_man.names, dtype=object),
                                    dtype=string_dtype)
        frame_times = getattr(res_man, 'frame_times_sec', None)
        if frame_times is not None and len(frame_times) == frame_count:
            times_sec = np.asarray(frame_times, dtype=np.float64)
        else:
            times_sec = np.full((frame_count,), np.nan, dtype=np.float64)
        frames_group.create_dataset('times_sec', data=times_sec)
        frames_group['times_sec'].attrs['description'] = (
            'Per-frame presentation timestamp in seconds, extracted from the source video when available.')

        # --- objects ---
        objects_group = h5_file.create_group('objects')
        objects_group.create_dataset('ids', data=np.asarray(object_ids, dtype=np.int32))
        object_names = np.asarray([_object_name(objects, obj_id) for obj_id in object_ids],
                                  dtype=object)
        object_colors = np.asarray([_object_color(objects, obj_id) for obj_id in object_ids],
                                   dtype=np.uint8).reshape(object_count, 3)
        objects_group.create_dataset('names', data=object_names, dtype=string_dtype)
        objects_group.create_dataset('colors_rgb', data=object_colors)

        # --- masks (pre-allocated, written in batches) ---
        masks_group = h5_file.create_group('masks')
        label_masks = masks_group.create_dataset('label_masks',
                                                 shape=(frame_count, height, width),
                                                 dtype=mask_dtype,
                                                 chunks=(1, height, width),
                                                 **_compression_kwargs((frame_count, height, width), codec='lzf'))
        masks_group.attrs['description'] = (
            'Per-frame label masks. 0 is background; positive values are object IDs.')

        # --- tracks (pre-allocated, filled in batches) ---
        tracks_table = np.empty((row_count,), dtype=track_dtype)
        tracks_table['present'] = False
        for float_field in ('bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2',
                            'square_center_x', 'square_center_y', 'centroid_x', 'centroid_y'):
            tracks_table[float_field] = np.float32(np.nan)

        zero_mask = np.zeros((height, width), dtype=mask_dtype)

        # --- Phase 1: batched parallel read + compute, single-threaded H5 write ---
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            for batch_start in range(0, frame_count, batch_size):
                batch_end = min(batch_start + batch_size, frame_count)
                batch_indices = list(range(batch_start, batch_end))

                futures = {
                    pool.submit(_process_frame, res_man, ti, object_ids_arr, height, width,
                                mask_dtype): ti
                    for ti in batch_indices
                }
                results = {}
                for future in futures:
                    ti = futures[future]
                    results[ti] = future.result()

                for ti in batch_indices:
                    _, mask, geom, _ = results[ti]
                    label_masks[ti] = mask

                    if object_count and geom is not None:
                        p, x1, y1, x2, y2, cx, cy = geom
                        base = ti * object_count
                        tracks_table['frame_index'][base:base + object_count] = ti
                        tracks_table['object_id'][base:base + object_count] = object_ids_arr
                        sl = slice(base, base + object_count)
                        rows = np.where(p)[0]
                        tracks_table['present'][sl][rows] = True
                        tracks_table['bbox_x1'][sl][rows] = x1[rows]
                        tracks_table['bbox_y1'][sl][rows] = y1[rows]
                        tracks_table['bbox_x2'][sl][rows] = x2[rows]
                        tracks_table['bbox_y2'][sl][rows] = y2[rows]
                        tracks_table['square_center_x'][sl][rows] = (x1[rows] + x2[rows]) / 2.0
                        tracks_table['square_center_y'][sl][rows] = (y1[rows] + y2[rows]) / 2.0
                        tracks_table['centroid_x'][sl][rows] = cx[rows]
                        tracks_table['centroid_y'][sl][rows] = cy[rows]

                    del results[ti]

                progress = batch_end / max(frame_count, 1)
                _emit_progress(progress_callback, progress)

        tracks_ds = h5_file.create_dataset(
            'tracks', data=tracks_table, **_compression_kwargs(tracks_table.shape))
        tracks_ds.attrs['coordinate_order'] = 'All coordinate pairs are x,y.'
        tracks_ds.attrs['bbox_convention'] = 'x1,y1,x2,y2 inclusive pixel bounds.'
        tracks_ds.attrs['absent_value'] = (
            'present=False and float fields are NaN when the object is not on the frame.')
        tracks_ds.attrs['row_order'] = 'frame-major: all objects for frame 0, then frame 1, ...'

    _emit_progress(progress_callback, 1.0)
    return TrackingResult(h5_output_path, frame_count, object_count)


def import_tracking_data(res_man,
                         h5_input_path: str,
                         progress_callback=None) -> TrackingResult:
    """Import label masks from an HDF5 tracking archive back into the workspace.

    Writes each frame's mask to <workspace>/masks/<name>.png (the GUI's native
    working format), so the rest of the app reads it like any other session.
    """
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError('h5py is required for H5 import. Install h5py and try again.') from exc

    h5_input_path = os.path.abspath(h5_input_path)
    if not os.path.exists(h5_input_path):
        raise FileNotFoundError(f'H5 file not found: {h5_input_path}')

    # make sure no pending saves race the masks we are about to overwrite
    if hasattr(res_man, 'save_queue'):
        res_man.save_queue.join()

    with h5py.File(h5_input_path, 'r') as h5_file:
        masks_group = h5_file.get('masks')
        if masks_group is None or 'label_masks' not in masks_group:
            raise ValueError(
                "H5 file is missing 'masks/label_masks'; not a tracking archive.")
        label_masks = masks_group['label_masks']
        if label_masks.ndim != 3:
            raise ValueError(f'Expected a 3D label_masks array; got shape {label_masks.shape}.')

        h5_frame_count = int(label_masks.shape[0])
        h5_h, h5_w = int(label_masks.shape[1]), int(label_masks.shape[2])
        ws_frame_count = int(res_man.length)
        frame_count = min(h5_frame_count, ws_frame_count)
        if h5_frame_count != ws_frame_count:
            print(f'Warning: H5 has {h5_frame_count} frames, workspace has '
                  f'{ws_frame_count}; importing first {frame_count}.')
        if (h5_h, h5_w) != (int(res_man.h), int(res_man.w)):
            print(f'Warning: H5 mask size ({h5_h}x{h5_w}) differs from canvas '
                  f'({res_man.h}x{res_man.w}); importing as-is.')

        object_metadata: dict[int, dict] = {}
        objects_group = h5_file.get('objects')
        if objects_group is not None and 'ids' in objects_group:
            ids = [int(v) for v in np.asarray(objects_group['ids'])]
            names = None
            colors = None
            if 'names' in objects_group:
                names = [_decode_h5_string(v) for v in np.asarray(objects_group['names'])]
            if 'colors_rgb' in objects_group:
                colors = np.asarray(objects_group['colors_rgb'])
            for index, obj_id in enumerate(ids):
                metadata = {'name': f'Object_{obj_id}'}
                if names is not None and index < len(names):
                    metadata['name'] = names[index]
                if colors is not None and index < len(colors):
                    r, g, b = colors[index][:3]
                    metadata['color'] = (int(r), int(g), int(b))
                object_metadata[obj_id] = metadata

        frame_times_sec = None
        frames_group = h5_file.get('frames')
        if frames_group is not None and 'times_sec' in frames_group:
            times_sec = np.asarray(frames_group['times_sec'], dtype=np.float64)
            if len(times_sec) == ws_frame_count:
                frame_times_sec = [float(t) for t in times_sec]

        discovered: set[int] = set(object_metadata)
        os.makedirs(res_man.mask_dir, exist_ok=True)
        for ti in range(frame_count):
            mask = np.asarray(label_masks[ti])
            if mask.dtype != np.uint8:
                mask = mask.astype(np.uint8)
            present = mask[mask > 0]
            if present.size > 0:
                discovered.update(int(v) for v in np.unique(present))
            res_man.save_mask(ti, mask)
            _emit_progress(progress_callback, (ti + 1) / max(frame_count, 1))

    # flush the save queue, then drop buffered masks so reads hit the new PNGs
    if hasattr(res_man, 'save_queue'):
        res_man.save_queue.join()
    if hasattr(res_man, 'get_mask'):
        for ti in range(frame_count):
            try:
                res_man.get_mask.invalidate((ti,))
            except Exception:
                pass

    _emit_progress(progress_callback, 1.0)
    return TrackingResult(h5_input_path, frame_count, len(discovered), object_metadata,
                          frame_times_sec)
