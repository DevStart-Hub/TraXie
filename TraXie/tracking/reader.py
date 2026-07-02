from typing import Literal
from queue import Empty, Full, Queue
from threading import Event, Thread

from torch.utils.data import Dataset
from torchvision.transforms import ToTensor

from TraXie.tracking.resource_manager import ResourceManager


class PropagationReader(Dataset):
    def __init__(self, res_man: ResourceManager, start_ti: int, direction: Literal['forward',
                                                                                   'backward'],
                 end_ti: int = None):
        self.res_man = res_man
        self.start_ti = start_ti
        self.direction = direction

        # skip the first frame (the seed) and walk toward `boundary` (inclusive).
        # end_ti=None reproduces the original all-the-way-to-the-edge behaviour.
        if self.direction == 'forward':
            self.start_ti += 1
            boundary = (self.res_man.T - 1) if end_ti is None else end_ti
            self.length = max(0, boundary - start_ti)        # frames start_ti .. boundary
        elif self.direction == 'backward':
            self.start_ti -= 1
            boundary = 0 if end_ti is None else end_ti
            self.length = max(0, start_ti - boundary)        # frames boundary .. start_ti
        else:
            raise NotImplementedError

        self.to_tensor = ToTensor()

    def __getitem__(self, index: int):
        if self.direction == 'forward':
            ti = self.start_ti + index
        elif self.direction == 'backward':
            ti = self.start_ti - index
        else:
            raise NotImplementedError

        assert 0 <= ti < self.res_man.T

        image = self.res_man.get_image(ti)
        image_torch = self.to_tensor(image)

        return image, image_torch

    def __len__(self):
        return self.length


def get_data_loader(dataset: Dataset, num_workers: int):
    return ThreadedPrefetchLoader(dataset, num_workers=num_workers)


class ThreadedPrefetchLoader:
    def __init__(self, dataset: Dataset, num_workers: int = 0, prefetch_size: int = None):
        self.dataset = dataset
        self.num_workers = max(0, int(num_workers))
        self.prefetch_size = prefetch_size
        self._iterator = None

    def __iter__(self):
        self.close()
        if self.num_workers <= 0 or len(self.dataset) <= 1:
            self._iterator = _SequentialIterator(self.dataset)
        else:
            self._iterator = _ThreadedPrefetchIterator(
                self.dataset,
                num_workers=self.num_workers,
                prefetch_size=self.prefetch_size,
            )
        return self._iterator

    def close(self):
        if self._iterator is not None and hasattr(self._iterator, 'close'):
            self._iterator.close()
        self._iterator = None


class _SequentialIterator:
    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.index = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.index >= len(self.dataset):
            raise StopIteration
        item = self.dataset[self.index]
        self.index += 1
        return item

    def close(self):
        pass


class _ThreadedPrefetchIterator:
    def __init__(self, dataset: Dataset, num_workers: int, prefetch_size: int = None):
        self.dataset = dataset
        self.length = len(dataset)
        self.num_workers = max(1, min(int(num_workers), self.length))
        self.prefetch_size = max(1, int(prefetch_size or self.num_workers * 2))
        self.index_queue = Queue(maxsize=self.prefetch_size)
        self.result_queue = Queue(maxsize=self.prefetch_size)
        self.stop_event = Event()
        self.next_to_schedule = 0
        self.next_index = 0
        self.buffer = {}
        self.workers = [Thread(target=self._worker, daemon=True) for _ in range(self.num_workers)]

        for worker in self.workers:
            worker.start()
        self._fill_index_queue()

    def __iter__(self):
        return self

    def __next__(self):
        if self.next_index >= self.length:
            self.close()
            raise StopIteration

        while self.next_index not in self.buffer:
            if self.stop_event.is_set():
                raise StopIteration
            try:
                index, ok, payload = self.result_queue.get(timeout=0.1)
            except Empty:
                continue
            self._fill_index_queue()
            if ok:
                self.buffer[index] = payload
            else:
                self.close()
                raise payload

        item = self.buffer.pop(self.next_index)
        self.next_index += 1
        self._fill_index_queue()
        return item

    def _fill_index_queue(self):
        while self.next_to_schedule < self.length and not self.stop_event.is_set():
            try:
                self.index_queue.put(self.next_to_schedule, block=False)
                self.next_to_schedule += 1
            except Full:
                return

    def _put_result(self, result):
        while not self.stop_event.is_set():
            try:
                self.result_queue.put(result, timeout=0.1)
                return
            except Full:
                pass

    def _worker(self):
        while not self.stop_event.is_set():
            try:
                index = self.index_queue.get(timeout=0.1)
            except Empty:
                continue

            try:
                item = self.dataset[index]
                self._put_result((index, True, item))
            except Exception as exc:
                self._put_result((index, False, exc))
            finally:
                self.index_queue.task_done()

    def close(self):
        self.stop_event.set()
