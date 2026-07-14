from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.v3_residency import DeviceBufferPool, HybridResidencyManager


class _FakeDevice:
    def __init__(self, owner: "_FakeCuPy", gpu_id: int) -> None:
        self._owner = owner
        self.id = int(gpu_id)
        self._previous: int | None = None

    def __enter__(self):
        self._previous = self._owner.current_device
        self._owner.current_device = self.id
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._owner.current_device = self._previous


class _FakeArray:
    def __init__(self, owner: "_FakeCuPy", shape, dtype, gpu_id: int) -> None:
        self._owner = owner
        self.shape = tuple(int(v) for v in shape)
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(self.shape, dtype=np.int64)) * int(self.dtype.itemsize)
        self.device = _FakeDevice(owner, gpu_id)
        self._data = np.empty(self.shape, dtype=self.dtype)

    def fill(self, value) -> None:
        if self._owner.current_device != self.device.id:
            raise RuntimeError(
                f"fill called on GPU {self.device.id} while current device is {self._owner.current_device}"
            )
        self._data.fill(value)

    def set(self, host_array) -> None:
        if self._owner.current_device != self.device.id:
            raise RuntimeError(
                f"set called on GPU {self.device.id} while current device is {self._owner.current_device}"
            )
        self._data[...] = np.asarray(host_array, dtype=self.dtype)

    def __setitem__(self, key, value) -> None:
        if self._owner.current_device != self.device.id:
            raise RuntimeError(
                f"assignment called on GPU {self.device.id} while current device is {self._owner.current_device}"
            )
        self._data[key] = np.asarray(value, dtype=self.dtype)


class _FakeCuda:
    def __init__(self, owner: "_FakeCuPy") -> None:
        self._owner = owner
        self.runtime = _FakeRuntime(owner)

    def Device(self, gpu_id: int) -> _FakeDevice:
        return _FakeDevice(self._owner, gpu_id)


class _FakeRuntime:
    def __init__(self, owner: "_FakeCuPy") -> None:
        self._owner = owner

    def memGetInfo(self):
        return self._owner.mem_info.get(self._owner.current_device, (32, 64))


class _FakeMemoryPool:
    def __init__(self, owner: "_FakeCuPy", call_log: list[int]) -> None:
        self._owner = owner
        self._call_log = call_log

    def free_all_blocks(self) -> None:
        self._call_log.append(int(self._owner.current_device))


class _FakeCuPy:
    def __init__(self) -> None:
        self.current_device = 0
        self.cuda = _FakeCuda(self)
        self.float32 = np.float32
        self.mem_info = {0: (32, 64), 1: (32, 64)}
        self.pool_free_calls: list[int] = []
        self.pinned_pool_free_calls: list[int] = []

    def empty(self, shape, dtype=np.float32) -> _FakeArray:
        return _FakeArray(self, shape, dtype, self.current_device)

    def asarray(self, array, dtype=np.float32):
        return np.asarray(array, dtype=dtype)

    def get_default_memory_pool(self) -> _FakeMemoryPool:
        return _FakeMemoryPool(self, self.pool_free_calls)

    def get_default_pinned_memory_pool(self) -> _FakeMemoryPool:
        return _FakeMemoryPool(self, self.pinned_pool_free_calls)


def test_device_buffer_pool_zeros_switches_to_target_gpu_for_fill() -> None:
    cp = _FakeCuPy()
    pool = DeviceBufferPool(cp, {})

    with cp.cuda.Device(1):
        array = pool.zeros((2, 3), np.float32, 0, tag="test")

    assert array.device.id == 0
    np.testing.assert_array_equal(array._data, np.zeros((2, 3), dtype=np.float32))


def test_hybrid_residency_manager_uploads_using_owner_gpu_context() -> None:
    cp = _FakeCuPy()
    pool = DeviceBufferPool(cp, {})
    manager = HybridResidencyManager(cp, SimpleNamespace(), pool)
    host = np.arange(6, dtype=np.float32).reshape(2, 3)

    with cp.cuda.Device(1):
        device_array = manager.ensure_shard_device(host, SimpleNamespace(), owner_gpu_id=0)

    assert device_array.device.id == 0
    np.testing.assert_array_equal(device_array._data, host)


def test_device_buffer_pool_force_trim_releases_all_known_gpu_caches() -> None:
    cp = _FakeCuPy()
    pool = DeviceBufferPool(cp, {0: 16.0, 1: 16.0})

    with cp.cuda.Device(0):
        array0 = pool.empty((2, 2), np.float32, 0)
    with cp.cuda.Device(1):
        array1 = pool.empty((2, 2), np.float32, 1)

    pool.release(array0)
    pool.release(array1)
    pool.trim_if_needed(force=True)

    assert pool._free == {}
    assert cp.pool_free_calls == [0, 1]
    assert cp.pinned_pool_free_calls == [0, 1]
