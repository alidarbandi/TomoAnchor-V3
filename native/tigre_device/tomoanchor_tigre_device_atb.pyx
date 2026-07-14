import copy

cimport numpy as np
import numpy as np
from libc.stdint cimport uintptr_t

from tigre.utilities.cuda_interface._gpuUtils cimport GpuIds as c_GpuIds
from tigre.utilities.cuda_interface._gpuUtils cimport convert_to_c_gpuids, free_c_gpuids
from tigre.utilities.cuda_interface._types cimport Geometry as c_Geometry
from tigre.utilities.cuda_interface._types cimport convert_to_c_geometry, free_c_geometry


np.import_array()


cdef extern from "voxel_backprojection.hpp":
    cdef int voxel_backprojection(float* projections, c_Geometry geo, float* result, float* alphas, int nalpha, const c_GpuIds& gpuids) except +
cdef extern from "voxel_backprojection2.hpp":
    cdef int voxel_backprojection2(float* projections, c_Geometry geo, float* result, float* alphas, int nalpha, const c_GpuIds& gpuids) except +
cdef extern from "voxel_backprojection_parallel.hpp":
    cdef int voxel_backprojection_parallel(float* projections, c_Geometry geo, float* result, float* alphas, int nalpha, const c_GpuIds& gpuids) except +


def atb_device(
    unsigned long long projections_ptr,
    unsigned long long out_ptr,
    object projection_shape,
    object geo,
    object angles,
    object backprojection_type="matched",
    object mode="cone",
    object gpuids=None,
):
    cdef object angle_object
    cdef np.ndarray[np.float32_t, ndim=2] angle_array
    cdef c_GpuIds* c_gpuids
    cdef c_Geometry* c_geometry
    cdef float* c_projections
    cdef float* c_out
    cdef float* c_angles
    cdef str backprojector
    cdef str tigre_mode
    cdef int error_code

    angle_object = np.ascontiguousarray(angles, dtype=np.float32)
    expected = (angle_object.shape[0], int(geo.nDetector[0]), int(geo.nDetector[1]))
    if tuple(int(value) for value in projection_shape) != expected:
        raise ValueError(f"Device TIGRE Atb projection shape {tuple(projection_shape)} does not match {expected}.")
    geox = copy.deepcopy(geo)
    geox.check_geo(angle_object)
    geox.cast_to_single()
    angle_object = np.ascontiguousarray(geox.angles, dtype=np.float32)
    if angle_object.ndim != 2:
        angle_object = np.ascontiguousarray(angle_object.reshape(-1, 1), dtype=np.float32)
    angle_array = angle_object

    c_gpuids = convert_to_c_gpuids(gpuids)
    if not c_gpuids:
        raise MemoryError("Error reading TIGRE GPU IDs.")
    c_geometry = convert_to_c_geometry(geox, angle_array.shape[0])
    if not c_geometry:
        free_c_gpuids(c_gpuids)
        raise MemoryError("Error reading TIGRE geometry.")

    c_projections = <float*> <uintptr_t> projections_ptr
    c_out = <float*> <uintptr_t> out_ptr
    c_angles = <float*> angle_array.data
    backprojector = str(backprojection_type)
    tigre_mode = str(mode)
    try:
        if tigre_mode == "parallel":
            error_code = voxel_backprojection_parallel(c_projections, c_geometry[0], c_out, c_angles, angle_array.shape[0], c_gpuids[0])
        elif backprojector == "FDK":
            error_code = voxel_backprojection(c_projections, c_geometry[0], c_out, c_angles, angle_array.shape[0], c_gpuids[0])
        else:
            error_code = voxel_backprojection2(c_projections, c_geometry[0], c_out, c_angles, angle_array.shape[0], c_gpuids[0])
        if error_code:
            raise RuntimeError(f"TIGRE device Atb failed with CUDA error code {error_code}.")
    finally:
        free_c_geometry(c_geometry)
        free_c_gpuids(c_gpuids)
    return None
