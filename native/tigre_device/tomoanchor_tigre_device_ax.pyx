import copy

cimport numpy as np
import numpy as np
from libc.stdint cimport uintptr_t
from libc.stdlib cimport free, malloc

from tigre.utilities.cuda_interface._gpuUtils cimport GpuIds as c_GpuIds
from tigre.utilities.cuda_interface._gpuUtils cimport convert_to_c_gpuids, free_c_gpuids
from tigre.utilities.cuda_interface._types cimport Geometry as c_Geometry
from tigre.utilities.cuda_interface._types cimport convert_to_c_geometry, free_c_geometry


np.import_array()


cdef extern from "Siddon_projection.hpp":
    cdef int siddon_ray_projection(float* img, c_Geometry geo, float** result, float* alphas, int nalpha, const c_GpuIds& gpuids) except +
cdef extern from "Siddon_projection_parallel.hpp":
    cdef int siddon_ray_projection_parallel(float* img, c_Geometry geo, float** result, float* alphas, int nalpha, const c_GpuIds& gpuids) except +
cdef extern from "ray_interpolated_projection.hpp":
    cdef int interpolation_projection(float* img, c_Geometry geo, float** result, float* alphas, int nalpha, const c_GpuIds& gpuids) except +
cdef extern from "ray_interpolated_projection_parallel.hpp":
    cdef int interpolation_projection_parallel(float* img, c_Geometry geo, float** result, float* alphas, int nalpha, const c_GpuIds& gpuids) except +


def ax_device(
    unsigned long long img_ptr,
    unsigned long long out_ptr,
    object img_shape,
    object geo,
    object angles,
    object projection_type="Siddon",
    object mode="cone",
    object gpuids=None,
):
    cdef object angle_object
    cdef np.ndarray[np.float32_t, ndim=2] angle_array
    cdef c_GpuIds* c_gpuids
    cdef c_Geometry* c_geometry
    cdef int total_projections
    cdef unsigned long n_detector_pixels
    cdef float** c_projections
    cdef float* c_out
    cdef int i
    cdef float* c_img
    cdef float* c_angles
    cdef str projection
    cdef str tigre_mode
    cdef int error_code

    if tuple(int(value) for value in img_shape) != tuple(int(value) for value in geo.nVoxel):
        raise ValueError(f"Device TIGRE Ax image shape {tuple(img_shape)} does not match geo.nVoxel {tuple(geo.nVoxel)}.")
    angle_object = np.ascontiguousarray(angles, dtype=np.float32)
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

    total_projections = angle_array.shape[0]
    n_detector_pixels = <unsigned long> geox.nDetector[0] * <unsigned long> geox.nDetector[1]
    c_projections = <float**> malloc(total_projections * sizeof(float*))
    if not c_projections:
        free_c_geometry(c_geometry)
        free_c_gpuids(c_gpuids)
        raise MemoryError("Error creating device projection pointer table.")
    c_out = <float*> <uintptr_t> out_ptr
    for i in range(total_projections):
        c_projections[i] = <float*> &(c_out[n_detector_pixels * i])

    c_img = <float*> <uintptr_t> img_ptr
    c_angles = <float*> angle_array.data
    projection = str(projection_type)
    tigre_mode = str(mode)
    try:
        if tigre_mode == "parallel":
            if projection == "interpolated":
                error_code = interpolation_projection_parallel(c_img, c_geometry[0], c_projections, c_angles, total_projections, c_gpuids[0])
            else:
                error_code = siddon_ray_projection_parallel(c_img, c_geometry[0], c_projections, c_angles, total_projections, c_gpuids[0])
        else:
            if projection == "interpolated":
                error_code = interpolation_projection(c_img, c_geometry[0], c_projections, c_angles, total_projections, c_gpuids[0])
            else:
                error_code = siddon_ray_projection(c_img, c_geometry[0], c_projections, c_angles, total_projections, c_gpuids[0])
        if error_code:
            raise RuntimeError(f"TIGRE device Ax failed with CUDA error code {error_code}.")
    finally:
        free(c_projections)
        free_c_geometry(c_geometry)
        free_c_gpuids(c_gpuids)
    return None
