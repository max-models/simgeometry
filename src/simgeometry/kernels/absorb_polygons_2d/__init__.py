"""The absorb_polygons_2d kernel: Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and
otherwise the Pyccel version, or the NumPy version if Pyccel is unavailable
(see ``cunumpy.kernels.set_host_kernel_implementation`` to choose). The CUDA
version runs one thread per entry of ``rows`` (the third argument) and is a
template over the marker element type (float32 or float64).
"""

import numpy as np

from simgeometry.kernels import KERNEL_PACKAGE


def _row_count(args: tuple) -> int:
    return int(args[2].shape[0])


kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=_row_count)


def _restrict_cuda_marker_dtypes(kernel) -> None:
    """Reject CUDA template instantiations other than float32/float64 with TypeError.

    ``CudaKernelTemplate`` deduces its type parameter from the array dtype and
    would otherwise instantiate int, bool or complex arithmetic. The public
    ``PolygonObjects.absorb`` checks the dtypes too; this covers direct calls
    of the catalog kernel on floating-point hardware arrays.
    """
    template = kernel.cuda_kernel
    if template is None:
        return
    instance = template._instance

    def checked_instance(key):
        for dtype in key:
            if np.dtype(dtype) not in (np.float32, np.float64):
                raise TypeError(
                    "absorb_polygons_2d markers must be float32 or float64, "
                    f"got {np.dtype(dtype)}"
                )
        return instance(key)

    template._instance = checked_instance


_restrict_cuda_marker_dtypes(kernel)
