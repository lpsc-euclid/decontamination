# -*- coding: utf-8 -*-
########################################################################################################################
# author: Jérôme ODIER <jerome.odier@lpsc.in2p3.fr>
#         Gaël ALGUERO <gael.alguero@lpsc.in2p3.fr>
#         Juan MACIAS-PEREZ <juan.macias-perez@lpsc.in2p3.fr>
# license: CeCILL-C
########################################################################################################################

import math

import numpy as np
import numba as nb
import numba.cuda as cu

########################################################################################################################

def current_gpu_device():

    if nb.config.ENABLE_CUDASIM:

        return None

    return cu.get_current_device() if hasattr(cu, 'get_current_device') else cu.current_context().device

########################################################################################################################

def to_device(array: np.ndarray):

    if not (array.flags.c_contiguous or array.flags.f_contiguous):

        array = np.ascontiguousarray(array)

    return cu.to_device(array)

########################################################################################################################

def _block_shape(threads_per_block: list, limits: tuple, maximum: int, default_threads: int = 256) -> tuple:

    """Choose and validate the dimensions of a GPU block.

    Parameters
    ----------
    threads_per_block
        Requested block widths. A value of 0 or None selects a default for that dimension.
    limits
        Maximum block width for each dimension.
    maximum
        Maximum total number of threads per block.
    default_threads
        Default width for a one-dimensional block.

    Returns
    -------
    tuple
        Block widths for the requested dimensions.

    Raises
    ------
    ValueError
        If the requested dimensions exceed the limits.
    """

    ####################################################################################################################

    defaults = {1: (default_threads, ), 2: (16, 16), 3: (8, 8, 4)}[len(threads_per_block)]

    ####################################################################################################################

    block = list(threads_per_block)

    product = math.prod(t for t in block if t)

    if maximum < 1 or product > maximum or any(t is not None and t < 0 for t in block):

        raise ValueError('Threads per block exceed the GPU or kernel limit')

    ####################################################################################################################

    for i, t in enumerate(block):

        if not t:

            block[i] = min(defaults[i], limits[i], maximum // product)

            product *= block[i]

    ####################################################################################################################

    if any(t < 1 or t > limits[i] for i, t in enumerate(block)) or product > maximum:

        raise ValueError('Threads per block exceed the GPU or kernel limit')

    ####################################################################################################################

    return tuple(block)

########################################################################################################################

def configure_kernel(gpu_func, args, threads_per_block, device, default_threads: int = 256):

    """Configure a GPU kernel and its block dimensions.

    Parameters
    ----------
    gpu_func
        CUDA kernel to configure.
    args
        Arguments used to specialize the kernel when supported.
    threads_per_block
        Requested block widths. A value of 0 or None selects a default for that dimension.
    device
        CUDA device, or None to use the CUDA simulator limits.
    default_threads
        Default width for a one-dimensional block.

    Returns
    -------
    tuple
        Configured kernel and tuple of block widths.
    """

    ####################################################################################################################

    if device is None:

        ################################################################################################################

        maximum = 256

        limits = (
            maximum,
            maximum,
            maximum,
        )

        ################################################################################################################

    else:

        ################################################################################################################

        maximum = device.MAX_THREADS_PER_BLOCK

        limits = (
            device.MAX_BLOCK_DIM_X,
            device.MAX_BLOCK_DIM_Y,
            device.MAX_BLOCK_DIM_Z,
        )

        ################################################################################################################

        if hasattr(gpu_func, 'specialize') and not getattr(gpu_func, 'specialized', False):

            gpu_func = gpu_func.specialize(*args)

        if hasattr(gpu_func, 'get_max_threads_per_block'):

            maximum = min(maximum, gpu_func.get_max_threads_per_block())

    ####################################################################################################################

    return gpu_func, _block_shape(threads_per_block, limits, maximum, default_threads)

########################################################################################################################
