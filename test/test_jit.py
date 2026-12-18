#!/usr/bin/env python3 -m pytest
# -*- coding: utf-8 -*-
########################################################################################################################

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

########################################################################################################################

import pytest
import decontamination

import numpy as np

########################################################################################################################

A = np.random.randn(100_000).astype(np.float32)
B = np.random.randn(100_000).astype(np.float32)
C = np.add(A, B)

########################################################################################################################

@decontamination.jit()
def foo_xpu(a, b):

    return a + b

########################################################################################################################

@decontamination.jit(kernel = True)
def foo_kernel(result, a, b):

    if decontamination.jit.is_gpu:

        ################################################################################################################
        # GPU CODE                                                                                                     #
        ################################################################################################################

        i = decontamination.jit.grid(1)

        if i < result.shape[0]:

            result[i] = foo_xpu(a[i], b[i])

        ################################################################################################################

    else:

        ################################################################################################################
        # CPU CODE                                                                                                     #
        ################################################################################################################

        for i in range(result.shape[0]):

            result[i] = foo_xpu(a[i], b[i])

########################################################################################################################

def test_xpu():

    with pytest.raises(RuntimeError):

        foo_xpu(1, 2)

########################################################################################################################

def test_cpu():

    result = decontamination.device_array_empty(C.shape, dtype = C.dtype)

    foo_kernel[False, 32, result.shape[0]](result, A, B)

    assert np.array_equal(result.copy_to_host(), C)

########################################################################################################################

def test_gpu():

    result = decontamination.device_array_empty(C.shape, dtype = C.dtype)

    foo_kernel[True, 32, result.shape[0]](result, A, B)

    assert np.array_equal(result.copy_to_host(), C)

########################################################################################################################

@decontamination.jit(inline = True)
def increment_xpu(value):

    return value + 1

########################################################################################################################

@decontamination.jit()
def twice_xpu(value):

    return increment_xpu(increment_xpu(value))

########################################################################################################################

@decontamination.jit(kernel = True, parallel = True)
def update_kernel(a, b):

    if not decontamination.jit.is_cpu:

        i = decontamination.jit.grid(1)
        if i < a.size:

            a[i] = twice_xpu(a[i])
            b[i] += 1

    else:

        for i in decontamination.jit.prange(a.size):

            a[i] = twice_xpu(a[i])
            b[i] += 1

########################################################################################################################

@decontamination.jit(kernel = True)
def matrix_kernel(result):

    if decontamination.jit.is_gpu:

        i, j = decontamination.jit.grid(2)

        if i < result.shape[0] and j < result.shape[1]:

            result[i, j] = i + j

    else:

        for i in range(result.shape[0]):
            for j in range(result.shape[1]):

                result[i, j] = i + j

########################################################################################################################

@pytest.mark.parametrize('enable_gpu', [False, True])
def test_array_values(enable_gpu):

    for value in (1.0e-12, -1.0e-12, -0.0):

        array = decontamination.device_array_full(3, value, dtype = np.float64)

        instance = array._instantiate(enable_gpu and decontamination.GPU_OPTIMIZATION_AVAILABLE)

        result = array.copy_to_host()

        assert np.all(result == value)
        assert np.all(np.signbit(result) == np.signbit(value))

        if not (enable_gpu and decontamination.GPU_OPTIMIZATION_AVAILABLE):

            assert result is instance

        with pytest.raises(RuntimeError, match = 'different device'):

            array._instantiate(not (enable_gpu and decontamination.GPU_OPTIMIZATION_AVAILABLE))

########################################################################################################################

@pytest.mark.parametrize('enable_gpu', [False, True])
def test_nested_calls_and_views(enable_gpu):

    assert twice_cpu(3) == 5

    data = np.arange(18, dtype = np.float64)

    view = data[::-2]

    update_kernel[enable_gpu, 4, view.size](a = view, b = view)

    expected = np.arange(18, dtype = np.float64)

    expected[::-2] += 3

    assert np.array_equal(data, expected)

    update_kernel[enable_gpu, 4, 0](data, data)

    assert np.array_equal(data, expected)

########################################################################################################################

@pytest.mark.parametrize('enable_gpu', [False, True])
def test_block_dimensions(enable_gpu):

    result = np.empty((17, 7), dtype = np.int32, order = 'F')

    matrix_kernel[enable_gpu, (None, 0), result.shape](result)

    assert np.array_equal(result, np.add.outer(np.arange(17), np.arange(7)))

    for threads, sizes in [(1, (1, 2)), (-1, 1), (1, -1), ((), ()), ((1, ) * 4, (1, ) * 4)]:

        with pytest.raises(ValueError):

            matrix_kernel[enable_gpu, threads, sizes](result)

########################################################################################################################

def test_kernel_limits():

    from types import SimpleNamespace
    from decontamination.jit import gpu_utils

    device = SimpleNamespace(MAX_THREADS_PER_BLOCK = 1024, MAX_BLOCK_DIM_X = 1024, MAX_BLOCK_DIM_Y = 1024, MAX_BLOCK_DIM_Z = 64)

    kernel = SimpleNamespace(specialize = lambda: SimpleNamespace(get_max_threads_per_block = lambda: 64))

    assert gpu_utils.configure_kernel(kernel, (), (0, 0), device)[1] == (16, 4)
    assert gpu_utils.configure_kernel(kernel, (), (0, 0, 0), None)[1] == (8, 8, 4)

    for threads in ((16, 8), (1, 1, 65)):

        with pytest.raises(ValueError):

            gpu_utils.configure_kernel(kernel, (), threads, device)

########################################################################################################################

@pytest.mark.parametrize('is_gpu', [False, True])
def test_preprocessor(is_gpu):

    from types import SimpleNamespace
    from decontamination.jit.processor import Preprocessor

    source = """
def sample(obj):

    # !--BEGIN-CPU--
    label = 'cpu'
    # !--END-CPU--

    # !--BEGIN-GPU--
    label = 'gpu'
    # !--END-GPU--

    if jit_module.jit.is_gpu:

        if not jit.is_gpu:

            return None

    if obj.is_gpu and obj.jit.is_cpu:

        return label, jit.is_cpu, jit.is_gpu, f'jit.prange and call_xpu( {label}'
"""

    namespace = {}

    exec(Preprocessor(True, is_gpu).process(source), namespace)

    obj = SimpleNamespace(is_gpu = True, jit = SimpleNamespace(is_cpu = True))

    label = 'gpu' if is_gpu else 'cpu'

    assert namespace['sample'](obj) == (label, not is_gpu, is_gpu, 'jit.prange and call_xpu( ' + label)

########################################################################################################################

def test_gpu_resources():

    if decontamination.GPU_OPTIMIZATION_AVAILABLE:

        assert decontamination.get_max_gpu_threads() > 0
        assert decontamination.get_gpu_warp_size() > 0
        assert decontamination.get_free_gpu_memory() >= 0

    else:

        assert decontamination.get_max_gpu_threads() == 0
        assert decontamination.get_gpu_warp_size() == 0
        assert decontamination.get_free_gpu_memory() == 0

########################################################################################################################

def test_gpu_views():

    if decontamination.GPU_OPTIMIZATION_AVAILABLE:

        data = np.arange(10, dtype = np.float64)

        with pytest.raises(ValueError, match = 'Overlapping'):

            update_kernel[True, 4, 9](data[:-1], data[1:])

        update_kernel[True, 4, 5](data[::2], data[1::2])

        assert np.array_equal(data, [2, 2, 4, 4, 6, 6, 8, 8, 10, 10])

########################################################################################################################
