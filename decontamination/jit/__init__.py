# -*- coding: utf-8 -*-
########################################################################################################################
# author: Jérôme ODIER <jerome.odier@lpsc.in2p3.fr>
#         Gaël ALGUERO <gael.alguero@lpsc.in2p3.fr>
#         Juan MACIAS-PEREZ <juan.macias-perez@lpsc.in2p3.fr>
# license: CeCILL-C
########################################################################################################################

import os
import ast
import sys
import typing
import inspect
import operator
import textwrap

import numpy as np
import numba as nb
import numba.cuda as cu

from collections.abc import Sequence

from . import gpu_utils
from . import processor
from ..logging import logger

########################################################################################################################

__pdoc__ = {}

########################################################################################################################

CPU_OPTIMIZATION_AVAILABLE = os.environ.get('NUMBA_DISABLE_JIT', '0').strip() == '0'
__pdoc__['CPU_OPTIMIZATION_AVAILABLE'] = 'Indicates whether the numba CPU optimization is available.'

########################################################################################################################

GPU_OPTIMIZATION_AVAILABLE = os.environ.get('NUMBA_DISABLE_CUDA', '0').strip() == '0'
__pdoc__['GPU_OPTIMIZATION_AVAILABLE'] = 'Indicates whether the numba GPU optimization is available.'

########################################################################################################################

GPU_OPTIMIZATION_AVAILABLE = CPU_OPTIMIZATION_AVAILABLE and GPU_OPTIMIZATION_AVAILABLE and cu.is_available()

########################################################################################################################

def get_max_cpu_cores() -> int:

    """
    Return the number of logical CPU cores.
    """

    return os.cpu_count()

########################################################################################################################

def get_max_gpu_threads() -> int:

    """
    Returns the maximum number of threads per GPU block.
    """

    if not GPU_OPTIMIZATION_AVAILABLE:

        return 0

    device = gpu_utils.current_gpu_device()

    return device.MAX_THREADS_PER_BLOCK if device is not None else 256

########################################################################################################################

def get_gpu_warp_size() -> int:

    """
    Return the GPU warp size, or zero when CUDA is unavailable.
    """

    if not GPU_OPTIMIZATION_AVAILABLE:

        return 0

    device = gpu_utils.current_gpu_device()

    return device.WARP_SIZE if device is not None else 32

########################################################################################################################

def get_free_gpu_memory() -> typing.Union[int, float]:

    """
    Return the free GPU memory in bytes, zero without CUDA or infinity in the simulator.
    """

    return cu.current_context().get_memory_info().free if GPU_OPTIMIZATION_AVAILABLE else 0

########################################################################################################################

def get_num_cpu_threads() -> int:

    """
    Get the number of threads used for parallel execution.
    """

    return nb.get_num_threads()

########################################################################################################################

def set_num_cpu_threads(n_threads: int) -> None:

    """
    Set the number of threads to use for parallel execution.
    """

    nb.set_num_threads(n_threads)

########################################################################################################################

def device_array_from(array: np.ndarray) -> 'DeviceArray':

    """
    New device array (see :class:`DeviceArray`), initialized from a NumPy array.
    The input is shared on CPU and copied once on first use on GPU.

    Parameters
    ----------
    array : np.ndarray
        The initial Numpy ndarray.
    """

    return DeviceArray(array.shape, array.dtype, content = array)

########################################################################################################################

def device_array_empty(shape: typing.Union[tuple, int], dtype: typing.Type[typing.Union[np.float32, np.float64, float, np.int32, np.int64, int]] = np.float32) -> 'DeviceArray':

    """
    New device array (see :class:`DeviceArray`), not initialized. Similar to `numpy.empty()`.

    Parameters
    ----------
    shape : typing.Union[tuple, int]
        Desired shape for the new array.
    dtype : typing.Type[typing.Union[np.float32, np.float64, float, np.int32, np.int64, int]]
        Desired data-type for the new array.
    """

    return DeviceArray(shape, dtype, content = None)

########################################################################################################################

def device_array_zeros(shape: typing.Union[tuple, int], dtype: typing.Type[typing.Union[np.float32, np.float64, float, np.int32, np.int64, int]] = np.float32) -> 'DeviceArray':

    """
    New device array (see :class:`DeviceArray`), filled with **0**. Similar to `numpy.zeros()`.

    Parameters
    ----------
    shape : typing.Union[tuple, int]
        Desired shape for the new array.
    dtype : typing.Type[typing.Union[np.float32, np.float64, float, np.int32, np.int64, int]]
        Desired data-type for the new array.
    """

    return DeviceArray(shape, dtype, content = 0)

########################################################################################################################

def device_array_full(shape: typing.Union[tuple, int], value: typing.Union[int, float], dtype: typing.Type[typing.Union[np.float32, np.float64, float, np.int32, np.int64, int]] = np.float32) -> 'DeviceArray':

    """
    New device array (see :class:`DeviceArray`), filled with **value**. Similar to `numpy.full()`.

    Parameters
    ----------
    shape : typing.Union[tuple, int]
        Desired shape for the new array.
    value : typing.Union[int, float]
        Desired value for the new array.
    dtype : typing.Type[typing.Union[np.float32, np.float64, float, np.int32, np.int64, int]]
        Desired data-type for the new array.
    """

    return DeviceArray(shape, dtype, content = value)

########################################################################################################################

class DeviceArray(object):

    """
    Device array to be used when calling a CPU/GPU kernel.
    Once allocated, the array can only be reused on the same backend.

    Prefer using primitives :class:`device_array_from`, :class:`device_array_empty`, :class:`device_array_zeros`, :class:`device_array_full` to instantiate a device array.

    Parameters
    ----------
    shape : typing.Union[tuple, int]
        Desired shape for the new array.
    dtype : typing.Type[typing.Union[np.float32, np.float64, float, np.int32, np.int64, int]]
        Desired data-type for the new array.
    content : typing.Union[int, float, np.ndarray], default: **None**
        Optional initial value or NumPy array.
    """

    ####################################################################################################################

    def __init__(self, shape: typing.Union[tuple, int], dtype: typing.Type[typing.Union[np.float32, np.float64, float, np.int32, np.int64, int]] = np.float32, content: typing.Optional[typing.Union[int, float, np.ndarray]] = None):

        self._shape = shape
        self._dtype = dtype

        self._content = content

        self._instance = None
        self._is_gpu = None

    ####################################################################################################################

    @property
    def shape(self):

        """
        Shape of the array.
        """

        return self._shape

    ####################################################################################################################

    @property
    def dtype(self):

        """
        Data-type of the array.
        """

        return self._dtype

    ####################################################################################################################

    def _instantiate(self, is_gpu: bool):

        ################################################################################################################

        if self._instance is not None:

            if self._is_gpu != is_gpu:

                raise RuntimeError('Device array is already allocated on a different device')

            return self._instance

        ################################################################################################################

        if is_gpu:

            ############################################################################################################
            # GPU INSTANTIATION                                                                                        #
            ############################################################################################################

            if isinstance(self._content, np.ndarray):

                self._instance = gpu_utils.to_device(self._content)

            elif isinstance(self._content, int) and self._content == 0:

                self._instance = cu.to_device(np.zeros(self._shape, dtype = self._dtype))

            elif self._content is not None:

                self._instance = cu.to_device(np.full(self._shape, self._content, dtype = self._dtype))

            else:

                self._instance = cu.device_array(self._shape, dtype = self._dtype)

            ############################################################################################################

        else:

            ############################################################################################################
            # CPU INSTANTIATION                                                                                        #
            ############################################################################################################

            if isinstance(self._content, np.ndarray):

                self._instance = nb_to_device(self._content)

            elif isinstance(self._content, int) and self._content == 0:

                self._instance = np.zeros(self._shape, dtype = self._dtype)

            elif self._content is not None:

                self._instance = np.full(self._shape, self._content, dtype = self._dtype)

            else:

                self._instance = np.empty(self._shape, dtype = self._dtype)

        ################################################################################################################

        self._is_gpu = is_gpu
        return self._instance

    ####################################################################################################################

    def copy_to_host(self) -> np.ndarray:

        """
        Return the shared NumPy array on CPU or a copy of the GPU array.
        """

        ################################################################################################################

        if self._instance is None:

            raise RuntimeError('Device array not instanced')

        ################################################################################################################

        if self._is_gpu:

            return self._instance.copy_to_host()

        else:

            return self._instance

########################################################################################################################

def nb_to_device(ndarray: np.ndarray) -> np.ndarray:

    """
    :private:
    """

    return ndarray

########################################################################################################################

def get_device_copy(array, copies):

    """:private:

    Copy a NumPy array to the GPU, reusing the copy stored in `copies`.

    The dictionary maps each input array's identity to its host and GPU arrays.
    """

    array_id = id(array)

    if array_id not in copies:

        if array.flags.writeable and any(host.flags.writeable and np.shares_memory(host, array) for host, _ in copies.values()):

            raise ValueError('Overlapping writable GPU arguments must use the same array')

        copies[array_id] = (array, gpu_utils.to_device(array))

    return copies[array_id][1]

########################################################################################################################

# noinspection PyUnusedLocal
def dont_call(*args, **kwargs):

    raise RuntimeError('This function cannot be called directly')

########################################################################################################################

class Kernel:

    """
    Run a kernel on CPU or GPU with one to three dimensions.

    Each writable NumPy argument is copied back after a GPU launch. Use a
    :class:`DeviceArray` to keep data on the GPU between launches. Repeated
    arguments share one copy. Distinct writable views must not overlap.
    """

    ####################################################################################################################

    DEFAULT_THREADS_PER_BLOCK = 256

    ####################################################################################################################

    def __init__(self, cpu_func: typing.Callable, gpu_func: typing.Callable, fastmath: bool, parallel: bool):

        self._signature = inspect.signature(cpu_func)

        self.cpu_func = nb.njit(cpu_func, fastmath = fastmath, parallel = parallel) if CPU_OPTIMIZATION_AVAILABLE else cpu_func

        self.gpu_func = cu.jit(gpu_func, device = False) if GPU_OPTIMIZATION_AVAILABLE else dont_call

    ####################################################################################################################

    def __getitem__(self, kernel_params):

        ################################################################################################################

        if not isinstance(kernel_params, tuple) or len(kernel_params) != 3 or not isinstance(kernel_params[0], bool):

            raise ValueError('Three kernel parameters are expected: run_on_gpu, threads_per_blocks and data_sizes')

        ################################################################################################################

        use_gpu, threads_per_blocks, data_sizes = kernel_params

        threads_per_blocks = list(threads_per_blocks) if isinstance(threads_per_blocks, Sequence) else [threads_per_blocks]

        data_sizes = list(data_sizes) if isinstance(data_sizes, Sequence) else [data_sizes]

        ################################################################################################################

        if len(data_sizes) not in (1, 2, 3) or len(threads_per_blocks) != len(data_sizes):

            raise ValueError('Kernel dimensions and data sizes must match and have one to three dimensions')

        threads_per_blocks = [operator.index(t) if t is not None else 0 for t in threads_per_blocks]

        data_sizes = [operator.index(s) for s in data_sizes]

        if min(data_sizes) < 0 or min(threads_per_blocks) < 0:

            raise ValueError('Data sizes and block dimensions must be non-negative')

        ################################################################################################################

        def wrapper(*args, **kwargs):

            if kwargs:

                arguments = self._signature.bind(*args, **kwargs)

                arguments.apply_defaults()

                args = arguments.args

                kwargs = arguments.kwargs

            ############################################################################################################

            is_gpu = use_gpu and GPU_OPTIMIZATION_AVAILABLE

            if 0 in data_sizes:

                for arg in args:

                    if isinstance(arg, DeviceArray):

                        arg._instantiate(is_gpu)

                return None

            ############################################################################################################

            new_args = []

            if is_gpu:

                ########################################################################################################
                # RUN GPU KERNEL                                                                                       #
                ########################################################################################################

                if kwargs:

                    raise TypeError('CUDA kernels do not support keyword-only arguments')

                copies = {}

                for arg in args:

                    if isinstance(arg, np.ndarray):
                        new_args.append(get_device_copy(arg, copies))
                    elif isinstance(arg, DeviceArray):
                        # noinspection PyProtectedMember
                        new_args.append(arg._instantiate(True))
                    else:
                        new_args.append(arg)

                ########################################################################################################

                gpu_func, block = gpu_utils.configure_kernel(self.gpu_func, new_args, threads_per_blocks, gpu_utils.current_gpu_device(), self.DEFAULT_THREADS_PER_BLOCK)

                grid = tuple((s + t - 1) // t for s, t in zip(data_sizes, block))

                result = gpu_func[grid, block](*new_args)

                ########################################################################################################

                for host, device in copies.values():

                    if host.flags.writeable:

                        if host.flags.c_contiguous or host.flags.f_contiguous:

                            device.copy_to_host(host)

                        else:

                            host[...] = device.copy_to_host()

                ########################################################################################################

                return result

            else:

                if use_gpu:

                    logger.info('Will emulate a GPU kernel...', file = sys.stderr, flush = True)

                ########################################################################################################
                # RUN CPU KERNEL                                                                                       #
                ########################################################################################################

                for arg in args:

                    if isinstance(arg, np.ndarray):
                        new_args.append(nb_to_device(arg))
                    elif isinstance(arg, DeviceArray):
                        # noinspection PyProtectedMember
                        new_args.append(arg._instantiate(False))
                    else:
                        new_args.append(arg)

                ########################################################################################################

                return self.cpu_func(*new_args, **kwargs)

        ################################################################################################################

        return wrapper

########################################################################################################################

# noinspection PyPep8Naming, PyUnresolvedReferences
class jit(object):

    """
    Decorator to recompile Python functions into native CPU/GPU ones.

    Parameters
    ----------
    kernel : bool, default: **False**
        Indicates whether this function is a CPU/GPU kernel.
    inline : bool, default: **False**
        Indicates whether this function must be inlined.
    fastmath : bool, default: **False**
        Enables *fast math* optimizations when running on CPU.
    parallel : bool, default: **False**
        Enables parallelization when running on CPU.
    """

    ####################################################################################################################

    prange = nb.prange

    ####################################################################################################################

    @property
    def is_cpu(self) -> bool:

        """
        Indicates whether the current function is running on CPU.
        """

        return True

    ####################################################################################################################

    @property
    def is_gpu(self) -> bool:

        """
        Indicates whether the current function is running on GPU.
        """

        return False

    ####################################################################################################################

    # noinspection PyUnusedLocal,PyTypeChecker
    @staticmethod
    def grid(ndim: int) -> typing.Union[tuple, int]:

        """
        Return the absolute position of the current thread in the entire grid of blocks. Use on GPU only.

        Parameters
        ----------
        ndim : int
            Number of dimensions.
        """

        dont_call()

    ####################################################################################################################

    @staticmethod
    def local_empty(shape: typing.Union[tuple, int], dtype: typing.Type[typing.Union[np.float32, np.float64, float, np.int32, np.int64, int]] = np.float32) -> np.ndarray:

        """
        Allocate an empty device ndarray in the local memory. Similar to `numpy.empty()` on CPU.

        Parameters
        ----------
        shape : typing.Union[tuple, int]
            Desired shape for the new array.
        dtype : typing.Type[typing.Union[np.float32, np.float64, float, np.int32, np.int64, int]]
            Desired data-type for the new array.
        """

        return np.empty(shape, dtype = dtype)

    ####################################################################################################################

    @staticmethod
    def shared_empty(shape: typing.Union[tuple, int], dtype: typing.Type[typing.Union[np.float32, np.float64, float, np.int32, np.int64, int]] = np.float32) -> np.ndarray:

        """
        Allocate an empty device ndarray in the shared memory. Similar to `numpy.empty()` on CPU.

        Parameters
        ----------
        shape : typing.Union[tuple, int]
            Desired shape for the new array.
        dtype : typing.Type[typing.Union[np.float32, np.float64, float, np.int32, np.int64, int]]
            Desired data-type for the new array.
        """

        return np.empty(shape, dtype = dtype)

    ####################################################################################################################

    @staticmethod
    def syncthreads() -> None:

        """
        Synchronize all threads in the same thread block. Ignored on CPU.
        """

        pass

    ####################################################################################################################

    def __init__(self, kernel: bool = False, inline: bool = False, fastmath: bool = False, parallel: bool = False):

        self._kernel = kernel
        self._inline = inline
        self._fastmath = fastmath
        self._parallel = parallel

    ####################################################################################################################

    _cnt = 0

    @classmethod
    def _get_unique_function_name(cls) -> str:

        name = f'__jit_f{cls._cnt}'

        cls._cnt = cls._cnt + 1

        return name

    ####################################################################################################################

    @classmethod
    def _inject_cpu_funct(cls, orig_funct: typing.Callable, new_funct: typing.Callable) -> None:

        name = orig_funct.__name__[: -4] + '_cpu'

        if name in globals():

            raise RuntimeError(f'Function {name} already declared')

        globals()[name] = new_funct

        orig_funct.__globals__.setdefault(name, new_funct)

    ####################################################################################################################

    @classmethod
    def _inject_gpu_funct(cls, orig_funct: typing.Callable, new_funct: typing.Callable) -> None:

        name = orig_funct.__name__[: -4] + '_gpu'

        if name in globals():

            raise RuntimeError(f'Function {name} already declared')

        globals()[name] = new_funct

        orig_funct.__globals__.setdefault(name, new_funct)

    ####################################################################################################################

    @classmethod
    def _compile_funct(cls, funct: typing.Callable, source: str, lineno: int, is_gpu: bool) -> typing.Callable:

        namespace = funct.__globals__

        jit_names = [name for name, value in namespace.items() if value is cls]

        package = sys.modules[__package__.split('.')[0]]

        module_names = [name for name, value in namespace.items() if value is package or value is sys.modules[__name__]]

        ################################################################################################################

        preprocessor = processor.Preprocessor(
            is_numba = GPU_OPTIMIZATION_AVAILABLE if is_gpu else CPU_OPTIMIZATION_AVAILABLE,
            is_gpu = is_gpu,
            jit_names = jit_names,
            module_names = module_names
        )

        tree = preprocessor.transform(source)

        name = cls._get_unique_function_name()

        tree.body[0].name = name

        tree.body[0].decorator_list = []

        ast.increment_lineno(tree, lineno - 1)

        ################################################################################################################

        exec(compile(tree, funct.__code__.co_filename, 'exec'), namespace)

        return namespace[name]

    ####################################################################################################################

    def __call__(self, funct: typing.Callable) -> typing.Any:

        if not self._kernel and not funct.__name__.endswith('_xpu'):

            raise RuntimeError(f'Function `{funct.__name__}` name must end with `_xpu`')

        ################################################################################################################
        # FRAME                                                                                                        #
        ################################################################################################################

        me = sys.modules[__name__]

        funct.__globals__['jit_module'] = me

        funct.__globals__['cuda_module'] = cu

        ################################################################################################################
        # SOURCE CODE                                                                                                  #
        ################################################################################################################

        lines, lineno = inspect.getsourcelines(funct)

        source = textwrap.dedent(''.join(lines))

        ################################################################################################################
        # NUMBA ON CPU                                                                                                 #
        ################################################################################################################

        funct_cpu = jit._compile_funct(funct, source, lineno, is_gpu = False)

        if not self._kernel:

            jit._inject_cpu_funct(funct, nb.njit(funct_cpu, inline = 'always' if self._inline else 'never', fastmath = self._fastmath, parallel = self._parallel) if CPU_OPTIMIZATION_AVAILABLE else funct_cpu)

        ################################################################################################################
        # NUMBA ON GPU                                                                                                 #
        ################################################################################################################

        funct_gpu = jit._compile_funct(funct, source, lineno, is_gpu = True) if GPU_OPTIMIZATION_AVAILABLE else dont_call

        if not self._kernel:

            jit._inject_gpu_funct(funct, cu.jit(funct_gpu, inline = self._inline, device = True) if GPU_OPTIMIZATION_AVAILABLE else dont_call)

        ################################################################################################################
        # KERNEL                                                                                                       #
        ################################################################################################################

        funct = Kernel(funct_cpu, funct_gpu, fastmath = self._fastmath, parallel = self._parallel) if self._kernel else dont_call

        ################################################################################################################

        return funct

########################################################################################################################
