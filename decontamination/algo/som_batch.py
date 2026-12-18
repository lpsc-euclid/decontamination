# -*- coding: utf-8 -*-
########################################################################################################################
# author: Jérôme ODIER <jerome.odier@lpsc.in2p3.fr>
#         Gaël ALGUERO <gael.alguero@lpsc.in2p3.fr>
#         Juan MACIAS-PEREZ <juan.macias-perez@lpsc.in2p3.fr>
# license: CeCILL-C
########################################################################################################################

from __future__ import annotations

########################################################################################################################

import gc
import math
import tqdm
import typing

import numpy as np
import numba as nb

from ..logging import logger
from .. import jit, DeviceArray, device_array_from, device_array_empty, device_array_zeros

from . import som_abstract, square_distance_xpu, asymptotic_decay_cpu, asymptotic_decay_gpu

from .som_abstract import _find_bmu_xpu

########################################################################################################################

FLOAT_EPS = 1.0e-12

########################################################################################################################

# noinspection PyPep8Naming
class SOM_Batch(som_abstract.SOM_Abstract):

    """
    Self Organizing Maps (standard batch implementation) with constant memory usage.

    .. note::
        A rule of thumb to set the size of the grid for a dimensionality reduction task is that it should contain :math:`5\\sqrt{N}` neurons where N is the number of samples in the dataset to analyze.

    Parameters
    ----------
    m : int
        Number of neuron rows.
    n : int
        Number of neuron columns.
    dim : int
        Dimensionality of the input data.
    dtype : typing.Type[np.float32 | np.float64 | float | np.int32 | np.int64 | int], default:  **np.float32**
        Neural network data type, either **np.float32** or **np.float64**.
    topology : str, default: **None** ≡ **'hexagonal'**
        Neural network topology, either **'square'** or **'hexagonal'**.
    sigma : float, default: default: **None** ≡ :math:`\\mathrm{max}(m,n)/2`
        Starting value of the neighborhood radius.
    """

    __MODE__ = 'batch'

    ####################################################################################################################

    def __init__(self, m: int, n: int, dim: int, dtype: typing.Type[np.float32 | np.float64 | float | np.int32 | np.int64 | int] = np.float32, topology: typing.Optional[str] = None, sigma: float = None):

        ################################################################################################################

        super().__init__(m, n, dim, dtype, topology)

        ################################################################################################################

        self._sigma = max(m, n) / 2.0 if sigma is None else float(sigma)

        ################################################################################################################

        self._n_epochs = 0

        self._n_vectors = 0

        ################################################################################################################

        self._header_extra = {
            'mode': '__MODE__',
            ##
            'sigma': '_sigma',
            'n_epochs': '_n_epochs',
            'n_vectors': '_n_vectors',
        }

    ####################################################################################################################

    @property
    def sigma(self) -> float:

        """Starting value of the neighborhood radius."""

        return self._sigma

    ####################################################################################################################

    def _new_accumulators(self) -> typing.Tuple[DeviceArray, DeviceArray]:

        mn = self._m * self._n

        ################################################################################################################
        # USE THE SAME REDUCTION ORDER ON CPU AND GPU, WITH AT MOST 2^20 EXTRA ELEMENTS                                #
        ################################################################################################################

        n_parts = max(1, min(256, 1_048_576 // (mn * (self._dim + 1))))

        ################################################################################################################

        numerator = device_array_zeros(shape = (mn, self._dim, n_parts), dtype = self._dtype)

        denominator = device_array_zeros(shape = (mn, n_parts), dtype = self._dtype)

        return numerator, denominator

    ####################################################################################################################

    def _normalize(self, numerator: DeviceArray, denominator: DeviceArray, count: int) -> np.ndarray:

        if count == 0:

            return np.zeros_like(self._weights)

        ################################################################################################################

        if denominator.shape[1] == 1:

            numerator_host = numerator.copy_to_host()[:, :, 0]

            denominator_host = denominator.copy_to_host()

        else:

            numerator_host = np.sum(numerator.copy_to_host(), axis = 2)

            denominator_host = np.sum(denominator.copy_to_host(), axis = 1, keepdims = True)

        ################################################################################################################

        return np.divide(
            numerator_host,
            denominator_host,
            out = np.zeros_like(numerator_host),
            where = denominator_host > FLOAT_EPS
        )

    ####################################################################################################################

    def _train_step(self, numerator: DeviceArray, denominator: DeviceArray, weights: DeviceArray, topography: DeviceArray, vectors: np.ndarray, density: typing.Optional[np.ndarray], cur_epoch: typing.Optional[int], cur_vector: int, enable_gpu: bool, threads_per_blocks: typing.Optional[int]) -> None:

        count = vectors.shape[0]

        mn = self._m * self._n

        ################################################################################################################

        vectors_device = device_array_from(np.ascontiguousarray(vectors, dtype = self._dtype))

        density_device = device_array_from(np.ascontiguousarray(density, dtype = self._dtype) if density is not None else np.ones(count, dtype = self._dtype))

        ################################################################################################################

        winners = device_array_empty(shape = count, dtype = np.int32)

        inv_2sigma2 = device_array_empty(shape = count, dtype = np.float64)

        ################################################################################################################
        # ONE WINNER AND ONE NEIGHBORHOOD RADIUS PER VECTOR                                                            #
        ################################################################################################################

        SOM_Batch._train_step1_kernel[enable_gpu, threads_per_blocks, count](
            winners,
            inv_2sigma2,
            weights,
            vectors_device,
            density_device,
            cur_epoch if cur_epoch is not None else cur_vector,
            self._n_epochs if cur_epoch is not None else self._n_vectors,
            cur_epoch is not None,
            self._dtype(self._sigma),
            mn
        )

        ################################################################################################################
        # ONE PAIR OF ACCUMULATORS PER NEURON AND PARTITION                                                            #
        ################################################################################################################

        n_parts = denominator.shape[1]

        SOM_Batch._train_step2_kernel[enable_gpu, threads_per_blocks, mn * n_parts](
            numerator,
            denominator,
            topography,
            vectors_device,
            density_device,
            winners,
            inv_2sigma2,
            cur_vector,
            mn,
            self._dim
        )

    ####################################################################################################################

    @staticmethod
    @jit(kernel = True, parallel = True)
    def _train_step1_kernel(winners: np.ndarray, inv_2sigma2: np.ndarray, weights: np.ndarray, vectors: np.ndarray, density: np.ndarray, cur_step: int, n_steps: int, by_epoch: bool, sigma0: float, mn: int) -> None:

        if jit.is_gpu:

            ############################################################################################################
            # GPU                                                                                                      #
            ############################################################################################################

            i = jit.grid(1)
            if i < vectors.shape[0]:

                step = cur_step if by_epoch else cur_step + i

                sigma = sigma0 * asymptotic_decay_gpu(step, n_steps)

                _train_step1_xpu(winners, inv_2sigma2, weights, vectors[i], density[i], sigma, mn, i)

            ############################################################################################################

        else:

            ############################################################################################################
            # CPU                                                                                                      #
            ############################################################################################################

            for i in nb.prange(vectors.shape[0]):

                step = cur_step if by_epoch else cur_step + i

                sigma = sigma0 * asymptotic_decay_cpu(step, n_steps)

                _train_step1_xpu(winners, inv_2sigma2, weights, vectors[i], density[i], sigma, mn, i)

    ####################################################################################################################

    @staticmethod
    @jit(kernel = True, parallel = True)
    def _train_step2_kernel(numerator: np.ndarray, denominator: np.ndarray, topography: np.ndarray, vectors: np.ndarray, density: np.ndarray, winners: np.ndarray, inv_2sigma2: np.ndarray, cur_vector: int, mn: int, dim: int) -> None:

        if jit.is_gpu:

            ############################################################################################################
            # GPU                                                                                                      #
            ############################################################################################################

            n_parts = denominator.shape[1]

            index = jit.grid(1)
            if index < mn * n_parts:

                i = index // n_parts

                start = index % n_parts

                _train_step2_xpu(numerator, denominator, topography, vectors, density, winners, inv_2sigma2, i, dim, cur_vector, start, n_parts)

            ############################################################################################################

        else:

            ############################################################################################################
            # CPU                                                                                                      #
            ############################################################################################################

            for i in nb.prange(mn):

                _train_step2_xpu(numerator, denominator, topography, vectors, density, winners, inv_2sigma2, i, dim, cur_vector, 0, 1)

    ####################################################################################################################

    def train(self, dataset: np.ndarray | typing.Callable, dataset_weights: typing.Optional[np.ndarray | typing.Callable] = None, n_epochs: typing.Optional[int] = None, n_vectors: typing.Optional[int] = None, use_best_epoch: bool = True, stop_quantization_error: typing.Optional[float] = None, stop_topographic_error: typing.Optional[float] = None, show_progress_bar: bool = False, enable_gpu: bool = True, threads_per_blocks: typing.Optional[int] = None) -> None:

        """
        Trains the neural network. Use either the "*number of epochs*" training method by specifying `n_epochs` (then :math:`e\\equiv 0\\dots\\{e_\\mathrm{tot}\\equiv\\mathrm{n\\_epochs}\\}-1`) or the "*number of vectors*" training method by specifying `n_vectors` (then :math:`e\\equiv 0\\dots\\{e_\\mathrm{tot}\\equiv\\mathrm{n\\_vectors}\\}-1`). A batch formulation of updating weights is implemented:

        .. math::
            c_i(x,w,e)\\equiv\\mathrm{bmu}(x_i,w(e))\\equiv\\underset{j}{\\mathrm{arg\\,min}}\\lVert x_i-w_j(e)\\rVert

        .. math::
            \\Theta_{ji}(x,w,e)\\equiv\\exp\\left(-\\frac{\\lVert j-c_i(x,w,e)\\rVert^2}{2\\sigma^2(e)}\\right)

        .. math::
            \\boxed{w_j(e+1)=\\frac{\\sum_{i=0}^{N-1}\\Theta_{ji}(x,w,e)\\cdot x_i}{\\sum_{i=0}^{N-1}\\Theta_{ji}(x,w,e)}}

        where :math:`j=0\\dots m\\times n-1`, at epoch :math:`e`, :math:`\\sigma(e)\\equiv\\sigma\\cdot\\frac{1}{1+2\\frac{e}{e_\\mathrm{tot}}}` is the neighborhood radius.

        Parameters
        ----------
        dataset : np.ndarray | typing.Callable
            Training dataset array of shape :math:`(N_\\mathrm{samples},\\mathrm{dim})` or generator builder.
        dataset_weights : np.ndarray | typing.Callable, default: **None**
            Training dataset weight array of shape :math:`(N_\\mathrm{samples},)` or generator builder.
        n_epochs : int, default: **None**
            Optional number of epochs to train for.
        n_vectors : int, default: **None**
            Optional number of vectors to train for.
        use_best_epoch : bool, default: **True**
            If **True**, keep the weights from the epoch with the lowest quantization error instead of the last epoch.
        stop_quantization_error : float, default: **None**
            Stops training if quantization_error < stop_quantization_error.
        stop_topographic_error : float, default: **None**
            Stops training if topographic_error < stop_topographic_error.
        show_progress_bar : bool, default: **False**
            Specifies whether to display a progress bar.
        enable_gpu : bool, default: **True**
            If available, run on GPU rather than CPU.
        threads_per_blocks : int, default: **None** ≡ automatic
            Number of GPU threads per blocks.
        """

        if stop_quantization_error is None:
            stop_quantization_error = -1.0e6

        if stop_topographic_error is None:
            stop_topographic_error = -1.0e6

        ################################################################################################################

        self._n_epochs = n_epochs

        self._n_vectors = n_vectors

        topography = device_array_from(self._topography)

        if not (n_epochs is None) and (n_vectors is None):

            ############################################################################################################
            # TRAINING BY NUMBER OF EPOCHS                                                                             #
            ############################################################################################################

            self._history = np.empty((n_epochs, self._m * self._n, self._dim), dtype = self._dtype)

            self._quantization_errors = np.full(n_epochs, np.nan, dtype = np.float64)

            self._topographic_errors = np.full(n_epochs, np.nan, dtype = np.float64)

            ############################################################################################################

            for cur_epoch in tqdm.trange(n_epochs, disable = not show_progress_bar):

                ########################################################################################################

                cur_vector = 0

                weights = device_array_from(self._weights)

                numerator, denominator = self._new_accumulators()

                ########################################################################################################

                for vectors_chunk, weight_chunk in self._dataset_batches(dataset, dataset_weights, False):

                    self._train_step(
                        numerator,
                        denominator,
                        weights,
                        topography,
                        vectors_chunk,
                        weight_chunk,
                        cur_epoch,
                        cur_vector,
                        enable_gpu,
                        threads_per_blocks
                    )

                    cur_vector += vectors_chunk.shape[0]

                gc.collect()

                ########################################################################################################

                self._weights[:] = self._history[cur_epoch] = self._normalize(numerator, denominator, cur_vector)

                ########################################################################################################

                errors = self.compute_errors(dataset, dataset_weights, show_progress_bar = False, enable_gpu = enable_gpu, threads_per_blocks = threads_per_blocks)

                self._quantization_errors[cur_epoch] = errors[0]
                self._topographic_errors[cur_epoch] = errors[1]

                if errors[0] <= stop_quantization_error\
                   and                                 \
                   errors[1] <= stop_topographic_error:

                    logger.info('Stopping at epoch #{}.'.format(cur_epoch))

                    break

            ############################################################################################################

        elif (n_epochs is None) and not (n_vectors is None):

            cur_vector = 0

            ############################################################################################################
            # TRAINING BY NUMBER OF VECTORS                                                                            #
            ############################################################################################################

            self._history = np.empty((1, self._m * self._n, self._dim), dtype = self._dtype)

            self._quantization_errors = np.zeros(1, dtype = np.float64)

            self._topographic_errors = np.zeros(1, dtype = np.float64)

            ############################################################################################################

            weights = device_array_from(self._weights)

            numerator, denominator = self._new_accumulators()

            ############################################################################################################

            progress_bar = tqdm.tqdm(total = n_vectors, disable = not show_progress_bar)

            for vectors_chunk, weight_chunk in self._dataset_batches(dataset, dataset_weights, False):

                count = min(vectors_chunk.shape[0], n_vectors - cur_vector)

                if count == 0:

                    break

                self._train_step(
                    numerator,
                    denominator,
                    weights,
                    topography,
                    vectors_chunk[0: count],
                    weight_chunk[0: count] if weight_chunk is not None else None,
                    None,
                    cur_vector,
                    enable_gpu,
                    threads_per_blocks
                )

                cur_vector += count

                progress_bar.update(count)

                if cur_vector >= n_vectors:

                    break

            gc.collect()

            ############################################################################################################

            self._weights[:] = self._history[0] = self._normalize(numerator, denominator, cur_vector)

            ############################################################################################################

            errors = self.compute_errors(dataset, dataset_weights, show_progress_bar = False, enable_gpu = enable_gpu, threads_per_blocks = threads_per_blocks)

            self._quantization_errors[0] = errors[0]
            self._topographic_errors[0] = errors[1]

            ############################################################################################################

        else:

            raise ValueError('Invalid training method, specify either `n_epochs` or `n_vectors`')

        ################################################################################################################

        if use_best_epoch:

            self._weights[:] = self._history[np.nanargmin(self._quantization_errors)]

########################################################################################################################

@jit(inline = True)
def _train_step1_xpu(winners: np.ndarray, inv_2sigma2: np.ndarray, weights: np.ndarray, vector: np.ndarray, density: float, sigma: float, mn: int, i: int) -> None:

    if sigma < FLOAT_EPS:
        sigma = FLOAT_EPS

    inv_2sigma2[i] = 1.0 / (2.0 * sigma * sigma)

    winners[i] = _find_bmu_xpu(weights, vector, mn, -1) if density > 0.0 else -1

########################################################################################################################

@jit(fastmath = True)
def _train_step2_xpu(numerator: np.ndarray, denominator: np.ndarray, topography: np.ndarray, vectors: np.ndarray, density: np.ndarray, winners: np.ndarray, inv_2sigma2: np.ndarray, i: int, dim: int, cur_vector: int, start: int, stride: int) -> None:

    for j in range(start, vectors.shape[0], stride):

        if winners[j] < 0:

            continue

        ################################################################################################################

        bmu = topography[winners[j]]

        neighborhood_i = density[j] * math.exp(-square_distance_xpu(topography[i], bmu) * inv_2sigma2[j])

        ################################################################################################################

        # Keep the same partition for each vector across generator boundaries.
        part = (cur_vector + j) % denominator.shape[1]

        for k in range(dim):

            numerator[i, k, part] += numerator.dtype.type(neighborhood_i * vectors[j, k])

        denominator[i, part] += denominator.dtype.type(neighborhood_i)

########################################################################################################################
