Module decontamination.jit
==========================

This module provides an abstraction layer for Numba, enabling a single code to run on both CPU and GPU.

* | *Numba*
  | Open source JIT compiler
    (`documentation <https://numba.readthedocs.io/en/stable/>`_)

.. automodule:: decontamination.jit
   :members:

Kernel launches and data transfers
----------------------------------

Use ``kernel[use_gpu, threads_per_block, data_sizes](*args)``. For each of the
one to three dimensions, ``None`` or ``0`` selects a block width automatically.
The defaults are ``256``, ``(16, 16)`` and ``(8, 8, 4)``, subject to the limits of
the GPU and the compiled kernel. A zero data size skips the computation.

On GPU, a writable NumPy array passed directly to a kernel is copied back
after the launch. Passing the same array twice shares a single GPU copy.
Two distinct writable views with overlapping memory raise ``ValueError``.
Use ``device_array_from`` to keep an input on the GPU between calls.
Call ``copy_to_host()`` to retrieve a device result. A device array allocated
on one backend cannot be reused on the other.

Inside a decorated function, ``jit.is_cpu`` and ``jit.is_gpu`` select the
implementation at compilation time. In a parallel CPU kernel, ``jit.prange``
uses Numba's parallel loop. It behaves like ``range`` on GPU and without JIT.

Example (new syntax)
--------------------

.. code-block:: python

    @jit()
    def foo_xpu(a, b):

        return a + b

    @jit(kernel = True, parallel = True)
    def foo_kernel(result, a, b):

        if jit.is_gpu:

            ####################################################################
            # GPU CODE                                                         #
            ####################################################################

            i = jit.grid(1)
            if i < result.shape[0]:

                result[i] = foo_xpu(a[i], b[i])

            ####################################################################

        else:

            ####################################################################
            # CPU CODE                                                         #
            ####################################################################

            for i in nb.prange(result.shape[0]):

                result[i] = foo_xpu(a[i], b[i])

            ####################################################################

    use_gpu = True
    threads_per_block = 32

    A = np.random.randn(100_000).astype(np.float32)
    B = np.random.randn(100_000).astype(np.float32)

    result = device_array_empty(100_000, dtype = np.float32)

    foo_kernel[use_gpu, threads_per_block, result.shape[0]](result, A, B)

    print(result.copy_to_host())

Example (alt. syntax)
---------------------

.. code-block:: python

    @jit()
    def foo_xpu(a, b):

        return a + b

    @jit(kernel = True, parallel = True)
    def foo_kernel(result, a, b):

        ########################################################################
        # !--BEGIN-GPU--

        i = jit.grid(1)
        if i < result.shape[0]:

            result[i] = foo_xpu(a[i], b[i])

        # !--END-GPU--
        ########################################################################
        # !--BEGIN-CPU--

        for i in nb.prange(result.shape[0]):

            result[i] = foo_xpu(a[i], b[i])

        # !--END-CPU--
        ########################################################################

    use_gpu = True
    threads_per_block = 32

    A = np.random.randn(100_000).astype(np.float32)
    B = np.random.randn(100_000).astype(np.float32)

    result = device_array_empty(100_000, dtype = np.float32)

    foo_kernel[use_gpu, threads_per_block, result.shape[0]](result, A, B)

    print(result.copy_to_host())
