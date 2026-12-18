# -*- coding: utf-8 -*-
########################################################################################################################
# author: Jérôme ODIER <jerome.odier@lpsc.in2p3.fr>
#         Gaël ALGUERO <gael.alguero@lpsc.in2p3.fr>
#         Juan MACIAS-PEREZ <juan.macias-perez@lpsc.in2p3.fr>
# license: CeCILL-C
########################################################################################################################

import re
import ast

########################################################################################################################

_CPU_CODE_RE = re.compile(re.escape('!--BEGIN-CPU--') + '.*?' + re.escape('!--END-CPU--'), flags = re.DOTALL)

_GPU_CODE_RE = re.compile(re.escape('!--BEGIN-GPU--') + '.*?' + re.escape('!--END-GPU--'), flags = re.DOTALL)

########################################################################################################################

_JIT_REPLACEMENTS = {
    'gpu': {
        'prange': 'range',
        'grid': 'cuda_module.grid',
        'local_empty': 'cuda_module.local.array',
        'shared_empty': 'cuda_module.shared.array',
        'syncthreads': 'cuda_module.syncthreads',
    },
    'cpu': {
        'prange': 'jit_module.nb.prange',
        'grid': 'jit_module.jit.grid',
        'local_empty': 'jit_module.np.empty',
        'shared_empty': 'jit_module.np.empty',
    },
    'python': {
        'prange': 'range',
        'grid': 'jit_module.jit.grid',
        'local_empty': 'jit_module.np.empty',
        'shared_empty': 'jit_module.np.empty',
    },
}

########################################################################################################################

def _ast_from_qualified_name(name: str) -> ast.expr:

    """Build an AST expression from a dotted name such as `jit_module.grid`."""

    parts = name.split('.')
    expression = ast.Name(id = parts[0], ctx = ast.Load())

    for part in parts[1:]:

        expression = ast.Attribute(value = expression, attr = part, ctx = ast.Load())

    return expression

########################################################################################################################

class Preprocessor(ast.NodeTransformer):

    """Specialize device branches, JIT primitives and calls to XPU functions."""

    ####################################################################################################################

    def __init__(self, is_numba: bool, is_gpu: bool, jit_names = (), module_names = ()):

        self.is_numba = is_numba

        self.is_gpu = is_gpu

        self._jit_names = {'jit', *jit_names}

        self._module_names = {'jit_module', 'decontamination', *module_names}

        self._replacements = _JIT_REPLACEMENTS['gpu' if is_gpu else 'cpu' if is_numba else 'python']

    ####################################################################################################################

    def _is_jit(self, node: ast.AST) -> bool:

        return (
            isinstance(node, ast.Name) and node.id in self._jit_names
            or
            isinstance(node, ast.Attribute) and node.attr == 'jit'
            and
            isinstance(node.value, ast.Name) and node.value.id in self._module_names
        )

    ####################################################################################################################

    def visit_If(self, node: ast.If) -> ast.AST:

        negated = isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not)

        test = node.test.operand if negated else node.test

        ################################################################################################################

        if isinstance(test, ast.Attribute) and test.attr in ('is_cpu', 'is_gpu') and self._is_jit(test.value):

            selected = (self.is_gpu == (test.attr == 'is_gpu')) != negated

            node.body = (node.body if selected else node.orelse) or [ast.Pass()]

            node.test = ast.Constant(value = True)

            node.orelse = []

        ################################################################################################################

        return self.generic_visit(node)

    ####################################################################################################################

    def visit_Call(self, node: ast.Call) -> ast.AST:

        if not self.is_gpu and isinstance(node.func, ast.Attribute) and node.func.attr == 'syncthreads' and self._is_jit(node.func.value):

            return ast.copy_location(ast.Constant(value = None), node)

        ################################################################################################################

        self.generic_visit(node)

        if isinstance(node.func, ast.Name) and node.func.id.endswith('_xpu'):

            suffix = '_gpu' if self.is_gpu else '_cpu'

            node.func = _ast_from_qualified_name(f'jit_module.{node.func.id[: -4]}{suffix}')

        return node

    ####################################################################################################################

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:

        if not self._is_jit(node.value):

            return self.generic_visit(node)

        ################################################################################################################

        if node.attr == 'is_cpu':

            return ast.Constant(value = not self.is_gpu)

        if node.attr == 'is_gpu':

            return ast.Constant(value = self.is_gpu)

        ################################################################################################################

        name = self._replacements.get(node.attr)

        if name is None:

            return self.generic_visit(node)

        return ast.copy_location(_ast_from_qualified_name(name), node)

    ####################################################################################################################

    def transform(self, source_code: str) -> ast.Module:

        if self.is_gpu:
            source_code = _CPU_CODE_RE.sub('', source_code)
        else:
            source_code = _GPU_CODE_RE.sub('', source_code)

        return ast.fix_missing_locations(self.visit(ast.parse(source_code)))

    ####################################################################################################################

    def process(self, source_code: str) -> str:

        return ast.unparse(self.transform(source_code))

########################################################################################################################
