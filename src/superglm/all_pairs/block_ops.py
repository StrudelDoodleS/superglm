"""Arithmetic on blocks of 16 numbers, as vector code.

Every array of the all-pairs kernel is a list of blocks, one number for each of 16 vectors.
Numba compiles a fixed inner loop of 16 to scalar instructions unless its superword vectoriser
is on, and that is a switch for the whole process. These functions emit LLVM vector instructions
instead, so they are vector code on every processor whatever the switch says; LLVM splits a
16-wide operation into the widths the processor has. :func:`scatter` and :func:`gather`, the
two loops that read the lists of keys, keep their block in registers throughout.

Method: ``numba.extending.intrinsic`` with IR from llvmlite. The operations are ordinary IEEE
additions and products in the order written: no reassociation and no fused multiply-add, so the results are the
same on every processor.
"""

from __future__ import annotations

import numpy as np
import numpy.random
from llvmlite import ir
from numba import types
from numba.extending import intrinsic, register_jitable

BLOCK = 16
BLOCK_BYTES = BLOCK * np.dtype(np.float64).itemsize

_INT64 = ir.IntType(64)
_DOUBLE = np.dtype(np.float64).itemsize
_VECTOR = ir.VectorType(ir.DoubleType(), BLOCK)


def _load(builder, address, kind, align: int):
    value = builder.load(builder.inttoptr(address, kind.as_pointer()))
    value.align = align
    return value


def _load_block(builder, address):
    # Aligned for one double only: a caller's array need not start on a vector boundary.
    return _load(builder, address, _VECTOR, _DOUBLE)


def _store_block(builder, value, address) -> None:
    builder.store(value, builder.inttoptr(address, _VECTOR.as_pointer())).align = _DOUBLE


def _spread(builder, value):
    """A block with ``value`` in every place."""
    single = builder.insert_element(ir.Constant(_VECTOR, ir.Undefined), value, ir.IntType(32)(0))
    places = ir.Constant(ir.VectorType(ir.IntType(32), BLOCK), [0] * BLOCK)
    return builder.shuffle_vector(single, ir.Constant(_VECTOR, ir.Undefined), places)


def _for_each_row(builder, table, indices, index_type, count, start, body):
    """Emit ``for j in range(count): carried = body(address of table[indices[j]], carried)``."""
    width = index_type.width // 8
    before = builder.block
    loop = builder.append_basic_block("rows")
    after = builder.append_basic_block("rows.end")
    builder.cbranch(builder.icmp_signed(">", count, _INT64(0)), loop, after)
    builder.position_at_end(loop)
    j = builder.phi(_INT64)
    j.add_incoming(_INT64(0), before)
    carried = builder.phi(start.type)
    carried.add_incoming(start, before)
    where = builder.add(indices, builder.mul(j, _INT64(width)))
    index = _load(builder, where, index_type, width)
    row = builder.zext(index, _INT64) if width < 8 else index
    new = body(builder.add(table, builder.mul(row, _INT64(BLOCK_BYTES))), carried)
    following = builder.add(j, _INT64(1))
    j.add_incoming(following, loop)
    carried.add_incoming(new, loop)
    builder.cbranch(builder.icmp_signed("<", following, count), loop, after)
    builder.position_at_end(after)
    result = builder.phi(start.type)
    result.add_incoming(start, before)
    result.add_incoming(new, loop)
    return result


@intrinsic
def _scatter(typingctx, table, indices, index, count, block):
    """Addresses of a table, an index list and a block; ``index`` only carries the list's type."""

    def codegen(context, builder, signature, arguments):
        table, indices, index, count, block = arguments
        value = _load_block(builder, block)

        def add_to_row(address, carried):
            _store_block(builder, builder.fadd(_load_block(builder, address), value), address)
            return carried

        _for_each_row(builder, table, indices, index.type, count, _INT64(0), add_to_row)
        return context.get_dummy_value()

    address = types.int64
    return types.void(address, address, index, types.int64, address), codegen


@intrinsic
def _gather(typingctx, table, indices, index, count, start, block):
    """As :func:`_scatter`, with the address of the block the sum starts from."""

    def codegen(context, builder, signature, arguments):
        table, indices, index, count, start, block = arguments

        def add_row(address, carried):
            return builder.fadd(carried, _load_block(builder, address))

        first = _load_block(builder, start)
        total = _for_each_row(builder, table, indices, index.type, count, first, add_row)
        _store_block(builder, builder.fadd(_load_block(builder, block), total), block)
        return context.get_dummy_value()

    address = types.int64
    return types.void(address, address, index, types.int64, address, address), codegen


@intrinsic
def _add_scaled(typingctx, target, weight, source):
    """``target += weight * source`` for the blocks at two addresses."""

    def codegen(context, builder, signature, arguments):
        target, weight, source = arguments
        weights = _spread(builder, weight)
        term = builder.fmul(weights, _load_block(builder, source))
        _store_block(builder, builder.fadd(_load_block(builder, target), term), target)
        return context.get_dummy_value()

    return types.void(types.int64, types.float64, types.int64), codegen


@intrinsic
def _add(typingctx, target, source):
    """``target += source`` for the blocks at two addresses."""

    def codegen(context, builder, signature, arguments):
        target, source = arguments
        total = builder.fadd(_load_block(builder, target), _load_block(builder, source))
        _store_block(builder, total, target)
        return context.get_dummy_value()

    return types.void(types.int64, types.int64), codegen


@intrinsic
def _copy(typingctx, target, source):
    """``target = source`` for the blocks at two addresses."""

    def codegen(context, builder, signature, arguments):
        _store_block(builder, _load_block(builder, arguments[1]), arguments[0])
        return context.get_dummy_value()

    return types.void(types.int64, types.int64), codegen


@intrinsic
def _scaled_difference(typingctx, target, scale, source, first, second):
    """``target = scale * (source - first - second)`` for the blocks at four addresses."""

    def codegen(context, builder, signature, arguments):
        target, scale, source, first, second = arguments
        value = builder.fsub(_load_block(builder, source), _load_block(builder, first))
        value = builder.fsub(value, _load_block(builder, second))
        _store_block(builder, builder.fmul(_spread(builder, scale), value), target)
        return context.get_dummy_value()

    address = types.int64
    return types.void(address, types.float64, address, address, address), codegen


@intrinsic
def _fill(typingctx, target, value):
    """Every number of the block at an address set to ``value``."""

    def codegen(context, builder, signature, arguments):
        _store_block(builder, _spread(builder, arguments[1]), arguments[0])
        return context.get_dummy_value()

    return types.void(types.int64, types.float64), codegen


@intrinsic
def _prefetch(typingctx, address):
    """Ask for the cache line at ``address``; never faults, so any address may be given."""

    def codegen(context, builder, signature, arguments):
        byte, flag = ir.IntType(8).as_pointer(), ir.IntType(32)
        kind = ir.FunctionType(ir.VoidType(), [byte, flag, flag, flag])
        hint = builder.module.declare_intrinsic("llvm.prefetch", [byte], kind)
        # For reading, kept in every cache level, data rather than instructions.
        builder.call(hint, [builder.inttoptr(arguments[0], byte), flag(0), flag(3), flag(1)])
        return context.get_dummy_value()

    return types.void(types.int64), codegen


# In the functions below the type checker misses the typing context, which Numba passes to an
# intrinsic itself: hence each ``ty: ignore``.


@register_jitable
def scatter(table, indices, first, count, blocks, i, shift=0):
    """``table[shift + k] += blocks[i]`` for ``k`` in ``indices[first : first + count]``."""
    _scatter(  # ty: ignore[missing-argument]
        table.ctypes.data + shift * BLOCK_BYTES,
        indices.ctypes.data + first * indices.itemsize,
        indices.dtype.type(0),
        count,
        blocks.ctypes.data + i * BLOCK_BYTES,
    )


@register_jitable
def gather(table, indices, first, count, start, j, blocks, i, shift=0):
    """``blocks[i] += start[j] + sum of table[shift + k]``, ``k`` in ``indices[first : first + count]``."""
    _gather(  # ty: ignore[missing-argument]
        table.ctypes.data + shift * BLOCK_BYTES,
        indices.ctypes.data + first * indices.itemsize,
        indices.dtype.type(0),
        count,
        start.ctypes.data + j * BLOCK_BYTES,
        blocks.ctypes.data + i * BLOCK_BYTES,
    )


@register_jitable
def fetch(blocks, i):
    """Bring ``blocks[i]`` into the cache ahead of its use; ``i`` may lie outside the array."""
    address = blocks.ctypes.data + i * BLOCK_BYTES
    _prefetch(address)  # ty: ignore[missing-argument]
    _prefetch(address + 64)


@register_jitable
def clear(blocks, first, last):
    """``blocks[first:last] = 0``."""
    address = blocks.ctypes.data
    for i in range(first, last):
        _fill(address + i * BLOCK_BYTES, 0.0)  # ty: ignore[missing-argument]


@register_jitable
def add(target, i, source, j):
    """``target[i] += source[j]``."""
    _add(target.ctypes.data + i * BLOCK_BYTES, source.ctypes.data + j * BLOCK_BYTES)  # ty: ignore[missing-argument]


@register_jitable
def copy(target, i, source, j):
    """``target[i] = source[j]``."""
    _copy(target.ctypes.data + i * BLOCK_BYTES, source.ctypes.data + j * BLOCK_BYTES)  # ty: ignore[missing-argument]


@register_jitable
def scaled_difference(target, i, scale, source, j, first, second):
    """``target[i] = scale * (source[j] - source[first] - source[second])``."""
    address = source.ctypes.data
    _scaled_difference(  # ty: ignore[missing-argument]
        target.ctypes.data + i * BLOCK_BYTES,
        scale,
        address + j * BLOCK_BYTES,
        address + first * BLOCK_BYTES,
        address + second * BLOCK_BYTES,
    )


@register_jitable
def add_scaled(target, i, weight, source, j):
    """``target[i] += weight * source[j]``."""
    _add_scaled(target.ctypes.data + i * BLOCK_BYTES, weight, source.ctypes.data + j * BLOCK_BYTES)  # ty: ignore[missing-argument]


@register_jitable
def add_range(target, i, source, j, count):
    """``target[i : i + count] += source[j : j + count]``."""
    to, of = target.ctypes.data + i * BLOCK_BYTES, source.ctypes.data + j * BLOCK_BYTES
    for k in range(count):
        _add(to + k * BLOCK_BYTES, of + k * BLOCK_BYTES)  # ty: ignore[missing-argument]
