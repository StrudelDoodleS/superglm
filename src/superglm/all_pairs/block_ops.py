"""Vectorised arithmetic on 16-double blocks via Numba LLVM intrinsics.

Every kernel array stores blocks of 16 float64 lanes (one per vector). Numba compiles fixed
16-wide loops as scalar code unless process-wide SLP vectorisation is enabled; emitting LLVM
vector instructions directly guarantees vectorised code on every CPU regardless of that switch.
:func:`scatter` and :func:`gather` keep their working block in registers across the index loop.

Method: ``numba.extending.intrinsic`` emitting llvmlite IR with strict IEEE float64 addition and
multiplication in written order (no reassociation, no FMA), keeping results bit-identical across
processors.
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
    # Scalar alignment only: caller arrays need not start on a vector boundary.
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


def _emitted(kinds, body):
    """Build a void Numba intrinsic signature and codegen callback from ``body``."""

    def codegen(context, builder, signature, arguments):
        body(builder, *arguments)
        return context.get_dummy_value()

    return types.void(*kinds), codegen


@intrinsic
def _scatter(typingctx, table, indices, index, count, block):
    """Emit ``table[indices[j]] += block`` for ``j < count``; ``index`` supplies only the index dtype."""

    def body(builder, table, indices, index, count, block):
        value = _load_block(builder, block)

        def add_to_row(address, carried):
            _store_block(builder, builder.fadd(_load_block(builder, address), value), address)
            return carried

        _for_each_row(builder, table, indices, index.type, count, _INT64(0), add_to_row)

    return _emitted((types.int64, types.int64, index, types.int64, types.int64), body)


@intrinsic
def _gather(typingctx, table, indices, index, count, start, block):
    """Emit ``block += start + sum(table[indices[j]])`` for ``j < count``."""

    def body(builder, table, indices, index, count, start, block):
        def add_row(address, carried):
            return builder.fadd(carried, _load_block(builder, address))

        first = _load_block(builder, start)
        total = _for_each_row(builder, table, indices, index.type, count, first, add_row)
        _store_block(builder, builder.fadd(_load_block(builder, block), total), block)

    return _emitted((types.int64, types.int64, index, *[types.int64] * 3), body)


@intrinsic
def _add_scaled(typingctx, target, weight, source):
    """``target += weight * source`` for the blocks at two addresses."""

    def body(builder, target, weight, source):
        term = builder.fmul(_spread(builder, weight), _load_block(builder, source))
        _store_block(builder, builder.fadd(_load_block(builder, target), term), target)

    return _emitted((types.int64, types.float64, types.int64), body)


@intrinsic
def _copy(typingctx, target, source):
    """``target = source`` for the blocks at two addresses."""

    def body(builder, target, source):
        _store_block(builder, _load_block(builder, source), target)

    return _emitted((types.int64, types.int64), body)


@intrinsic
def _clear(typingctx, target):
    """Zero in every place of the block at an address."""

    def body(builder, target):
        _store_block(builder, ir.Constant(_VECTOR, [0.0] * BLOCK), target)

    return _emitted((types.int64,), body)


@intrinsic
def _prefetch(typingctx, address):
    """Ask for the cache line at ``address``; never faults, so any address may be given."""

    def body(builder, address):
        byte, flag = ir.IntType(8).as_pointer(), ir.IntType(32)
        kind = ir.FunctionType(ir.VoidType(), [byte, flag, flag, flag])
        hint = builder.module.declare_intrinsic("llvm.prefetch", [byte], kind)
        # For reading, kept in every cache level, data rather than instructions.
        builder.call(hint, [builder.inttoptr(address, byte), flag(0), flag(3), flag(1)])

    return _emitted((types.int64,), body)


# Numba injects typingctx into intrinsics automatically, which the type checker cannot see.


@register_jitable
def scatter(table, indices, first, last, blocks, i):
    """``table[k] += blocks[i]`` for ``k`` in ``indices[first:last]``."""
    _scatter(  # ty: ignore[missing-argument]
        table.ctypes.data,
        indices.ctypes.data + first * indices.itemsize,
        indices.dtype.type(0),
        last - first,
        blocks.ctypes.data + i * BLOCK_BYTES,
    )


@register_jitable
def gather(table, indices, first, last, start, blocks, i):
    """``blocks[i] += start[0] + sum of table[k]``, ``k`` in ``indices[first:last]``."""
    _gather(  # ty: ignore[missing-argument]
        table.ctypes.data,
        indices.ctypes.data + first * indices.itemsize,
        indices.dtype.type(0),
        last - first,
        start.ctypes.data,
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
    for i in range(first, last):
        _clear(blocks.ctypes.data + i * BLOCK_BYTES)  # ty: ignore[missing-argument]


@register_jitable
def copy(target, i, source, j):
    """``target[i] = source[j]``."""
    _copy(target.ctypes.data + i * BLOCK_BYTES, source.ctypes.data + j * BLOCK_BYTES)  # ty: ignore[missing-argument]


@register_jitable
def add_scaled(target, i, weight, source, j):
    """``target[i] += weight * source[j]``."""
    _add_scaled(target.ctypes.data + i * BLOCK_BYTES, weight, source.ctypes.data + j * BLOCK_BYTES)  # ty: ignore[missing-argument]


@register_jitable
def add(target, i, source, j):
    """``target[i] += source[j]``."""
    add_scaled(target, i, 1.0, source, j)


@register_jitable
def add_range(target, i, source, j, count):
    """``target[i : i + count] += source[j : j + count]``."""
    for k in range(count):
        add(target, i + k, source, j + k)
