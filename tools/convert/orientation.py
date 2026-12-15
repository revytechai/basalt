"""Which checkpoint tensors are stored [in, out] (the transpose of a torch Linear's [out, in]), per architecture.

A converter reads a 2-D projection as [out, in] unless its architecture lists it here; a listed one is transposed to
[out, in] on the way into the pack.  The tables mirror the Transpose operations of transformers'
conversion_mapping.py for the same native checkpoints (test_orientation.py checks them against a snapshot of that file's entries, in testdata/).
A square matrix gives no shape error when its orientation is wrong, so every family that ships [in, out] tensors
belongs here, not in a converter's own special cases.
"""

STORED_IN_OUT = {
    # transformers conversion_mapping "ergo": gate_kernel (hidden, num_experts) and the shared expert's
    # (in_features, out_features) up and down projections
    "ergo": frozenset({"feed_forward.gate_kernel", "feed_forward.shared_up_proj", "feed_forward.shared_down_proj"}),
}


def is_in_out(arch, key):
    """Whether the checkpoint stores tensor key (without its layers.N. prefix) of arch as [in, out]."""
    return key in STORED_IN_OUT.get(arch, frozenset())


def stored_shape(arch, key, model_shape):
    """The shape the checkpoint holds for a tensor whose model shape ([out, in] for a projection) is model_shape."""
    shape = tuple(model_shape)
    if not is_in_out(arch, key):
        return shape
    if len(shape) != 2:
        raise ValueError(f"{arch} {key}: listed as stored [in, out], so it must be 2-D, not {shape}")
    return tuple(reversed(shape))
