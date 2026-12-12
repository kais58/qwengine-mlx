from functools import lru_cache
from importlib.resources import files

import mlx.core as mx


@lru_cache(maxsize=None)
def kernel(name, inputs, output):
    return mx.fast.metal_kernel(
        name=f"qwengine_{name}",
        input_names=list(inputs),
        output_names=[output] if isinstance(output, str) else list(output),
        source=files(__package__).joinpath(f"{name}.metal").read_text(),
    )
