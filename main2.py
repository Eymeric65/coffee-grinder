import jax
import jax.numpy as jnp
from jax import jit, vmap
import tqdm
import itertools
import sys

from brute_force import brute_force_double_stage  # Import your original function here

import os

os.environ["JAX_ENABLE_X64"] = "True"

# ---- Helper: Generate full parameter grid lazily as batches ----
def parameter_grid_batches(params, batch_size):
    """Yield batches of flattened parameter combinations."""
    grid_shapes = [p.shape[0] for p in params]
    total_points = jnp.prod(jnp.array(grid_shapes, dtype=jnp.int64))

    # Generator over all index combinations
    all_indices = itertools.product(*[range(s) for s in grid_shapes])

    batch = []
    for idx in all_indices:
        point = [params[dim][idx[dim]] for dim in range(len(params))]
        batch.append(point)
        if len(batch) == batch_size:
            yield jnp.stack(batch, axis=1)  # Convert list-of-lists to shape (num_params, batch_size)
            batch = []

    if batch:
        yield jnp.stack(batch, axis=1)

# ---- JIT-compiled batch scorer ----
@jit
def score_batch(batch, max_tensile_stress, target_ratio, output_torque):
    """Run brute_force_double_stage over a whole batch."""
    # Unpack each parameter
    ns_1, np_1, np_2, pn_1, pn_2, h_1, h_2, m = batch

    return vmap(
        lambda a, b, c, d, e, f, g, h: brute_force_double_stage(
            a, b, c, d, e, f, g, h, max_tensile_stress, target_ratio, output_torque
        )
    )(ns_1, np_1, np_2, pn_1, pn_2, h_1, h_2, m)

# ---- Main ----
def main():
    print(jax.devices())

    # Define parameter ranges
    ns_1 = jnp.arange(10, 100)
    np_1 = jnp.arange(10, 100)
    np_2 = jnp.arange(10, 100)
    pn_1 = jnp.arange(3, 6)
    pn_2 = jnp.arange(3, 6)
    h_1 = jnp.arange(5, 15, 0.3)
    h_2 = jnp.arange(5, 15, 0.3)
    m = jnp.arange(0.8, 3, 0.1)

    max_tensile_stress = 30e6
    target_ratio = 1 / 81
    output_torque = 20

    batch_size = 1_000  # Adjust this if you OOM (try 50k if needed)

    parameter = [ns_1, np_1, np_2, pn_1, pn_2, h_1, h_2, m]
    total_size = int(jnp.prod(jnp.array([len(p) for p in parameter])))

    print(f"Total design points: {total_size}")
    print(f"Processing in batches of {batch_size}...")

    best_score = 1e9
    best_match = None
    processed = 0

    for batch in tqdm.tqdm(parameter_grid_batches(parameter, batch_size), total=total_size // batch_size + 1, desc="Batches"):
        scores = score_batch(batch, max_tensile_stress, target_ratio, output_torque)

        min_idx = jnp.argmin(scores)
        min_score = scores[min_idx]

        if min_score < best_score:
            best_score = min_score
            best_match = batch[:, min_idx]  # Select the best point from the batch

        processed += batch.shape[1]

    print(f"\nBest design point: {best_match}")
    print(f"Best score: {best_score}")
    print(f"Total processed points: {processed} / {total_size}")

    best_match = [x[0] for x in best_match]  # Convert from JAX DeviceArray to Python float

    ns_1, np_1, np_2, pn_1, pn_2, h_1, h_2, m = best_match

    nr = ns_1 + 2 * np_1
    ns_2 = nr - 2 * np_2

    ratio = (ns_1 / np_1) * (ns_2 / np_2)
    print(f"Resulting ratio: {ratio} (target: {target_ratio})")
    print(f"Number of teeth stage 1: {ns_1}, pinion 1: {np_1}, planets 1: {pn_1}")
    print(f"Number of teeth stage 2: {ns_2}, pinion 2: {np_2}, planets 2: {pn_2}")
    print(f"Module: {m}, Height stage 1: {h_1}, Height stage 2: {h_2}")

if __name__ == "__main__":
    main()
