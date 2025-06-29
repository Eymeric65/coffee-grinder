import brute_force
import jax.numpy as jnp
from jax import jit,vmap,devices
import sys
import tqdm

import numpy as np

import os

import time



def main():

    os.environ["JAX_ENABLE_X64"] = "1"

    print(devices())

    # Example parameters for the double stage gear system
    ns_1 = np.arange(10,100,1)      # Number of teeth on the first stage gear
    np_1 = np.arange(10,100,1)      # Number of teeth on the first pinion
    np_2 = np.arange(10,100,1)      # Number of teeth on the second pinion
    pn_1 = np.arange(3,5)         # Number of planets in the first stage
    pn_2 = np.arange(3,5)         # Number of planets in the second stage
    h_1 = np.arange(3,5,1)*1e-2    # Height of the first stage gear
    h_2 = np.arange(3,5,1)*1e-2    # Height of the second stage gear
    m = np.arange(1,5,1)*1e-3     # Module of the gears
    max_tensile_stress = 30e6      # Maximum allowable tensile stress
    target_ratio = 1/81            # Target ratio for the gear system
    output_torque = 20.1             # Output torque of the gear system (Nm)

    # Batch size
    batch_size = int(1e7)
    print("max batch size:", sys.maxsize)



    best_score = 1e9
    best_match = None

    parameter=[ns_1, np_1, np_2, pn_1, pn_2, h_1, h_2, m]
    parameter = tuple([tuple(p) for p in parameter])  # Convert to tuples for immutability


    # print(f"Parameters: {parameter}")
    # exit()



    print(f"Generating batches of size {batch_size}")


    total_size=jnp.prod(jnp.array([len(p) for p in parameter]),dtype=jnp.int64)
    print(f"Total design points: {total_size}")

    # score = brute_force.jit_id_brute_force_double_stage(
    #     jnp.array([1]),
    #     parameter,
    #     max_tensile_stress,
    #     target_ratio,
    #     output_torque
    # )

    # print(f"Total score shape: {score}")
    # print(f"debug :{brute_force.arange_id(parameter,0)}")

    # exit()
    jit_arange_id = jit(brute_force.arange_id, static_argnums=(0))

    for i in tqdm.tqdm(range(0,total_size, batch_size)):
        
        score = brute_force.jit_id_brute_force_double_stage(
        jnp.arange(i,i+batch_size),
        parameter,
        max_tensile_stress,
        target_ratio,
        output_torque
    )
        
        # print(jnp.mean(score,axis=0))

        # Find the best score in the batch
        min_score = jnp.argmin(score)

        print(jnp.mean(score), jnp.min(score), jnp.max(score))

        if score[min_score] < best_score:
            best_score = score[min_score]


            best_match = jit_arange_id(parameter, min_score+i)

        

    print(f"Best design point: {best_match}")
    print(f"Best score: {best_score}")



if __name__ == "__main__":
    main()
