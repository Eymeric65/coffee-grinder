import brute_force
import jax.numpy as jnp
from jax import jit,vmap,devices
import sys
import tqdm

import numpy as np

import os

import time
import warnings


def check_value_at_edge(value, search_range, variable_name, tolerance=1e-9):
    """
    Check if a single value is at the edge of its search range.
    
    Parameters:
    - value: The value to check
    - search_range: Array or tuple representing the search range
    - variable_name: Name of the variable for warning message
    - tolerance: Tolerance for floating point comparison
    
    Returns:
    - bool: True if the value is at the edge, False otherwise
    """
    min_val = min(search_range)
    max_val = max(search_range)
    
    is_at_min_edge = abs(value - min_val) <= tolerance
    is_at_max_edge = abs(value - max_val) <= tolerance
    
    if is_at_min_edge:
        #warnings.warn(f"Variable '{variable_name}' is at the minimum edge of search space: {value} (min: {min_val})")
        return True
    elif is_at_max_edge:
        #warnings.warn(f"Variable '{variable_name}' is at the maximum edge of search space: {value} (max: {max_val})")
        return True
    
    return False


def check_best_match_at_edges(best_match, parameter_ranges, variable_names):
    """
    Check if any values in the best match are at the edges of their respective search spaces.
    
    Parameters:
    - best_match: List or array of the best parameter values
    - parameter_ranges: List of arrays/tuples representing the search ranges for each parameter
    - variable_names: List of variable names corresponding to each parameter
    
    Returns:
    - list: List of boolean values indicating which parameters are at edges
    """
    edge_flags = []
    
    if len(best_match) != len(parameter_ranges) or len(best_match) != len(variable_names):
        raise ValueError("Length mismatch between best_match, parameter_ranges, and variable_names")
    
    for i, (value, search_range, var_name) in enumerate(zip(best_match, parameter_ranges, variable_names)):
        is_at_edge = check_value_at_edge(value, search_range, var_name)
        edge_flags.append(is_at_edge)
    
    return edge_flags


def main():

    os.environ["JAX_ENABLE_X64"] = "1"

    print(devices())

    # Example parameters for the double stage gear system
    ns_1_s = np.arange(5,12,1)      # Number of teeth on the first sun gear
    np_1_s = np.arange(10,15,1)      # Number of teeth on the first planetary
    np_2_s = np.arange(10,15,1)      # Number of teeth on the second planetary
    np_3_s = np.arange(10,15,1)      # Number of teeth on the third planetary
    pn_1_s = np.arange(2,6)         # Number of planets in the first stage
    pn_2_s = np.arange(2,6)         # Number of planets in the second stage
    pn_3_s = np.arange(2,6)         # Number of planets in the third stage
    h_1_s = np.arange(2,10,1)*1e-3    # Height of the first stage gear
    h_2_s = np.arange(3,10,1)*1e-3    # Height of the second stage gear
    h_3_s = np.arange(30,50,1)*1e-3    # Height of the third stage gear
    m_s = np.arange(10,30,1)*1e-4     # Module of the gears
    max_tensile_stress = 30e6/1.5      # Maximum allowable tensile stress
    target_ratio = 1/81            # Target ratio for the gear system
    output_torque = 20.1             # Output torque of the gear system (Nm)

    # Batch size
    batch_size = int(5e6)
    print("max batch size:", sys.maxsize)

    best_score = 1e9
    best_match = None

    parameter=[ns_1_s, np_1_s, np_2_s, np_3_s, pn_1_s, pn_2_s, pn_3_s, h_1_s, h_2_s, h_3_s, m_s]
    parameter = tuple([tuple(p) for p in parameter])  # Convert to tuples for immutability


    print(f"Generating batches of size {batch_size}")

    total_size=jnp.prod(jnp.array([len(p) for p in parameter]),dtype=jnp.int64)

    print(f"Total design points: {total_size}")

    jit_arange_id = jit(brute_force.arange_id, static_argnums=(0))

    for i in tqdm.tqdm(range(0,total_size, batch_size)):
        
        score = brute_force.jit_id_brute_force_three_stage(
        jnp.arange(i,i+batch_size),
        parameter,
        max_tensile_stress,
        target_ratio,
        output_torque
    )
        
        # print(jnp.mean(score,axis=0))

        # Find the best score in the batch
        min_score = jnp.argmin(score)

        #print(jnp.mean(score), jnp.min(score), jnp.max(score))

        if score[min_score] < best_score:
            best_score = score[min_score]


            best_match = jit_arange_id(parameter, min_score+i)

        

    print(f"Best design point: {best_match}")
    print(f"Best score: {best_score}")

    best_match = [float(x) for x in best_match]  # Convert from JAX DeviceArray to Python float

    # Check if best match is at the edges of search space
    parameter_ranges = [ns_1_s, np_1_s, np_2_s, np_3_s, pn_1_s, pn_2_s, pn_3_s, h_1_s, h_2_s, h_3_s, m_s]
    variable_names = ['ns_1', 'np_1', 'np_2', 'np_3', 'pn_1', 'pn_2', 'pn_3', 'h_1', 'h_2', 'h_3', 'm']

    edge_flags = check_best_match_at_edges(best_match, parameter_ranges, variable_names)
    
    if any(edge_flags):
        print("\n⚠️  WARNING: Some parameters are at the edge of the search space!")
        print("Consider expanding the search ranges for better optimization.")
        for edge, name in zip(edge_flags, variable_names):
            if edge:
                print(f" - {name} is at the edge of its search space.")
    else:
        print("\n✓ All parameters are within the interior of the search space.")

    ns_1, np_1, np_2, np_3, pn_1, pn_2, pn_3, h_1, h_2, h_3, m = best_match



    nr = ns_1 + 2 * np_1
    ns_2 = nr - 2 * np_2
    ns_3 = nr - 2 * np_3

    r_1 = ns_1 / (ns_1 + nr) # Ratio of the first stage
    r_2 = ns_2 / (ns_2 + nr) # Ratio of the second stage
    r_3 = ns_3 / (ns_3 + nr) # Ratio of the third stage

    print(f"Resulting ratio: {r_1*r_2*r_3} (target: {target_ratio})")
    print(f"Ratio stage 1: {r_1}, stage 2: {r_2}, stage 3: {r_3}")
    print(f"Number of teeth in ring gear: {nr}")
    print(f"Number of teeth sun 1: {ns_1}, pinion 1: {np_1}, planets number 1: {pn_1}")
    print(f"Number of teeth sun 2: {ns_2}, pinion 2: {np_2}, planets number 2: {pn_2}")
    print(f"Number of teeth sun 3: {ns_3}, pinion 3: {np_3}, planets number 3: {pn_3}")
    print(f"Module: {m}, Height stage 1: {h_1}, Height stage 2: {h_2}, Height stage 3: {h_3}")



if __name__ == "__main__":
    main()
