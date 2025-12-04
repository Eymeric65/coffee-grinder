
def get_Y (
        tooth_number: int,
):
    """
    Returns the Lewis factor Y for a given number of teeth.
    
    Args:
        tooth_number (int): The number of teeth on the gear.
        
    Returns:
        float: The Lewis factor Y."""
    
    return  0.39 - 2.16 / tooth_number

def get_tensile_stress(
        m: float,
        h: float,
        ns: int,
        force: float,
):
    """
    Calculate the tensile stress for a gear based on its module, height, and number of teeth.
    
    Args:
        m (float): Module of the gear.
        h (float): Height of the gear.
        ns (int): Number of teeth on the gear.
        force (float): Force applied to the gear.
        
    Returns:
        float: Tensile stress of the gear."""
    
    return force / (get_Y(ns)* m * h )


import numpy as np
from itertools import product, islice

def batch_generator(param_ranges, batch_size):
    """
    Generate batches of design points from parameter ranges.

    Args:
        param_ranges (list of arrays): Each array corresponds to possible values for one design parameter.
        batch_size (int): Number of design points per batch.

    Yields:
        np.ndarray: A batch of design points (shape: [batch_size, num_parameters])
    """
    # Total cartesian product iterator
    full_space_iter = product(*param_ranges)


    while True:
        batch = list(islice(full_space_iter, batch_size))
        if not batch:
            break
        # Convert directly to numpy array for performance
        yield np.array(batch).T

import jax.numpy as jnp
from jax import jit, vmap

def brute_force_double_stage(
        ns_1: int,
        np_1: int,
        np_2: int,
        pn_1: int,
        pn_2: int,
        h_1:float,
        h_2:float,
        m: float, # end of brute force value
        max_tensile_stress: float,
        target_ratio: float,
        output_torque: float,
):
    """
    Perform the score of the double stage gear system following the different parameters.
    base function that will be passed to the brute force algorithm.

    The first stage is near the motor, the second stage is near the output.
    
    Args:
        ns_1 (int): Number of teeth on the first stage gear.
        np_1 (int): Number of teeth on the first pinion.
        np_2 (int): Number of teeth on the second pinion.
        pn_1 (int): Number of planet in the first stage.
        pn_2 (int): Number of planet in the second stage.
        h_1 (float): Height of the first stage gear.
        h_2 (float): Height of the second stage gear.
        m (float): Module of the gears.
        max_tensile_stress (float): Maximum allowable tensile stress.
        target_ratio (float): Target ratio for the gear system.
        output_torque (float): Output torque of the gear system.
        
    Returns:
        float: Score of the design point. 1e9 if the design point is not valid.
    """

    # Check for the validity of both stages.

    nr_1 = ns_1 + 2 * np_1
    nr_2 = nr_1 
    ns_2 = nr_2 - 2 * np_2

    # condition =[]

    # condition.append( jnp.mod(ns_1+nr_1,pn_1) == 0 )# Non-interference condition for first stage
    # condition.append( jnp.mod(ns_2+nr_2,pn_2) == 0 )# Non-interference condition for second stage

    # condition.append( pn_1 * np_1 > jnp.pi * (nr_1 - ns_1) )# Planetary number condition for first stage
    # condition.append( pn_2 * np_2 > jnp.pi * (nr_2 - ns_2) )# Planetary number condition for second stage

    r_1 = ns_1 / (ns_1 + nr_1) # Ratio of the first stage
    r_2 = ns_2 / (ns_2 + nr_2) # Ratio of the second stage

    # condition.append( r_1 * r_2 < target_ratio )# Ratio condition for both stages

    torque_on_c2 = output_torque # Torque on the first stage carrier, same as the torque on the second stage sun gear
    torque_on_r2 = torque_on_c2 * nr_2 / (ns_2 + nr_2) # Torque on the first stage ring gear, superior to the torque on the second stage sun gear
    torque_on_s2 = torque_on_c2 * r_2 # Torque on the first stage sun gear, same as the torque on the first stage carrier

    # condition.append( get_tensile_stress(m, h_2, nr_2, torque_on_r2/m/nr_2/pn_2 ) < max_tensile_stress )# Tensile stress condition for second stage ring gear
    # condition.append( get_tensile_stress(m, h_2, ns_2, torque_on_s2/m/ns_2/pn_2 ) < max_tensile_stress )# Tensile stress condition for second stage sun gear
    # condition.append( get_tensile_stress(m, h_2, np_2, torque_on_r2/m/np_2/pn_2 ) < max_tensile_stress )# Tensile stress condition for first stage planet gear

    torque_on_c1 = torque_on_s2
    torque_on_r1 = torque_on_c1 * nr_1 / (ns_1 + nr_1) # Torque on the first stage ring gear, superior to the torque on the second stage sun gear
    torque_on_s1 = torque_on_c1 * r_1 # Torque on the first stage sun gear, same as the torque on the first stage carrier

    # condition.append( get_tensile_stress(m, h_1, nr_1, torque_on_r1/m/nr_1/pn_1 ) < max_tensile_stress )# Tensile stress condition for second stage ring gear
    # condition.append( get_tensile_stress(m, h_1, ns_1, torque_on_s1/m/ns_1/pn_1 ) < max_tensile_stress )# Tensile stress condition for second stage sun gear
    # condition.append( get_tensile_stress(m, h_1, np_1, torque_on_r1/m/np_1/pn_1 ) < max_tensile_stress )# Tensile stress condition for first stage planet gear

    # Tensile stress checks
    stress_r2 = get_tensile_stress(m, h_2, nr_2, 2*torque_on_r2 / m / nr_2 / pn_2)
    stress_s2 = get_tensile_stress(m, h_2, ns_2, 2*torque_on_s2 / m / ns_2 / pn_2)
    stress_p2 = get_tensile_stress(m, h_2, np_2, 2*torque_on_r2 / m / np_2 / pn_2)

    stress_r1 = get_tensile_stress(m, h_1, nr_1, 2*torque_on_r1 / m / nr_1 / pn_1)
    stress_s1 = get_tensile_stress(m, h_1, ns_1, 2*torque_on_s1 / m / ns_1 / pn_1)
    stress_p1 = get_tensile_stress(m, h_1, np_1, 2*torque_on_r1 / m / np_1 / pn_1)
    
    # All conditions as a single chained boolean expression
    is_valid = (
        (ns_2 > 5) &
        (ns_1 > 5) &
        (np_2 > 5) &
        (np_1 > 5) &
        (jnp.mod(ns_1 + nr_1, pn_1) == 0) &
        (jnp.mod(ns_2 + nr_2, pn_2) == 0) &
        (jnp.sin(jnp.pi / pn_1) * (ns_1 + np_1) > np_1+2) & # Non-interference condition for first stage +2 for addendum
        (jnp.sin(jnp.pi / pn_2) * (ns_2 + np_2) > np_2+2) &
        (r_1 * r_2 < target_ratio) &
        (stress_r2 < max_tensile_stress) &
        (stress_s2 < max_tensile_stress) &
        (stress_p2 < max_tensile_stress) &
        (stress_r1 < max_tensile_stress) &
        (stress_s1 < max_tensile_stress) &
        (stress_p1 < max_tensile_stress)
    )

    score = (h_1 + h_2) * jnp.pi * (nr_1 * m)**2/4


    # is_valid_arr = jnp.array([
    #     (jnp.mod(ns_1 + nr_1, pn_1) == 0),
    #     (jnp.mod(ns_2 + nr_2, pn_2) == 0),
    #     (pn_1 * np_1 < jnp.pi * (nr_1 - ns_1)),
    #     (pn_2 * np_2 < jnp.pi * (nr_2 - ns_2)),
    #     (r_1 * r_2 < target_ratio),
    #     (stress_r2 < max_tensile_stress),
    #     (stress_s2 < max_tensile_stress),
    #     (stress_p2 < max_tensile_stress),
    #     (stress_r1 < max_tensile_stress),
    #     (stress_s1 < max_tensile_stress),
    #     (stress_p1 < max_tensile_stress),
    #     np_2
    # ])

    # return is_valid_arr


    # Final score (penalize invalid designs heavily)
    
    return jnp.where(is_valid, score, 1e9)

def brute_force_three_stage(
        ns_1: int,
        np_1: int,
        np_2: int,
        np_3: int,
        pn_1: int,
        pn_2: int,
        pn_3: int,
        h_1:float,
        h_2:float,
        h_3:float,
        m: float, # end of brute force value
        max_tensile_stress: float,
        target_ratio: float,
        output_torque: float,
):
    """
    Perform the score of the three stage gear system following the different parameters.
    base function that will be passed to the brute force algorithm.

    The first stage is near the motor, the third stage is near the output.
    
    Args:
        ns_1 (int): Number of teeth on the first stage gear.
        np_1 (int): Number of teeth on the first pinion.
        np_2 (int): Number of teeth on the second pinion.
        np_3 (int): Number of teeth on the third pinion.
        pn_1 (int): Number of planet in the first stage.
        pn_2 (int): Number of planet in the second stage.
        pn_3 (int): Number of planet in the third stage.
        h_1 (float): Height of the first stage gear.
        h_2 (float): Height of the second stage gear.
        h_3 (float): Height of the third stage gear.
        m (float): Module of the gears.
        max_tensile_stress (float): Maximum allowable tensile stress.
        target_ratio (float): Target ratio for the gear system.
        output_torque (float): Output torque of the gear system.
        
    Returns:
        float: Score of the design point. 1e9 if the design point is not valid.
    """

    # Check for the validity of three stages.

    nr_1 = ns_1 + 2 * np_1
    nr_2 = nr_1 
    ns_2 = nr_2 - 2 * np_2
    nr_3 = nr_2
    ns_3 = nr_3 - 2 * np_3

    r_1 = ns_1 / (ns_1 + nr_1) # Ratio of the first stage
    r_2 = ns_2 / (ns_2 + nr_2) # Ratio of the second stage
    r_3 = ns_3 / (ns_3 + nr_3) # Ratio of the third stage

    torque_on_c3 = output_torque 
    torque_on_r3 = torque_on_c3 * nr_3 / (ns_3 + nr_3) 
    torque_on_s3 = torque_on_c3 * r_3 

    torque_on_c2 = torque_on_s3 
    torque_on_r2 = torque_on_c2 * nr_2 / (ns_2 + nr_2) 
    torque_on_s2 = torque_on_c2 * r_2 

    torque_on_c1 = torque_on_s2
    torque_on_r1 = torque_on_c1 * nr_1 / (ns_1 + nr_1) 
    torque_on_s1 = torque_on_c1 * r_1 

    # Tensile stress checks
    stress_r2 = get_tensile_stress(m, h_2, nr_2, 2*torque_on_r2 / m / nr_2 / pn_2)
    stress_s2 = get_tensile_stress(m, h_2, ns_2, 2*torque_on_s2 / m / ns_2 / pn_2)
    stress_p2 = get_tensile_stress(m, h_2, np_2, 2*torque_on_r2 / m / np_2 / pn_2)

    stress_r1 = get_tensile_stress(m, h_1, nr_1, 2*torque_on_r1 / m / nr_1 / pn_1)
    stress_s1 = get_tensile_stress(m, h_1, ns_1, 2*torque_on_s1 / m / ns_1 / pn_1)
    stress_p1 = get_tensile_stress(m, h_1, np_1, 2*torque_on_r1 / m / np_1 / pn_1)
    
    stress_r3 = get_tensile_stress(m, h_3, nr_3, 2*torque_on_r3 / m / nr_3 / pn_3)
    stress_s3 = get_tensile_stress(m, h_3, ns_3, 2*torque_on_s3 / m / ns_3 / pn_3)
    stress_p3 = get_tensile_stress(m, h_3, np_3, 2*torque_on_r3 / m / np_3 / pn_3)
    # All conditions as a single chained boolean expression
    is_valid = (
        (ns_2 > 5) &
        (ns_1 > 5) &
        (np_2 > 5) &
        (np_1 > 5) &
        (ns_3 > 5) &
        (np_3 > 5) &
        (jnp.mod(ns_1 + nr_1, pn_1) == 0) &
        (jnp.mod(ns_2 + nr_2, pn_2) == 0) &
        (jnp.mod(ns_3 + nr_3, pn_3) == 0) &
        (jnp.sin(jnp.pi / pn_1) * (ns_1 + np_1) > np_1+2) & # Non-interference condition for first stage +2 for addendum
        (jnp.sin(jnp.pi / pn_2) * (ns_2 + np_2) > np_2+2) &
        (jnp.sin(jnp.pi / pn_3) * (ns_3 + np_3) > np_3+2) & # Non-interference condition for third stage
        (r_1 * r_2 * r_3 < target_ratio) &
        (stress_r2 < max_tensile_stress) &
        (stress_s2 < max_tensile_stress) &
        (stress_p2 < max_tensile_stress) &
        (stress_r1 < max_tensile_stress) &
        (stress_s1 < max_tensile_stress) &
        (stress_p1 < max_tensile_stress) &
        (stress_r3 < max_tensile_stress) &
        (stress_s3 < max_tensile_stress) &
        (stress_p3 < max_tensile_stress)
    )

    score = (h_1 + h_2 + h_3) * jnp.pi * (nr_1 * m)**2/4



    # Final score (penalize invalid designs heavily)
    
    return jnp.where(is_valid, score, 1e9)

def arange_id(arange_list,id):
    """
    Get the slice corresponding to the given id from a list of arange arrays.
    """
    arange_len = [len(a) for a in arange_list]

    ret = []

    for i in range(len(arange_list)):

        r = 0

        for j in range(len(arange_list[i])):

            r += arange_list[i][j] * (id % arange_len[i] == j)

        ret.append(r)

        id = id // arange_len[i]
    
    return ret

def id_brute_force_double_stage(
        id: int,
        parameters: tuple,
        max_tensile_stress: float,
        target_ratio: float,
        output_torque: float
):
    """
    Perform the brute force double stage gear system score based on an ID.
    
    Args:
        id (int): Unique identifier for the design point.
        ns_1, np_1, np_2, pn_1, pn_2, h_1, h_2, m (jnp.ndarray): Parameter arrays.
        max_tensile_stress (float): Maximum allowable tensile stress.
        target_ratio (float): Target ratio for the gear system.
        output_torque (float): Output torque of the gear system.
        
    Returns:
        float: Score of the design point. 1e9 if the design point is not valid.
    """
    
    
    return brute_force_double_stage(*arange_id(parameters,id), max_tensile_stress, target_ratio, output_torque)

def id_brute_force_three_stage(
        id: int,
        parameters: tuple,
        max_tensile_stress: float,
        target_ratio: float,
        output_torque: float
):
    """
    Perform the brute force double stage gear system score based on an ID.
    
    Args:
        id (int): Unique identifier for the design point.
        ns_1, np_1, np_2, pn_1, pn_2, h_1, h_2, m (jnp.ndarray): Parameter arrays.
        max_tensile_stress (float): Maximum allowable tensile stress.
        target_ratio (float): Target ratio for the gear system.
        output_torque (float): Output torque of the gear system.
        
    Returns:
        float: Score of the design point. 1e9 if the design point is not valid.
    """


    return brute_force_three_stage(*arange_id(parameters,id), max_tensile_stress, target_ratio, output_torque)

vmap_id_brute_force_double_stage = vmap(id_brute_force_double_stage, in_axes=(0, None, None, None, None))
jit_id_brute_force_double_stage = jit(vmap_id_brute_force_double_stage, static_argnums=(1, 2, 3, 4))

vmap_id_brute_force_three_stage = vmap(id_brute_force_three_stage, in_axes=(0, None, None, None, None))
jit_id_brute_force_three_stage = jit(vmap_id_brute_force_three_stage, static_argnums=(1, 2, 3, 4))
