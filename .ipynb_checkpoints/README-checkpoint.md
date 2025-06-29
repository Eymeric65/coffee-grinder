# Electrical coffee grinder

So the goal is to create the electrical coffee grinder.

## Requirement

Apparently from the documentation it requires 20Nm of torque.

Phillippe do 2 turn per second so the torque is :
$$
P = \tau \cdot \omega
$$

Where:

* $P$ is the power in **watts (W)**
* $\tau$ is the torque in **newton-meters (Nm)**
* $\omega$ is the angular velocity in **radians per second (rad/s)**


Given:

* Torque $\tau = 20 \, \text{Nm}$
* Speed = 2 turns per second

Convert turns per second to radians per second:

$$
\omega = 2 \cdot 2\pi = 4\pi \approx 12.57 \, \text{rad/s}
$$

It results in a power of **251 watts**

## Solution type

mainly it can be solve by two means :
- BLDC high torque low speed
- BLDC low torque high speed
- Brushed motor, hight speed low torque

### BLDC high torque low speed 

**Pros :**
- Low noise
- High efficiency
- High running time

**Cons :**
- The highest price
- Need electronics

### BLDC low torque high speed 

**Pros :**
- High efficiency
- High running time
- Best power/size ratio

**Cons :**
- Medium price
- Need electronics

### Brushed motor, hight speed low torque

**Pros :**
- No electronics
- Cheapest
- Bulky

**Cons :**
- Low efficiency
- High noise

## Solution choosen 

I choose an BLDC motor of 300W now let's design gear to withstand this. I want to try epicycloidal and cycloidal gear.

**Motor kv :** 380kv 
**Power rating :** 381W
**Continuous current :** 17.2A

In theory we need to have 250W so with 0.8 efficiency we need to aim for 330W.
So if we aim for 13A, we get 25V.
In the end we will reach 9500RPM.

Two turn per second mean we need to reduce 80 times.
In the end let's design a double stage with 9:1 reduction.
