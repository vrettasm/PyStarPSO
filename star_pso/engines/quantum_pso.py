"""
Description:

    This module implements a variant of the quantum particle swarm optimization
    as described in:

    - M. Xi, J. Sun, W. Xu (2008), "An improved quantum-behaved particle swarm
      optimization algorithm with weighted mean best position", Applied Mathematics
      and Computation vol. 205 pp: 751–759, doi: 10.1016/j.amc.2008.05.135.

Author:
    Michail D. Vrettas, PhD

Email:
    michail.vrettas@gmail.com

Metadata:
    License: GPL-3
"""

# Third party imports.
import numpy as np
from numpy.typing import (NDArray, ArrayLike)

# Custom code imports.
from star_pso.utils import VOptions
from star_pso.engines.generic_pso import GenericPSO
from star_pso.utils.auxiliary import reflect_boundary_in_place

# Public interface.
__all__ = ["QuantumPSO"]


class QuantumPSO(GenericPSO):
    """
    Description:

    This class implements a variant of the quantum particle swarm optimization
    as described in:

    - M. Xi, J. Sun, W. Xu (2008), "An improved quantum-behaved particle swarm
      optimization algorithm with weighted mean best position", Applied Mathematics
      and Computation vol. 205 pp: 751–759, doi: 10.1016/j.amc.2008.05.135.
    """

    # Empty slots declaration to avoid dict creation.
    __slots__ = ()

    def __init__(self, x_min: ArrayLike, x_max: ArrayLike, **kwargs) -> None:
        """
        Default initializer of the QuantumPSO class.

        :param x_min: lower search space bound.

        :param x_max: upper search space bound.
        """
        # Call the super initializer with the input parameters.
        super().__init__(lower_bound=x_min, upper_bound=x_max, **kwargs)

        # DISABLE the adaptation of model parameters
        # since this class does not support the same
        # velocity equations.
        self.disable_parameters_update()

        # Generate initial particle "velocities".
        self.generate_random_velocities()
    # _end_def_

    def update_velocities(self, params: VOptions) -> None:
        """
        Performs the update on the "velocity" equations.

        :param params: VOptions tuple with the PSO options.

        :return: None.
        """
        # Hardcode the contraction / expansion coefficient.
        beta_coefficient: float = 0.5

        # Get the shape of the velocity array.
        arr_shape: tuple = (self.n_rows, self.n_cols)

        # Get the (Global / Local / FIPSO) best positions.
        m_best: NDArray = self.get_local_best_positions(params.mode)

        # Extract the current positions.
        x_current: NDArray = self.swarm.positions_as_array()

        # Extract the best (historical) positions.
        p_best: NDArray = self.swarm.best_positions_as_array()

        # Extract the global best position.
        g_best: NDArray = self.swarm.best_particle().position

        # Pre-sample the 'phi' parameters.
        param_phi: NDArray = self.rng.random(size=arr_shape)

        # Pre-sample the 'u' parameters.
        param_u: NDArray = self.rng.random(size=arr_shape)

        # Handle zero values in param_u (in-place)
        # without generating a boolean mask array.
        np.clip(param_u,
                a_min=QuantumPSO.NUMPY_EPS,
                a_max=1.0, out=param_u)

        # Write (p_best * param_phi) directly into existing memory.
        np.multiply(p_best, param_phi, out=self._velocities)

        # Reuse param_phi in-place to compute (1.0 - param_phi) * g_best.
        np.subtract(1.0, param_phi, out=param_phi)
        param_phi *= g_best

        # Accumulate local attractor phi into self._velocities in-place.
        self._velocities += param_phi

        # Compute quantum step in-place using param_u and m_best.
        np.log(param_u, out=param_u)
        m_best -= x_current
        np.abs(m_best, out=m_best)
        m_best *= param_u
        m_best *= beta_coefficient

        # Apply random {-1, +1} signs and add to self._velocities.
        direction: NDArray = self.rng.integers(0, 2,
                                               size=arr_shape,
                                               dtype=np.int8)
        # [0, 1 -> 0, 2].
        direction <<= 1

        # [0, 2 -> -1, 1].
        direction -= 1

        # Apply random signs to the offset.
        m_best *= direction

        # Final velocity computation.
        self._velocities += m_best

        # Enforce search bounds in-place.
        reflect_boundary_in_place(
            self._velocities, self.lower_bound, self.upper_bound
        )
    # _end_def_

    def update_positions(self) -> None:
        """
        Updates the positions of the particles in the swarm.

        :return: None.
        """
        # Update all particle positions.
        self.swarm.set_positions(self._velocities)
    # _end_def_

    def generate_random_velocities(self) -> None:
        """
        Generate the population of velocities by sampling uniformly
        random numbers within predefined lower and upper bounds.

        :return: None.
        """
        # Generate uniform FLOAT positions U(x_min, x_max).
        self._velocities: NDArray = self.rng.uniform(
            low=self.lower_bound, high=self.upper_bound,
            size=(self.n_rows, self.n_cols)
        )
    # _end_def_

    def generate_random_positions(self, reset: bool = False) -> None:
        """
        Generate the population of particles positions by
        sampling uniform random numbers within the limits.

        :return: None.
        """
        # First generate the velocities.
        self.generate_random_velocities()

        # Check the flag.
        if reset:
            # Reset everything.
            self.swarm.reset_positions(self._velocities)
        else:
            # Then assign them as new positions.
            self.swarm.set_positions(self._velocities)
    # _end_def_

# _end_class_
