"""
Description:

    This implements a basic variant of the original (standard) PSO algorithm
    as described in:

    - Shi, Y. and Eberhart, R. (1998). "A modified particle swarm optimizer".
      In Proceedings of the IEEE World Congress on Computational Intelligence,
      Anchorage, AK, USA, 4–9 May 1998; pp. 69–73.

Author:
    Michail D. Vrettas, PhD

Email:
    michail.vrettas@gmail.com

Metadata:
    License: GPL-3
"""

from numpy.typing import (NDArray, ArrayLike)

from star_pso.engines.generic_pso import GenericPSO
from star_pso.utils.auxiliary import reflect_boundary_in_place

# Public interface.
__all__ = ["StandardPSO"]


class StandardPSO(GenericPSO):
    """
    Description:

    This implements a basic variant of the original PSO algorithm as
    described in:

    - Shi, Y. and Eberhart, R. (1998). "A modified particle swarm optimizer".
      In Proceedings of the IEEE World Congress on Computational Intelligence,
      Anchorage, AK, USA, 4–9 May 1998; pp. 69–73.
    """

    # Empty slots declaration to avoid dict creation.
    __slots__ = ()

    def __init__(self, x_min: ArrayLike, x_max: ArrayLike, **kwargs) -> None:
        """
        Default initializer of the StandardPSO class.

        :param x_min: lower search space bound.

        :param x_max: upper search space bound.
        """
        # Call the super initializer with the input parameters.
        super().__init__(lower_bound=x_min, upper_bound=x_max, **kwargs)

        # Update the items placeholder with the bounds range.
        # Note that the bounds are validated (normalized) in
        # the GenericPSO __init__() method.
        self._items: dict[str, NDArray] = {
            "range": self.upper_bound - self.lower_bound
        }

        # Generate initial particle velocities.
        self.generate_random_velocities()
    # _end_def_

    def update_positions(self) -> None:
        """
        Updates the positions of the particles in the swarm.

        :return: None.
        """
        # Initialize the new positions.
        new_positions: NDArray = self.swarm.positions_as_array()

        # Add the new velocities to the positions.
        new_positions += self._velocities

        # Ensure the particle stays within bounds.
        reflect_boundary_in_place(new_positions,
                                  self.lower_bound,
                                  self.upper_bound)

        # Update all particle positions.
        self.swarm.set_positions(new_positions)
    # _end_def_

    def generate_random_positions(self, reset: bool = False) -> None:
        """
        Generate the population of particles positions by sampling
        uniformly random numbers within the [x_min, x_max] bounds.

        :param reset: if True, also resets historical best positions
                      and values.

        :return: None.
        """
        # Generate uniform FLOAT positions U(x_min, x_max).
        uniform_positions: NDArray = self.rng.uniform(
            low=self.lower_bound, high=self.upper_bound,
            size=(self.n_rows, self.n_cols)
        )

        # Check the flag.
        if reset:
            # Reset everything.
            self.swarm.reset_positions(uniform_positions)
        else:
            # Assign the new positions in the swarm.
            self.swarm.set_positions(uniform_positions)
    # _end_def_

    def generate_random_velocities(self) -> None:
        """
        Generate the population of velocities by sampling uniformly
        random numbers within predefined bounds that depend on the
        search space range. In this case we fix that to +/-10 % of
        the total range.

        :return: None.
        """
        # Get the search space range per dimension.
        space_range: NDArray = self._items["range"]

        # Generate initial particle velocities scaled by the search
        # space range. E.g.: initial velocity is bounded by +/- 10%
        # of the total range.
        self._velocities: NDArray = self.rng.uniform(
            low=-0.1 * space_range, high=0.1 * space_range,
            size=(self.n_rows, self.n_cols)
        )
    # _end_def_

# _end_class_
