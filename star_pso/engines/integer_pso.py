"""
Description:

    This implements an Integer variant of the original PSO algorithm that
    operates similarly to the StandardPSO, but rounds the positions to the
    nearest integer.

Author:
    Michail D. Vrettas, PhD

Email:
    michail.vrettas@gmail.com

Metadata:
    License: GPL-3
"""

from numpy import rint, array_equal
from numpy.typing import (NDArray, ArrayLike)

from star_pso.engines.generic_pso import GenericPSO
from star_pso.utils.auxiliary import (reflect_boundary_in_place,
                                      nb_median_taxicab_distance)

# Public interface.
__all__ = ["IntegerPSO"]


class IntegerPSO(GenericPSO):
    """
    Description:

    This implements an Integer variant of the original PSO algorithm that operates
    similarly to the StandardPSO, but rounds the positions to the nearest integer.
    """

    # Empty slots declaration to avoid dict creation.
    __slots__ = ()

    def __init__(self, x_min: ArrayLike, x_max: ArrayLike, **kwargs) -> None:
        """
        Default initializer of the IntegerPSO class.

        :param x_min: lower search space bound.

        :param x_max: upper search space bound.
        """

        # Call the super initializer with the input parameters.
        super().__init__(lower_bound=x_min, upper_bound=x_max, **kwargs)

        # Ensure bounds are exact integers without altering them.
        if not (array_equal(self.lower_bound, self.lower_bound.astype(int)) and
                array_equal(self.upper_bound, self.upper_bound.astype(int))):
            raise ValueError(f"{self.__class__.__name__}: "
                             f"'x_min' and 'x_max' must contain integer values."
            )
        # _end_if_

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
        # Get the swarm positions (as they are in float).
        new_pos_float: NDArray[float] = self.swarm.positions_as_array().astype(float)

        # In-place increment with the velocities.
        new_pos_float += self._velocities

        # Round them in-place.
        rint(new_pos_float, out=new_pos_float)

        # Finally convert them to int.
        new_positions: NDArray[int] = new_pos_float.astype(int)

        # Ensure the particle stays within bounds.
        reflect_boundary_in_place(new_positions,
                                  self.lower_bound.astype(int),
                                  self.upper_bound.astype(int))

        # Update all particle positions.
        self.swarm.set_positions(new_positions)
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

    def generate_random_positions(self, reset: bool = False) -> None:
        """
        Generate the population of particles positions by sampling
        uniformly random integer numbers within the [x_min, x_max]
        bounds.

        :return: None.
        """
        # Cast bounds to int to ensure
        # compatibility with integers.
        lo = self.lower_bound.astype(int)
        hi = self.upper_bound.astype(int)

        # Generate positions: Int(x_min, x_max) with
        # equal (uniform) probability for all values.
        integer_positions = GenericPSO.rng.integers(
            low=lo, high=hi, endpoint=True,
            size=(self.n_rows, self.n_cols)
        )

        # Check the flag.
        if reset:
            # Reset everything.
            self.swarm.reset_positions(integer_positions)
        else:
            # Assign the new positions in the swarm.
            self.swarm.set_positions(integer_positions)
    # _end_def_

    def calculate_spread(self) -> float:
        """
        Calculates a spread measure for the particle positions
        using the normalized median Taxi-Cab distance.

        A value close to '0' indicates the swarm is converging
        to a single value. On the contrary a value close to '1'
        indicates the swarm is still spread around the search space.

        :return: an estimated measure (float) for the spread of
                 the particles.
        """
        # Extract the positions in a 2D numpy array.
        positions = self.swarm.positions_as_array()

        # Normalized median Taxi-Cab/Manhattan distance.
        return nb_median_taxicab_distance(positions, normal=True)
    # _end_def_

# _end_class_
