"""
Description:

    This is the main module that encodes the data of a single particle variable.
    The class encapsulates not only the data (position and best position), but
    also the way that this data can be updated using a specific type dependent
    functions.

Author:
    Michail D. Vrettas, PhD

Email:
    michail.vrettas@gmail.com

Metadata:
    License: GPL-3
"""

from __future__ import annotations

from math import exp
from copy import deepcopy
from numbers import Number
from typing import (Optional, Callable, NamedTuple)

import numpy as np
from numpy import array
from numpy.typing import (ArrayLike, NDArray)
from numpy.random import (default_rng, Generator)

from star_pso.utils import ScalarOrArray
from star_pso.utils.auxiliary import (BlockType,
                                      nb_clip_item,
                                      nb_clip_array)

# Create a tuple to pack some inputs.
class Params(NamedTuple):
    """
        Create a tuple to pack some input parameters:

        - rng: random number generator
        - v_new: new velocity
        - x_old: old position
        - lower_bound: lower bounds for position (or velocity)
        - upper_bound: upper bounds for position (or velocity)
    """
    rng: Generator
    v_new: ScalarOrArray
    x_old: ScalarOrArray
    lower_bound: NDArray | None
    upper_bound: NDArray | None
# _end_class_

# Auxiliary functions.
def upd_float(params: Params) -> float:
    """
    It is used to update the positions of continuous
    'float' data blocks.

    :param params: tuple which contains the parameters
                   for the update equation.

    :return: a new (float) position.
    """
    # Ensure the new position stays within bounds.
    return nb_clip_item(params.x_old + params.v_new,
                        params.lower_bound,
                        params.upper_bound)
# _end_def_

def upd_integer(params: Params) -> int:
    """
    It is used to update the positions of discrete 'int'
    data blocks.

    :param params: tuple which contains the parameters
                   for the update equation.

    :return: a new (int) position.
    """
    # Round the new position and convert it to int.
    x_new = np.rint(params.x_old + params.v_new).astype(int)

    # Ensure the new position stays within bounds.
    return nb_clip_item(x_new,
                        params.lower_bound,
                        params.upper_bound)
# _end_def_

def upd_binary(params: Params) -> int:
    """
    It is used to update the positions of discrete
    'binary' data blocks.

    :param params: tuple with the parameters
                   (for the update equation).

    :return: a new (binary) value.
    """
    # Compute the sigmoid function value.
    threshold: float = 1.0 / (1.0 + exp(-params.v_new))

    # Assign the binary value using U(0,1).
    return 1 if threshold > params.rng.random() else 0
# _end_def_

def upd_categorical(params: Params) -> ArrayLike:
    """
    It is used to update the positions of discrete
    'categorical' data blocks.

    :param params: tuple with the parameters
                   (for the update equation).

    :return: a new array like with probabilities.
    """
    # Ensure the velocities are within limits.
    v_new = nb_clip_array(params.v_new, -0.5, +0.5)

    # Ensure the vector stays within limits.
    x_new = nb_clip_array(params.x_old + v_new, 0.0, 1.0)

    # Sum all the new variables.
    total = np.sum(x_new, dtype=float)

    # Check if the probabilities are very small.
    if total <= 1.0e-12:
        # Ensure there will be at least one
        # element with positive probability.
        x_new[params.rng.integers(len(x_new))] = 1.0

        return x_new
    # _end_if_

    # Normalize (to account for probabilities).
    return x_new / total
# _end_def_

# Early binding of all the update methods.
_upd_methods: dict[BlockType, Callable] = {
    BlockType.FLOAT: upd_float,
    BlockType.BINARY: upd_binary,
    BlockType.INTEGER: upd_integer,
    BlockType.CATEGORICAL: upd_categorical
}

def init_float(**kwargs) -> float:
    """
    It is used to initialize randomly the positions
    of a continuous 'float' data blocks.

    :param kwargs: contains the required parameters.

    :return: a new random (float) position.
    """
    # Extract the random number generator.
    rng = kwargs["rng"]

    # Ensure the random position stays within bounds.
    return rng.uniform(kwargs["lower_bound"],
                       kwargs["upper_bound"])
# _end_def_

def init_integer(**kwargs) -> int:
    """
    It is used to initialize randomly the positions
    of a discrete 'int' data blocks.

    :param kwargs: contains the required parameters.

    :return: a new random (integer) position.
    """
    # Extract the random number generator.
    rng = kwargs["rng"]

    # Ensure the random position stays within bounds.
    return rng.integers(kwargs["lower_bound"],
                        kwargs["upper_bound"],
                        endpoint=True, dtype=int)
# _end_def_

def init_binary(**kwargs) -> int:
    """
    It is used to initialize randomly the positions
    of a discrete 'binary' data blocks.

    :param kwargs: contains the required parameters.

    :return: a new random (binary) position.
    """
    # Fast alternative for a single bit generation.
    return 1 if kwargs["rng"].random() < 0.5 else 0
# _end_def_

def init_categorical(**kwargs) -> NDArray:
    """
    It is used to initialize randomly the positions
    of a discrete 'categorical' data blocks.

    :param kwargs: contains the required parameters.

    :return: a new array like with equal probabilities.
    """
    # Get the number of variables.
    n_vars: int = kwargs["n_vars"]

    # Set the variables uniformly.
    return np.ones(n_vars)/n_vars
# _end_def_

# Early binding of all the init methods.
_init_methods: dict[BlockType, Callable] = {
    BlockType.FLOAT: init_float,
    BlockType.BINARY: init_binary,
    BlockType.INTEGER: init_integer,
    BlockType.CATEGORICAL: init_categorical
}

# Public interface.
__all__ = ["DataBlock"]


class DataBlock:
    """
    Description:

       This is the main class that encodes the data of a single particle variable.
       The class encapsulates not only the data (position and best position), but
       also the way that this data can be updated using a specific type dependent
       functions.
    """

    # Make a random number generator (class variable).
    rng: Generator = default_rng()
    """
    Random Number Generator for the whole class.
    """

    # Object variables.
    __slots__ = ("_btype", "_valid_set", "_position", "_best_position",
                 "_lower_bound", "_upper_bound", "_copy_best",
                 "_upd_method", "_init_method")

    def __init__(self,
                 position: ScalarOrArray,
                 btype: BlockType,
                 valid_set: list | tuple | None = None,
                 lower_bound: list | Number | None = None,
                 upper_bound: list | Number | None = None) -> None:
        """
        Default initializer for the DataBlock class.

        :param btype: the type of the data block (e.g. FLOAT, INTEGER, etc.).

        :param position: initial position (i.e. initial value in the block).

        :param valid_set: the set of values in the case of CATEGORICAL type.

        :param lower_bound: the lower bound(s) in the search space.

        :param upper_bound: the upper bound(s) in the search space.
        """

        # Sanity check.
        if not isinstance(btype, BlockType):
            raise TypeError(f"{self.__class__.__name__}: Unknown Block Type {btype}.")
        # _end_if_

        # Assign the data block type.
        self._btype: BlockType = btype

        # Copy the initial position.
        if np.isscalar(position):
            # Make simple copies.
            self._position = position
            self._best_position = position

            # Simple copy to scalar method.
            self._copy_best = self._copy_to_scalar
        else:
            # Make array copies.
            self._position = array(position, copy=True)
            self._best_position = array(position, copy=True)

            # Get a local reference of the copy-to.
            self._copy_best = self._copy_to_array
        # _end_if_

        # Check if the lower and upper bounds are set.
        if (lower_bound is not None) and (upper_bound is not None):
            # Make sure they are numpy arrays.
            self._lower_bound = array(lower_bound)
            self._upper_bound = array(upper_bound)

            # Check if the boundaries are set correctly.
            if np.any(self._lower_bound > self._upper_bound):
                raise ValueError(f"{self.__class__.__name__}: "
                                 f"Lower and Upper boundaries are set incorrectly.")

            # If everything is OK, prevent accidental writing.
            self._lower_bound.flags.writeable = False
            self._upper_bound.flags.writeable = False
        else:
            # Set them to default.
            self._lower_bound = None
            self._upper_bound = None
        # _end_if_

        # Get the valid set (categorical variables).
        self._valid_set = valid_set

        # Early bind of update method.
        self._upd_method = _upd_methods[btype]

        # Early bind of initialization method.
        self._init_method = _init_methods[btype]
    # _end_def_

    def _copy_to_scalar(self, x: Number) -> None:
        """
        Simple copy to scalar method. It is used to provide
        a dynamic interface when copy to the best position.

        :param x: scalar to be copied to best_position.

        :return: None.
        """
        self._best_position = x
    # _end_def_

    def _copy_to_array(self, x: NDArray) -> None:
        """
        Simple copy to array method. It is used to provide
        a dynamic interface when copy to the best position.

        :param x: array to be copied to best_position.

        :return: None.
        """
        np.copyto(dst=self._best_position, src=x)
    # _end_def_

    @classmethod
    def set_seed(cls, new_seed=None) -> None:
        """
        Sets a new seed for the random number generator.

        :param new_seed: New seed value (default=None).

        :return: None.
        """
        # Re-initialize the class variable.
        cls.rng = default_rng(seed=new_seed)
    # _end_def_

    @property
    def valid_set(self) -> list | tuple | None:
        """
        Accessor (getter) method for the valid set.

        :return: The set of valid values of a CATEGORICAL block.
        """
        return self._valid_set
    # _end_def_

    def reset_position(self) -> None:
        """
        This method provides a public interface for the reset
        of the new positions, for all types of data blocks.

        :return: None.
        """
        # Differentiate between scalar and vector data block.
        n_vars = 1 if np.isscalar(self._position) else len(self._position)

        # Assign the function value to the new position.
        self._position = self._init_method(rng=self.rng, n_vars=n_vars,
                                           lower_bound=self._lower_bound,
                                           upper_bound=self._upper_bound)
    # _end_def_

    @property
    def position(self) -> ScalarOrArray:
        """
        Accessor (getter) of the data block's position.

        :return: the position value of the data block.
        """
        return self._position
    # _end_def_

    @position.setter
    def position(self, v_new: Number) -> None:
        """
        This method provides the public interface for setting
        the new position calculation for all types of data blocks.

        :param v_new: new velocity value.

        :return: None.
        """
        # Pack the parameters.
        params = Params(rng=self.rng,
                        v_new=v_new,
                        x_old=self._position,
                        lower_bound=self._lower_bound,
                        upper_bound=self._upper_bound)

        # Update the position with the new values.
        self._position = self._upd_method(params)
    # _end_def_

    @property
    def best_position(self) -> ScalarOrArray:
        """
        Accessor (getter) of the data block's best position.

        :return: the best recorded position value of the data block.
        """
        return self._best_position
    # _end_def_

    @best_position.setter
    def best_position(self, new_value: ScalarOrArray) -> None:
        """
        This method provides the public interface for setting
        the new best position of data block.

        :param new_value: new best position value.

        :return: None.
        """
        self._copy_best(new_value)
    # _end_def_

    @property
    def block_t(self) -> BlockType:
        """
        Accessor (getter) of the data block's type.

        :return: the data block type.
        """
        return self._btype
    # _end_def_

    def reset(self, new_position: Optional[ScalarOrArray] = None) -> None:
        """
        Resets the data block's current position and
        synchronizes its historical best position to
        the new value.

        :param new_position: Optional explicit position value.
                             If None, samples a new random position.
        :return: None.
        """
        # Check input.
        if new_position is None:
            # Reset to random positions.
            self.reset_position()

            # Update also the best position.
            self._copy_best(self._position)
        elif np.isscalar(new_position):
            # Copy to position.
            self._position = new_position

            # Copy to best_position.
            self._best_position = new_position

            # Ensure the copy method is correct.
            self._copy_best = self._copy_to_scalar
        else:
            # Copy to position.
            self._position = array(new_position, copy=True)

            # Copy to best_position.
            self._best_position = array(new_position, copy=True)

            # Ensure the copy method is correct.
            self._copy_best = self._copy_to_array
    # _end_def_

    # Helper function.
    @staticmethod
    def _values_equal(a: Optional[ScalarOrArray],
                      b: Optional[ScalarOrArray]) -> bool:
        """
        Compare two objects and return True if equal.
        Handles scalar booleans and general iterables.

        :param a: 1st object to compare.
        :param b: 2nd object to compare.

        :return: the bool outcome of a == b.
        """
        # Quick exit if both objects are the same.
        if a is b:
            return True

        # Quick exit if either of them is None.
        if a is None or b is None:
            return False

        # Use exact NumPy array equality when either operand is ndarray.
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.array_equal(a, b)

        # Fallback for standard scalars or simple lists / tuples.
        return bool(a == b)
    # _end_def_

    def __eq__(self, other: object) -> bool:
        """
        Compares the data block of self with the other and
        returns True if they are identical, otherwise False.

        :param other: data block to compare.

        :return: True if the data blocks are identical else False.
        """
        # Make sure both items are of type 'DataBlock'.
        if not isinstance(other, DataBlock):
            return NotImplemented
        # _end_if_

        # Quick exit.
        if self is other:
            return True
        # _end_if_

        # Check the scalar / list fields first.
        if self._btype != other._btype or self._valid_set != other._valid_set:
            return False
        # _end_if_

        # Compare the rest of the fields.
        return (
                self._values_equal(self._position, other._position)
                and self._values_equal(self._best_position, other._best_position)
                and self._values_equal(self._lower_bound, other._lower_bound)
                and self._values_equal(self._upper_bound, other._upper_bound)
        )
    # _end_def_

    def __deepcopy__(self, memo: dict) -> DataBlock:
        """
        This custom method overrides the default deepcopy method.

        :param memo: Dictionary of objects already copied during
                     the current copying pass.

        :return: a new identical "clone" of the self object.
        """

        # Create a new instance.
        new_object = DataBlock.__new__(DataBlock)

        # Don't copy self reference.
        memo[id(self)] = new_object

        # Check if position is scalar.
        position_is_scalar: bool = np.isscalar(self._position)

        # Copy the position (ScalarOrArray).
        new_object._position = (
            self._position if position_is_scalar else self._position.copy()
        )

        # Check if best position is scalar.
        best_is_scalar: bool = np.isscalar(self._best_position)

        # Copy the best position (ScalarOrArray).
        new_object._best_position = (
            self._best_position if best_is_scalar else self._best_position.copy()
        )

        # Deep copy the valid set (list/tuple).
        new_object._valid_set = deepcopy(self._valid_set, memo)

        # Simple copy the lower/upper bounds (float).
        new_object._lower_bound = self._lower_bound
        new_object._upper_bound = self._upper_bound

        # Simple copy the block type value (enum).
        new_object._btype = self._btype

        # Bind _copy_best to the NEW object.
        new_object._copy_best = (new_object._copy_to_scalar
                                 if np.isscalar(new_object._position)
                                 else new_object._copy_to_array)

        # Copy the bound update and init callables.
        new_object._upd_method = self._upd_method
        new_object._init_method = self._init_method

        # Return an identical data-block.
        return new_object
    # _end_def_

# _end_class_
