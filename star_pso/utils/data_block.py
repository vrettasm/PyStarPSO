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
from typing import (Optional, Callable)

import numpy as np
from numpy import array, rint
from numpy.typing import NDArray
from numpy.random import (default_rng, Generator)

from star_pso.utils import ScalarOrArray
from star_pso.utils.auxiliary import (BlockType,
                                      nb_clip_item,
                                      nb_clip_array)

# Factory functions that return specialized closures.
def make_upd_method(btype: BlockType,
                    c_rng: Generator,
                    lower_bound: NDArray | None = None,
                    upper_bound: NDArray | None = None) -> Callable:
    """
    Create a specialized position update closure for the given
    BlockType, capturing fixed bounds once at initialization.

    :param btype: BlockType.
    :param c_rng: random number generator.
    :param lower_bound: lower bound.
    :param upper_bound: upper bound.

    :return: a specialized position update closure.
    """
    match btype:
        case BlockType.FLOAT:
            def _upd(x_old: Number, v_new: Number) -> float:
                """
                It is used to update the positions
                of continuous 'float' data blocks.

                :param x_old: old position.
                :param v_new: new velocity.
                :return: new float position.
                """
                # Ensure the new position stays within bounds.
                return nb_clip_item(x_old + v_new,
                                    lower_bound,
                                    upper_bound)
            # _end_def_
        case BlockType.INTEGER:
            def _upd(x_old: Number, v_new: Number) -> int:
                """
                It is used to update the positions
                of discrete 'integer' data blocks.

                :param x_old: old position.
                :param v_new: new velocity.
                :return: new integer position.
                """
                # Round the new position.
                x_new = rint(x_old + v_new)

                # Ensure the new position stays within bounds.
                return nb_clip_item(x_new.astype(int),
                                    lower_bound,
                                    upper_bound)
            # _end_def_
        case BlockType.BINARY:
            def _upd(_, v_new: Number) -> int:
                """
                It is used to update the positions
                of discrete 'binary' data blocks.

                :param _: Unused first parameter.
                :param v_new: new velocity.
                :return: new binary position.
                """
                # Compute the sigmoid function value.
                threshold: float = 1.0 / (1.0 + exp(-v_new))

                # Return a binary value using U(0,1).
                return 1 if threshold > c_rng.random() else 0
            # _end_def_
        case BlockType.CATEGORICAL:
            def _upd(x_old: Number, v_new: Number) -> NDArray:
                """
                It is used to update the positions
                of discrete 'categorical' data blocks.

                :param x_old: old position.
                :param v_new: new velocity.
                :return: new categorical position.
                """
                # Ensure the velocities are within limits.
                v_clipped = nb_clip_array(v_new,
                                          -0.5,
                                          +0.5)
                # Ensure the positions are within limits.
                x_new = nb_clip_array(x_old + v_clipped,
                                      0.0,
                                      1.0)
                # Sum all the new variables.
                total: float = np.sum(x_new, dtype=float)

                # Check if the new values are very small.
                if total <= 1.0e-12:
                    # Ensure there will be at least one
                    # element with positive probability.
                    x_new[c_rng.integers(len(x_new))] = 1.0

                    return x_new
                # _end_if_

                # Normalize
                return x_new / total
            # _end_def_
        case _:
            raise ValueError(f"Unsupported BlockType: {btype}")
    # _end_def_
    return _upd
# _end_def_

# Factory functions that return specialized closures.
def make_init_method(btype: BlockType,
                     c_rng: Generator,
                     n_vars: int = 1,
                     lower_bound: NDArray | None = None,
                     upper_bound: NDArray | None = None) -> Callable[[], ScalarOrArray]:
    """
    Create a specialized position initialization closure for the given
    BlockType, capturing fixed bounds, dimension, and RNG at initialization.

    :param btype: BlockType.
    :param c_rng: random number generator.
    :param n_vars: number of variables in the block.
    :param lower_bound: lower bound(s).
    :param upper_bound: upper bound(s).

    :return: a zero-argument initialization closure.
    """
    match btype:
        case BlockType.FLOAT:
            def _init() -> float:
                """
                It is used to initialize randomly the positions of
                continuous 'float' data blocks.

                :return: a new random (float) position within range.
                """
                return c_rng.uniform(lower_bound,
                                     upper_bound)
            # _end_def_
        case BlockType.INTEGER:
            def _init() -> int:
                """
                 It is used to initialize randomly the positions of
                 discrete 'integer' data blocks.

                :return: a new random (int) position within range.
                """
                return c_rng.integers(lower_bound,
                                      upper_bound,
                                      endpoint=True, dtype=int)
            # _end_def_
        case BlockType.BINARY:
            def _init() -> int:
                """
                It is used to initialize randomly the positions of
                discrete 'binary' data blocks.

                :return: a new random (int) position within range.
                """
                return 1 if c_rng.random() < 0.5 else 0
            # _end_def_
        case BlockType.CATEGORICAL:
            # Precompute the uniform probability vector once.
            uniform_probs: NDArray = np.full(n_vars,
                                             1.0 / n_vars,
                                             dtype=float)
            def _init() -> NDArray:
                """
                It is used to initialize randomly the positions of
                discrete 'categorical' data blocks.
                """
                return uniform_probs.copy()
            # _end_def_
        case _:
            raise ValueError(f"Unsupported BlockType: {btype}")

    return _init
# _end_def_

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
    _rng: Generator = default_rng()
    """
    Random Number Generator for the whole class.
    """

    # Object variables.
    __slots__ = ("_btype", "_valid_set", "_position", "_best_position",
                 "_lower_bound", "_upper_bound", "_copy_best",
                 "_upd_method", "_init_method")

    def __init__(self,
                 btype: BlockType,
                 position: ScalarOrArray,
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
            raise TypeError(f"{self.__class__.__name__}: "
                            f"Unknown Block Type {btype}.")
        # _end_if_

        # Sanity check.
        if btype in (BlockType.FLOAT, BlockType.INTEGER, BlockType.BINARY):
            if not np.isscalar(position):
                raise ValueError(f"{self.__class__.__name__}: "
                                 f"BlockType.{btype.name} requires a scalar position.")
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

            # Number of variables.
            _n_vars: int = 1
        else:
            # Make array copies.
            self._position = array(position, copy=True)
            self._best_position = array(position, copy=True)

            # Get a local reference of the copy-to.
            self._copy_best = self._copy_to_array

            # Number of variables.
            _n_vars: int = len(position)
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
        self._upd_method = make_upd_method(btype,
                                           DataBlock._rng,
                                           self._lower_bound,
                                           self._upper_bound)

        # Early bind of initialization method.
        self._init_method = make_init_method(btype,
                                             DataBlock._rng,
                                             _n_vars,
                                             self._lower_bound,
                                             self._upper_bound)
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
        Sets a new seed for the random number generator
        in-place, so all existing DataBlock closures
        immediately reflect the new seed.

        :param new_seed: New seed value (default=None).

        :return: None.
        """
        # Re-seed the class variable in-place.
        cls._rng.bit_generator.state = default_rng(seed=new_seed).bit_generator.state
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
        # Sample a new value to the new position.
        self._position = self._init_method()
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
    def position(self, v_new: ScalarOrArray) -> None:
        """
        This method provides the public interface for setting
        the new position calculation for all types of data blocks.

        :param v_new: new velocity value.

        :return: None.
        """
        # Update the position with the new values.
        self._position = self._upd_method(self._position, v_new)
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
