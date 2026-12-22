"""
Created on Sun July 16 14:00:00 2023

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Miscellaneous helper routines.

"""

from random import choice

import psutil


# --- Dictionary Utils ---
def find_best(my_dict, maximize=True):
    """Return the key with the largest or smallest value or collection size."""

    def score(v):
        """Compare numbers directly and containers by length."""
        return v if isinstance(v, (int, float)) else len(v)

    optimize = max if maximize else min
    return optimize(my_dict, key=lambda k: score(my_dict[k]))


def remove_items(my_dict, keys):
    """Return a copy of the dictionary without the specified keys."""
    keys = set(keys)
    return {k: v for k, v in my_dict.items() if k not in keys}


# --- Miscellaneous ---
def get_memory_usage():
    """Return system memory usage in decimal gigabytes."""
    return psutil.virtual_memory().used / 1e9


def numpy_to_hashable(arr):
    """Convert the rows of a 2D array to tuples."""
    return [tuple(item) for item in arr.tolist()]


def sample_once(my_container):
    """Choose one element uniformly from a nonempty collection."""
    if not isinstance(my_container, (list, tuple, range)):
        my_container = tuple(my_container)
    return choice(my_container)


def time_writer(t, unit="seconds"):
    """Convert a duration to minutes or hours when it reaches 60 units."""
    assert unit in ("seconds", "minutes", "hours")
    if unit == "seconds" and t >= 60:
        t, unit = t / 60, "minutes"
    if unit == "minutes" and t >= 60:
        t, unit = t / 60, "hours"
    return t, unit
