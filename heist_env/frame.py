"""
The padded frame: every map, 10x10 up to 16x12, drawn in the same 16x12 frame.

A smaller map sits in the centre of the frame and PADDING fills the rest. When
the leftover rows or columns are odd, the extra one goes to the bottom or the
right. The environment keeps every position in map coordinates; only the frame
(drawing and the communicator's observation) shifts them, with to_frame.
"""

from collections.abc import Sequence

import numpy as np

from heist_env.tiles import Tile  # noqa: F401 (pad_to_frame needs it; drop the noqa)


def frame_offset(
    map_shape: Sequence[int], max_map_size: Sequence[int]
) -> tuple[int, int]:
    """
    Return where a map's top-left cell lands in the frame, so the map is centred.

    Parameters:
        map_shape: The map grid's shape, (height, width), as numpy gives it.
        max_map_size: The frame as (width, height), from the config. Note the
            order is the other way round from map_shape.

    Returns:
        (row offset, col offset): the frame cell of the map's (0, 0).

    Raises:
        ValueError: If the map is taller or wider than the frame.
    """
    # TODO (Ethan, EA-2.1.2.4):
    # 1. Unpack map_shape as (height, width) and max_map_size as (width, height).
    #    Mixing these two orders up is the easy bug here.
    # 2. Raise ValueError if either side of the map is bigger than the frame's.
    # 3. The leftover rows are frame_height - height. Put half of them above the
    #    map, rounded down, so an odd one goes below. Same for the columns.
    raise NotImplementedError


def pad_to_frame(grid: np.ndarray, max_map_size: Sequence[int]) -> np.ndarray:
    """
    Return the map centred in a frame of PADDING.

    Parameters:
        grid: 2D array of Tile values (the unpadded map). It is not changed.
        max_map_size: The frame as (width, height), from the config.

    Returns:
        A read-only 2D array of shape (frame height, frame width), with the same
        dtype as grid: the map at frame_offset, PADDING everywhere else.

    Raises:
        ValueError: If the map is taller or wider than the frame.
    """
    # TODO (Ethan, EA-2.1.2.4):
    # 1. Get the offset from frame_offset (it does the size check).
    # 2. Make a (frame height, frame width) array full of Tile.PADDING, with
    #    grid's dtype. np.full does it in one line.
    # 3. Copy grid into the frame with one slice at the offset. No per-cell loop.
    # 4. Make the frame read-only, like GridMap's grid (frame.flags.writeable).
    raise NotImplementedError


def to_frame(position: Sequence[int], offset: Sequence[int]) -> tuple[int, int]:
    """
    Shift a map position into the frame.

    Parameters:
        position: (row, col) in the map.
        offset: (row offset, col offset) from frame_offset.

    Returns:
        (row, col) of the same cell in the frame, as plain ints.
    """
    # TODO (Ethan, EA-2.1.2.4): add the offset to each coordinate. Return plain
    # ints, not numpy ints, so the result compares and hashes like the other
    # positions (np.argwhere gives numpy ints).
    raise NotImplementedError
