"""
The padded frame: every map, 10x10 up to 16x12, drawn in the same 16x12 frame.

A smaller map sits in the centre of the frame and PADDING fills the rest. When
the leftover rows or columns are odd, the extra one goes to the bottom or the
right. The environment keeps every position in map coordinates; only the frame
(drawing and the communicator's observation) shifts them, with to_frame.
"""

from collections.abc import Sequence

import numpy as np

from heist_env.tiles import Tile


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

    # Unpack map_shape as (height, width) and max_map_size as (width, height)
    map_height, map_width = map_shape
    frame_width, frame_height = max_map_size

    # Raise ValueError if either side of the map is bigger than the frame's
    if map_height > frame_height or map_width > frame_width:
        raise ValueError(
            f"a {map_width}x{map_height} map does not fit the "
            f"{frame_width}x{frame_height} frame"
        )

    # Calculate the leftover rows and columns to centre the map in the frame
    leftover_rows = frame_height - map_height
    leftover_cols = frame_width - map_width

    row_offset = leftover_rows // 2
    col_offset = leftover_cols // 2

    return (row_offset, col_offset)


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

    # Get the offset for centering the map in the frame
    row_offset, col_offset = frame_offset(grid.shape, max_map_size)

    # Make an array full of Tile.PADDING with the same dtype as grid
    frame_width, frame_height = max_map_size
    frame = np.full((frame_height, frame_width), Tile.PADDING, dtype=grid.dtype)

    # Insert the grid into the frame at the calculated offset
    grid_height, grid_width = grid.shape
    frame[
        row_offset : row_offset + grid_height,
        col_offset : col_offset + grid_width,
    ] = grid

    # Make the frame read-only
    frame.flags.writeable = False

    return frame


def to_frame(position: Sequence[int], offset: Sequence[int]) -> tuple[int, int]:
    """
    Shift a map position into the frame.

    Parameters:
        position: (row, col) in the map.
        offset: (row offset, col offset) from frame_offset.

    Returns:
        (row, col) of the same cell in the frame, as plain ints.
    """
    row, col = position
    row_offset, col_offset = offset

    return int(row + row_offset), int(col + col_offset)
