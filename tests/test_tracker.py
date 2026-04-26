"""
Unit tests for the tracking/direction logic.
"""
from ai.tracker import Direction, determine_direction


def test_entry_zone_left_half():
    bbox = (10, 100, 200, 300)  # center_x = 105
    assert determine_direction(bbox, frame_width=640) == Direction.ENTRY


def test_exit_zone_right_half():
    bbox = (400, 100, 600, 300)  # center_x = 500
    assert determine_direction(bbox, frame_width=640) == Direction.EXIT


def test_custom_threshold():
    bbox = (300, 100, 500, 300)  # center_x = 400
    assert determine_direction(bbox, frame_width=640, entry_zone_x=350) == Direction.EXIT
