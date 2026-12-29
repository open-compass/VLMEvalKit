import runpy
from pathlib import Path

import pytest

# Load the standalone validators without importing the model and dataset registries.
ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / 'vlmeval/dataset/utils/mmhelix/utils/validation.py'
maze_check = runpy.run_path(str(VALIDATION))['maze_check']


@pytest.mark.parametrize('maze, shortcut, detour', [
    ('+-+-+\n|S|E|\n+ + +\n|0 0|\n+-+-+', 'right', 'down right up'),
    ('+-+-+\n|E|S|\n+ + +\n|0 0|\n+-+-+', 'left', 'down left up'),
    ('+-+-+\n|S 0|\n+-+ +\n|E 0|\n+-+-+', 'down', 'right down left'),
    ('+-+-+\n|E 0|\n+-+ +\n|S 0|\n+-+-+', 'up', 'right up left'),
])
def test_maze_rejects_shortcut_through_wall(maze, shortcut, detour):
    assert maze_check(maze, detour)
    assert not maze_check(maze, shortcut)


def test_maze_checks_walls_after_the_first_move():
    maze = """\
+-+-+
|0 S|
+ + +
|0 0|
+ +-+
|0 E|
+-+-+"""
    assert maze_check(maze, 'Down, left, down, right')
    assert not maze_check(maze, 'down down')
