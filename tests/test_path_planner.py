from survival_game_learning_environment.path_planner import Navigator, PathPlanner


def house_map(door=True):
    # A closed house 10 m x 10 m round the point (0, -20). The door is in the far wall (z = -25).
    walls = [
        [0.0, -15.0, 5.0, 0.2, 1.0, 0.0, 0.0, 3.0],
        [0.0, -25.0, 5.0, 0.2, 1.0, 0.0, 0.0, 3.0],
        [-5.0, -20.0, 0.2, 5.0, 1.0, 0.0, 0.0, 3.0],
        [5.0, -20.0, 0.2, 5.0, 1.0, 0.0, 0.0, 3.0],
    ]
    return {"seed": 1, "size": 640, "boxes": walls, "trees": [], "openings": [[0.0, -25.0, 1.4]] if door else []}


def test_path_goes_round_the_house_and_in_through_the_door():
    planner = PathPlanner(house_map())
    path = planner.plan(0.5, 0.5, 0.5, -19.5)
    assert path and abs(path[-1][0] - 0.5) < 1 and abs(path[-1][1] + 19.5) < 1
    assert any(z < -25.5 for _, z in path)  # it went behind the house
    assert all(not planner.blocked[planner.cell(x, z)] for x, z in path)


def test_no_path_into_a_house_without_a_door():
    planner = PathPlanner(house_map(door=False), search_limit=20_000)
    assert planner.plan(0.5, 0.5, 0.5, -19.5) == []


def test_a_low_kerb_is_not_a_wall():
    data = {"seed": 1, "size": 640, "boxes": [[0.0, -5.0, 20.0, 0.2, 1.0, 0.0, 0.0, 0.2]], "trees": [], "openings": []}
    path = PathPlanner(data).plan(0.5, 0.5, 0.5, -10.5)
    assert path and len(path) <= 26  # a straight line of 0.5 m cells


def test_navigator_plans_again_after_the_player_finds_an_obstacle():
    planner = PathPlanner({"seed": 1, "size": 640, "boxes": [], "trees": [], "openings": []})
    navigator = Navigator(planner)
    first = navigator.waypoint(0.5, 0.5, 0.5, -20.5)
    assert abs(first[0] - 0.5) < 0.6
    for x in range(-6, 7):
        navigator.block(x + 0.5, -2.5)  # a fence that is not in the game data
    second = navigator.waypoint(0.5, 0.5, 0.5, -20.5)
    assert abs(second[0] - 0.5) > 0.9  # the path now goes to one side


def test_navigator_without_a_map_gives_the_target():
    assert Navigator(None).waypoint(0, 0, 5, -5) == (5, -5)


def test_a_bump_on_the_door_frame_does_not_close_the_door():
    planner = PathPlanner(house_map())
    planner.block(0.0, -25.0)
    assert planner.plan(0.5, -19.5, 0.5, -30.5)  # the way out is still open


def test_a_learned_obstacle_can_be_forgotten():
    planner = PathPlanner({"seed": 1, "size": 640, "boxes": [], "trees": [], "openings": []})
    planner.block(3.5, 3.5)
    assert planner.blocked[planner.cell(3.5, 3.5)]
    planner.unblock(3.5, 3.5)
    assert not planner.blocked[planner.cell(3.5, 3.5)]
