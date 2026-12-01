from calibboard.adaptive import CameraRequirement, plan_adaptive_board


def test_adaptive_plan_allocates_required_markers():
    cameras = [
        CameraRequirement("wide", 800.0, 1920, 6),
        CameraRequirement("detail", 200.0, 2048, 9),
    ]
    plan = plan_adaptive_board(cameras)
    assert len(plan.regions[0].marker_positions) == 6
    assert len(plan.regions[1].marker_positions) == 9
    assert plan.regions[0].col_end <= plan.regions[1].col_start
    assert plan.spacing_mm == 800.0 / 1920 * 64 / 2
