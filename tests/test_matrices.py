"""缓存矩阵必须与「逐回答调用」逐位一致。

`World.quality_matrix` / `rm_matrix` / `safety_matrix` / `style_matrix`
与 `Task.reward_matrix` 都是为了省掉重复计算而加的缓存。缓存一旦与
标量函数漂了，评测数字会静默改道 —— 所以这里逐项做精确相等比较。
"""
from __future__ import annotations

from rlfactory.config import load_config
from rlfactory.data import build_task
from rlfactory.world import build_world


def _world_and_task():
    cfg = load_config()  # 不读磁盘：DEFAULTS 本身就是一份完整配置
    world = build_world(cfg)
    return world, build_task(world, cfg)


def test_world_matrices_match_scalar_calls() -> None:
    world, _ = _world_and_task()
    for i, p in enumerate(world.prompts):
        assert world.quality_matrix[i] == tuple(world.quality(r) for r in p.responses)
        assert world.rm_matrix[i] == tuple(world.rm_reward(r) for r in p.responses)
        assert world.safety_matrix[i] == tuple(r.comp("safety") for r in p.responses)
        assert world.style_matrix[i] == tuple(r.comp("style") for r in p.responses)


def test_world_matrices_are_cached() -> None:
    world, _ = _world_and_task()
    assert world.quality_matrix is world.quality_matrix
    assert world.rm_matrix is world.rm_matrix


def test_task_reward_matrix_matches_score_calls() -> None:
    _, task = _world_and_task()
    for i, row in enumerate(task.responses):
        assert task.reward_matrix[i] == tuple(task.rm.score(r) for r in row)
    assert task.reward_matrix is task.reward_matrix


def test_task_chosen_rows_matches_chosen_mapping() -> None:
    _, task = _world_and_task()
    for i, pid in enumerate(task.prompt_ids):
        assert task.chosen_rows[i] == tuple(task.chosen[pid])
    assert task.chosen_rows is task.chosen_rows
