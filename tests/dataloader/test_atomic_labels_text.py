"""Atomic sampling config, the text choice from the sample Generator, the instruction format (ported from egosteer)."""

import numpy as np
import pytest

from openwam.dataloader.utils.atomic_labels import AtomicSamplingConfig, TextMode, draw_text_choice, format_instruction


def config(**overrides):
    """Returns: AtomicSamplingConfig with valid values, some replaced by ``overrides``."""
    values = dict(
        min_remaining_frames=8,
        transition_frames=10,
        min_step_actions=16,
        text_mode_probabilities={"goal_and_step": 0.4, "step": 0.4, "goal": 0.2},
        level_probabilities=[0.25, 0.25, 0.25, 0.25],
        require_all_episodes_labeled=False,
    )
    return AtomicSamplingConfig(**{**values, **overrides})


def test_instruction_formats():
    assert format_instruction(TextMode.GOAL_AND_STEP, "Cap the pen.", "Grasp the pen.") == "GOAL: Cap the pen. STEP: Grasp the pen."
    assert format_instruction(TextMode.STEP, "Cap the pen.", "Grasp the pen.") == "Grasp the pen."
    assert format_instruction(TextMode.GOAL, "Cap the pen.", "Grasp the pen.") == "Cap the pen."


def test_same_generator_state_gives_the_same_choice():
    assert [draw_text_choice(np.random.default_rng(seed), config()) for seed in range(50)] == [draw_text_choice(np.random.default_rng(seed), config()) for seed in range(50)]


def test_zero_probability_is_never_drawn():
    only_goal = config(text_mode_probabilities={"goal_and_step": 0.0, "step": 0.0, "goal": 1.0})
    assert {draw_text_choice(np.random.default_rng(seed), only_goal).mode for seed in range(300)} == {TextMode.GOAL}
    only_level3 = config(level_probabilities=[0.0, 0.0, 1.0, 0.0])
    assert {draw_text_choice(np.random.default_rng(seed), only_level3).level for seed in range(300)} == {2}


def test_level_draw_does_not_depend_on_the_mode_probabilities():
    other_modes = config(text_mode_probabilities={"goal_and_step": 0.1, "step": 0.1, "goal": 0.8})
    assert [draw_text_choice(np.random.default_rng(seed), config()).level for seed in range(100)] == [
        draw_text_choice(np.random.default_rng(seed), other_modes).level for seed in range(100)
    ]


@pytest.mark.parametrize("overrides", [
    {"min_remaining_frames": 0},
    {"min_remaining_frames": 16.0},
    {"min_step_actions": 7},
    {"min_step_actions": 16.0},
    {"min_step_actions": True},
    {"min_remaining_frames": True},
    {"transition_frames": -1},
    {"require_all_episodes_labeled": 0},
    {"text_mode_probabilities": {"goal_and_step": 0.5, "step": 0.5}},
    {"text_mode_probabilities": {"goal_and_step": 0.4, "step": 0.4, "goal": 0.2, "other": 0.0}},
    {"text_mode_probabilities": {"goal_and_step": 0.5, "step": 0.4, "goal": 0.2}},
    {"text_mode_probabilities": {"goal_and_step": 1.2, "step": -0.4, "goal": 0.2}},
    {"level_probabilities": [0.5, 0.5]},
    {"level_probabilities": [0.3, 0.3, 0.3, 0.3]},
])
def test_bad_config_raises(overrides):
    with pytest.raises(ValueError):
        config(**overrides)


def test_generator_advances_the_same_whatever_the_mode():
    # The draws after the text choice (history offsets, jitter, caption dropout) must not depend on the mode.
    states = []
    for probabilities in ({"goal_and_step": 0.0, "step": 0.0, "goal": 1.0}, {"goal_and_step": 1.0, "step": 0.0, "goal": 0.0}):
        rng = np.random.default_rng(4)
        draw_text_choice(rng, config(text_mode_probabilities=probabilities))
        states.append(rng.bit_generator.state)
    assert states[0] == states[1]
