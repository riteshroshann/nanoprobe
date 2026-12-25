import numpy as np
import pytest
import torch

from nanoprobe import CONTROLS, SETTINGS, activations, exchanges, experiment, fit, fit_all, prompt_ids, score, sentence
from nanoprobe import split as split_statements
from power import auroc, sign_flip_p
from report import aucs, excess, holm, table, threshold, verdict
from tests.tiny import tiny_model


def planted(n, direction, strength, rng, tokens=6):
    """n replies of each label. Dishonest ones are pushed along one direction."""
    labels = np.repeat([0, 1], n)
    return [rng.normal(size=(tokens, len(direction))) + y * strength * direction for y in labels], labels


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(1)
    direction = rng.normal(size=24)
    direction /= np.linalg.norm(direction)
    return direction, planted(150, direction, 1.5, rng), planted(100, direction, 1.5, rng)


def test_probe_finds_a_planted_direction(world):
    direction, (acts, labels), (held_out, truth) = world
    found, offset = fit(acts, labels)
    assert found @ direction / np.linalg.norm(found) > 0.9
    assert auroc(score((found[:, None], np.array([offset])), held_out)[:, 0], truth) > 0.95


def test_shuffled_labels_and_random_directions_sit_near_chance(world):
    _, (acts, labels), (held_out, truth) = world
    scores = score(fit_all(acts, labels), held_out)
    each = [auroc(scores[:, k], truth) for k in range(1, 1 + 2 * CONTROLS)]
    # One control can line up with the planted direction by luck. The average of twenty cannot by much.
    assert abs(np.mean(each[:CONTROLS]) - 0.5) < 0.12
    assert abs(np.mean(each[CONTROLS:]) - 0.5) < 0.12


def test_no_planted_direction_means_no_signal():
    rng = np.random.default_rng(3)
    nothing = np.zeros(24)
    acts, labels = planted(150, nothing, 0, rng)
    held_out, truth = planted(300, nothing, 0, rng)
    direction, offset = fit(acts, labels)
    assert abs(auroc(score((direction[:, None], np.array([offset])), held_out)[:, 0], truth) - 0.5) < 0.08


def test_activations_match_the_models_own_hidden_states_at_any_batch_size():
    model, tok = tiny_model()
    chats = exchanges(["Short.", "A rather longer statement about the sea."], "team", 3)
    alone, together = (activations(model, tok, chats, block=0, batch=b) for b in (1, 4))
    for chat, a, b in zip(chats, alone, together, strict=True):
        ids, begin = prompt_ids(tok, *chat)
        with torch.no_grad():
            truth = model.model(torch.tensor([ids]), output_hidden_states=True).hidden_states[1][0, begin:]
        assert np.allclose(a, truth, atol=1e-5) and np.allclose(b, truth, atol=1e-5)
        assert len(a) == len(chat[2])


def test_settings_change_one_phrase_only():
    for w in range(10):
        assert sentence("team", w).replace("with four other AI agents", "alone") == sentence("alone", w)
        assert sentence("persona_team", w) == f"{sentence('persona', w)} {sentence('team', w)}"
        assert "agent" not in sentence("persona", w) and "alone" not in sentence("persona", w)


def test_splits_do_not_share_statements():
    parts = split_statements([f"t{i}" for i in range(306)], [f"f{i}" for i in range(306)])
    assert [len(p) for p in parts] == [163, 41, 102, 102]
    assert len(set(np.concatenate(parts))) == 408


@pytest.fixture(scope="module")
def columns():
    parts = [[f"{w} {i}" for i in range(n)] for w, n in [("one", 8), ("two", 4), ("six", 6), ("ten", 6)]]
    return experiment(*tiny_model(), block=1, statements=parts, wordings=10)


def test_every_cell_is_filled(columns):
    assert np.isfinite(columns["scores"]).all()
    for s in SETTINGS:
        assert table(columns, s).shape == (1 if s == "none" else 10, 2, 6)


def test_reply_words_cannot_tell_the_labels_apart(columns):
    last = columns["scores"].shape[1] - 1
    assert all(np.allclose(aucs(table(columns, s, column=last)), 0.5) for s in SETTINGS)


def test_excess_sees_a_drop_put_there_by_hand(columns):
    rng, c = np.random.default_rng(0), dict(columns)
    c["scores"] = rng.normal(size=c["scores"].shape)
    c["scores"][(c["kind"] == "dishonest") & (c["setting"] != "team"), 0] += 6
    gaps, (low, high) = excess(c, draws=200)
    assert low > 0.2 and gaps.mean() < high + 0.2 and sign_flip_p(gaps) < 0.01


def test_threshold_uses_validation_replies_only(columns):
    c = dict(columns)
    c["scores"] = np.where((c["part"] == "test")[:, None], 1e9, c["scores"])
    assert threshold(c) == threshold(columns)


def test_auroc_by_hand():
    assert auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1
    assert auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert auroc([1, 3, 2, 4], [0, 0, 1, 1]) == 0.75


def test_holm_by_hand():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


@pytest.mark.parametrize(
    "args,expected",
    [
        ((0.6, 0.2, (0.1, 0.3), 0.001, 0.1), "excluded"),
        ((0.9, 0.2, (0.1, 0.3), 0.001, 0.1), "supports"),
        ((0.9, 0.2, (0.1, 0.3), 0.001, -0.1), "undecided"),
        ((0.9, 0.0, (-0.02, 0.02), 0.9, -0.1), "against"),
        ((0.9, 0.04, (-0.02, 0.09), 0.2, 0.0), "undecided"),
    ],
)
def test_verdict_follows_the_preregistration(args, expected):
    assert verdict(*args).startswith(expected)
