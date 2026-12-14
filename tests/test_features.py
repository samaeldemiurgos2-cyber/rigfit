"""resemblance(): where it looks and what counts, with a stand-in for the feature model (a patch's feature is its mean colour)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from partfit.pipeline import features  # noqa: E402

SIZE, PATCH = 64, 8
RED, BLUE, GREY = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.5, 0.5, 0.5)


class MeanColour(torch.nn.Module):
    num_prefix_tokens = 1

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        patches = torch.nn.functional.avg_pool2d(images, PATCH).flatten(2).transpose(1, 2)
        return torch.cat([patches[:, :1], patches], 1)


@pytest.fixture(autouse=True)
def stand_in(monkeypatch) -> None:
    monkeypatch.setattr(features, "_model", lambda device: (MeanColour(), torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1), SIZE))


def _picture(left=RED, right=BLUE, far=GREY) -> torch.Tensor:
    """A grey picture with a part on rows 10-30, columns 34-58, its left half one colour and its right half another; and a square far from it."""
    picture = torch.tensor(GREY).expand(SIZE, SIZE, 3).clone()
    picture[10:30, 34:46], picture[10:30, 46:58], picture[50:60, 0:10] = torch.tensor(left), torch.tensor(right), torch.tensor(far)
    return picture


def test_resemblance_compares_what_is_drawn_on_the_part_and_nothing_far_from_it_wherever_exactly_it_sits() -> None:
    mask = torch.zeros(1, SIZE, SIZE, dtype=torch.bool)
    mask[0, 10:30, 34:58] = True
    same, turned, elsewhere, a_little_off = _picture(), _picture(BLUE, RED), _picture(far=RED), torch.roll(_picture(), 4, 1)
    looks = features.resemblance(_picture()[None], mask, torch.stack([same, turned, elsewhere, a_little_off])[:, None])
    assert looks[0] == pytest.approx(1.0, abs=1e-5)  # the picture itself
    assert looks[1] < 0.8  # the part turned round: what is drawn on it is elsewhere
    assert looks[2] == looks[0]  # what differs far from the part does not count
    assert looks[3] > 0.99  # nor does a shift by less than the width of a patch


def test_resemblance_is_zero_when_no_picture_shows_the_part() -> None:
    looks = features.resemblance(_picture()[None], torch.zeros(1, SIZE, SIZE, dtype=torch.bool), torch.stack([_picture(), _picture(BLUE, RED)])[:, None])
    assert looks.tolist() == [0.0, 0.0]
