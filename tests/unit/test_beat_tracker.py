"""beat_tracker: the model that finds the beats of a song."""

from beat_this import inference

from adamus.song_models.beat_tracker import beat_tracker
from adamus.song_models.downloads import BEAT_TRACKER

PACKAGE_MODEL = "final0"  # the one Beat This! finds the beats with unless told another


def test_the_model_is_the_one_its_package_downloads():
    """A release of the package that moved on to another is noticed here."""
    assert f"{inference.CHECKPOINT_URL}/{PACKAGE_MODEL}.ckpt" == BEAT_TRACKER.url


def test_the_model_is_loaded_from_its_own_folder(monkeypatch):
    """Called by a name, the package would keep one of its own outside the project."""
    given: list[dict[str, str]] = []
    monkeypatch.setattr(inference, "Audio2Beats", lambda **told: given.append(told))
    beat_tracker.__wrapped__()
    assert given == [{"checkpoint_path": str(BEAT_TRACKER.path), "device": "cpu"}]
