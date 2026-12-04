"""audio_outputs: a name read out of Core Foundation, as Core Audio hands it over."""

import pytest

from adamus import audio_outputs


class CoreFoundation:
    """Copies no name (as when it does not fit) and keeps what it was given to release."""

    def __init__(self) -> None:
        self.released: list[object] = []

    def CFStringGetCString(self, *_: object) -> int:  # noqa: N802  # as Core Foundation names it
        return 0

    def CFRelease(self, text: object) -> None:  # noqa: N802
        self.released.append(text)


class CoreAudio:
    def AudioObjectGetPropertyData(self, *_: object) -> int:  # noqa: N802  # as Core Audio does
        return audio_outputs.FINE


def test_a_name_that_cannot_be_copied_is_empty_and_is_released_all_the_same(monkeypatch):
    foundation = CoreFoundation()
    monkeypatch.setattr(audio_outputs, "core_audio", lambda: (CoreAudio(), foundation))
    assert audio_outputs.name_of(7) == ""
    assert len(foundation.released) == 1


def test_a_mac_without_an_output_plays_on_none(monkeypatch):
    """Core Audio leaves the device it is asked for unknown when the system has no output."""
    monkeypatch.setattr(audio_outputs, "core_audio", lambda: (CoreAudio(), CoreFoundation()))
    assert audio_outputs.system_output() is None


class Mac:
    """Core Audio and Core Foundation of a Mac whose outputs ``listed`` are each named after
    their number; ``removed`` answers ``code`` once listed, from the question ``asked_at`` on."""

    def __init__(self, listed: list[int], removed: int, code: str, asked_at: str) -> None:
        self.listed, self.removed, self.asked_at = listed, removed, asked_at
        self.code = int.from_bytes(code.encode(), "big")

    def gone(self, device: int, question: str) -> bool:
        return device == self.removed and (question == self.asked_at or question == "name")

    def AudioObjectGetPropertyDataSize(self, device, _address, _size, _qualifier, size):  # noqa: N802
        if self.gone(device, "size"):
            return self.code
        size._obj.value = 4 * len(self.listed) if device == audio_outputs.SYSTEM else 1
        return audio_outputs.FINE

    def AudioObjectGetPropertyData(self, device, _address, _size, _qualifier, _given, value):  # noqa: N802
        if self.gone(device, "name"):
            return self.code
        if device == audio_outputs.SYSTEM:
            value[:] = self.listed
        else:
            value._obj.value = device  # the name stands for the device
        return audio_outputs.FINE

    def CFStringGetCString(self, text, buffer, _size, _encoding):  # noqa: N802
        buffer.value = f"Output {text.value}".encode()
        return 1

    def CFRelease(self, _text) -> None:  # noqa: N802
        pass


@pytest.mark.parametrize("code", ["who?", "!obj"])  # as Core Audio answered once it was removed
@pytest.mark.parametrize(
    "asked_at", ["size", "name"], ids=["before its streams", "before its name"]
)
def test_an_output_removed_while_the_outputs_are_looked_at_is_not_among_them(
    monkeypatch, code, asked_at
):
    """As headphones taken out between the list of the devices and the questions about each."""
    mac = Mac([3, 5, 8], removed=5, code=code, asked_at=asked_at)
    monkeypatch.setattr(audio_outputs, "core_audio", lambda: (mac, mac))
    assert audio_outputs.outputs() == ["Output 3", "Output 8"]


def test_a_failure_of_core_audio_other_than_a_device_removed_is_told():
    """In a look at the outputs, as when the list of the devices itself is refused."""
    with pytest.raises(audio_outputs.AdamusError) as error:
        audio_outputs.answered(int.from_bytes(b"what", "big"))
    assert not isinstance(error.value, audio_outputs.DeviceRemovedError)
