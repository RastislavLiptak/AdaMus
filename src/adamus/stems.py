"""The stems of a song, by the names the separation gives them, and what each is to the music:
which carry its rest, which sings, and in what order they are shown.

At rest the bed of the song plays alone, the same all along, so that rest is one sound that
stays and any other is focus (bed_of): every stem heard nearly all along (BED_HEARD), the calm
part of the music, however many or few, but the drums and the vocals, which beat or sing; what
comes and goes draws the ear, as a high and bright sound does, while a steady one stays behind
(auditory salience). With fewer than BED_LEAST of them those heard the most join them, so that a
melody plays over the foundation: the bass alone was too empty to be music, all but the drums
and the vocals too full to be rest (2026-12-01). Whatever stems a song has, it has a bed: the
drums and the vocals only in a song of nothing else. Where it must carry more for a part of the
song to loop, the stems join it in the order they carry the rest (ranked), the drums and the
vocals last, only where nothing else lets a part loop; how loud it plays at rest is
song_analysis.rest_of. In focus every stem plays (gain_of). The vocals (VOICE) change where they
pause (realtime.song_mixer). The stems are shown the drums first, then the instruments, the
vocals, any stem not named here (as a song a session keeps may have), and the other instruments
last.

Measured on the 25 songs of MoisesDB as the separation gives them (2026-12-02), the median of
each stem: the bass is heard in 88 % of a song with its spectrum centred at 134 Hz, the piano in
92 % at 864 Hz, the guitar in 87 % at 1485 Hz; the other instruments (68 %, 1386 Hz) come and
go. The bed is two or three stems, the bass with the piano, the guitar or the other instruments
in 24 of the 25 songs; the jukebox plays 84 % of a song's beats on it (median, 50 % at least).
"""

from adamus import constants as c

VOICE = "vocals"
NEVER_BED = ("drums", VOICE)  # they beat or sing: neither is a calm sound that stays
BED_HEARD = 0.8  # share of a song a stem is heard in to be steady
BED_LEAST = 2  # a foundation and a melody over it
SHOWN_FIRST = ("drums", "bass", "guitar", "piano", VOICE)
SHOWN_LAST = ("other",)


def ranked(heard: dict[str, float], register: dict[str, float]) -> list[str]:
    """The stems by name, of the share of the song each is heard in and where its spectrum is
    centred while it is (Hz), in the order they carry the rest: those that may before the drums
    and the vocals; of each, the steady ones lowest first, then the others heard
    most first."""

    def order(name: str) -> tuple[bool, bool, float]:
        steady = heard[name] >= BED_HEARD
        return name in NEVER_BED, not steady, register[name] if steady else -heard[name]

    return sorted(heard, key=order)


def bed_of(heard: dict[str, float], register: dict[str, float]) -> list[str]:
    """The stems that carry the rest, as ``ranked`` has them: every steady one that may, at least
    BED_LEAST of those that may where the song has them, or else the first of all; none only of
    a song without stems."""
    order = ranked(heard, register)
    may = [name for name in order if name not in NEVER_BED]
    steady = [name for name in may if heard[name] >= BED_HEARD]
    return (steady if len(steady) >= BED_LEAST else may[:BED_LEAST]) or order[:1]


def gain_of(name: str, state: str, rest: dict[str, float]) -> float:
    """How loud the stem ``name`` plays in ``state``, the stems of the bed as loud as ``rest``
    says at rest, the others silent there."""
    return 1.0 if state == c.FOCUS else rest.get(name, 0.0)


def shown(names: list[str]) -> list[str]:
    """The stems ``names`` in the order they are shown."""
    known = (*SHOWN_FIRST, *SHOWN_LAST)
    unknown = [name for name in names if name not in known]
    first = [name for name in SHOWN_FIRST if name in names]
    return [*first, *unknown, *(name for name in SHOWN_LAST if name in names)]


def title_of(name: str) -> str:
    """How a stem is called where it is shown: "vocals" as "Vocals", "backing_vocals" (a name a
    song a session keeps may have) as "Backing Vocals"."""
    return name.replace("_", " ").title()
