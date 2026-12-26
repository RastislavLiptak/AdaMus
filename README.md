# AdaMus

AdaMus plays a song you choose and lets it follow your EEG, measured in real time by a Muse
headset: its calm, steady instruments while you rest, the whole song while you focus, for as long
as you like. Each session is stored with everything it recorded, and the app shows its results and
plays it back on a timeline.

## Datasets

A session can also run without a headset: a recording from the `data/` folder is played in its
place. `data/<dataset>/<recording>/` holds the samples of every electrode (`eeg.csv`) and what
the person was doing meanwhile (`protocol.yaml`), against which the session is evaluated.

| Dataset | Source |
|---|---|
| `own_recordings` | Your own sessions with the headset, each stored to be played again. They are the biodata of the people who wore it, so they are never put into git. |
| `synthetic` | A computed signal, for the tests. |
| `wearable_monitoring_n_back` | People with a Muse (the 2016 model) doing blocks of an n-back task with breaks, from [Regulation of Brain Cognitive States through Auditory, Gustatory, and Olfactory Stimulation with Wearable Monitoring](https://physionet.org/content/brain-wearable-monitoring/1.0.0/) by Fekri Azgomi et al., under the [Open Data Commons Attribution License v1.0](https://physionet.org/content/brain-wearable-monitoring/view-license/1.0.0/). |
| `office_mental_workload` | People with a Muse S watching a relaxing video and doing an n-back task, from [Measuring and Quantifying Mental Workload and Stress in Everyday Situations, focusing on typical office activities](https://doi.org/10.5281/zenodo.15681263) by Anders, Bhaduri and Arnrich, under the [Creative Commons Attribution 4.0 License](https://creativecommons.org/licenses/by/4.0/). |

The published recordings were cut and resampled from the original files; no electrode was left out.

## Models

Each model lies in its own folder in `models/`.

| Model | What it is used for | Source |
|---|---|---|
| `focus_detector` | During a session, it tells from the EEG whether you focus or rest. | Trained by the program on the original recordings of the dataset `wearable_monitoring_n_back`, which it downloads into the same folder. |
| `stem_separator` | When you add a song, it separates the recording into its instruments and vocals, the stems. | [BS-RoFormer SW](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed) |
| `beat_tracker` | When you add a song, it finds its beats and bars, so that the music can jump within the song without breaking the rhythm. | [Beat This!](https://github.com/CPJKU/beat_this) |
| `line_detector` | When you add a song, it finds the lines of the lyrics, so that the vocals can fade out at the end of a line. | [LyricsAlignment-MTL](https://github.com/jhuang448/LyricsAlignment-MTL) |

## Configuration

The settings are in `config.yaml`. The songs you add are stored in `library/`, the sessions in
`sessions/`.

## License

[MIT](LICENSE). It covers neither the datasets in `data/` nor the models the program downloads.

## Requirements

| | |
|---|---|
| Computer | A Mac with Apple silicon and macOS 26 or later. |
| Python | 3.12 |
| Tools | Xcode, to build the app. |
| Internet | For the installation and the first start, which downloads several gigabytes. |
| Headset | The Muse named in `config.yaml`, or none: then a recording of a dataset is played. |

## Running

Once, in a terminal:

```sh
git clone https://github.com/RastislavLiptak/AdaMus.git
cd AdaMus
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
sh scripts/build_app.sh
```

Then open `AdaMus.app` in the project folder. It runs the program of the folder it lies in. To
open it from elsewhere, such as Applications, put an alias there, not the app itself.

## Tests

Start AdaMus once before testing: the tests need its models.

| Command | What it runs |
|---|---|
| `.venv/bin/pytest` | Every test. |
| `.venv/bin/pytest -m fast` | The fast tests, in about a minute. |
| `.venv/bin/pytest -m slow` | The slow tests, in minutes. |
| `.venv/bin/pytest -m window` | The tests of the app's window. They use the mouse and the keyboard, so leave the Mac alone meanwhile. |
| `.venv/bin/python scripts/mutation_testing.py` | The mutation tests, in hours. |

The window tests need Automation Mode, allowed once by an administrator:

```sh
sudo automationmodetool enable-automationmode-without-authentication
```
