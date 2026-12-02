// A song of the library, beside the list, laid out as Apple Music lays out an album and Logic Pro
// its tracks, the most important at the top and on the leading side (HIG "Layout"): its cover,
// and beside it its title, its artist, how many stems it has and how long it is; under them, as
// wide as the window, the song and each of its stems on one time, each a row of a mixer: a header
// with its name on a button, which for the song plays it or pauses it and for a stem mutes it
// (its track faded while it is: HIG "Toggles"), and its track beside it. A click or a
// drag along any track puts the song there. Its toolbar deletes it, as that of a session does,
// and opens the editor, where everything of it is changed (SongEditor).
import SwiftUI

struct SongView: View {
    let song: Song
    let library: LibraryModel

    var body: some View {
        let (sound, cover) = library.api.song(song)
        ScrollView {
            VStack(alignment: .leading, spacing: Metrics.Spacing.page) {
                HStack(spacing: Metrics.Spacing.page) {  // what it is, by the middle of its cover
                    Cover(picture: cover, side: Metrics.SongPage.cover)
                        .shadow(radius: Metrics.Sound.coverShadow, y: Metrics.Spacing.line)
                    VStack(alignment: .leading, spacing: Metrics.Spacing.tight) {
                        Text(song.title).font(.largeTitle).fontWeight(.bold).lineLimit(2)
                        Text(song.artist ?? unknownArtist).font(.title2).foregroundStyle(.secondary)
                        Text("\(song.stems.count) stems, \(ValueFormatting.clock(song.lengthS))")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 0)
                }
                SongMixer(song: song, sound: sound, player: library.player)
            }
            .padding(Metrics.Spacing.page)
            .frame(maxWidth: Metrics.SongPage.widest)
            .frame(maxWidth: .infinity)  // in the middle once the window is wider still
        }
        .toolbar {
            ToolbarItem {
                Button("Delete…", systemImage: "trash") { library.askToDelete(song.id) }
                    .foregroundStyle(.red)
                    .help("Delete This Song")
            }
            ToolbarSpacer(.fixed)
            ToolbarItem {
                Button("Edit…", systemImage: "pencil") { Task { await library.edit(song.id) } }
                    .help("Edit This Song")
            }
        }
    }
}

/// The song and each of its stems on one time, as the rows of a mixer, with the time played and
/// left under the song. As it plays, the player is asked where it is as each frame is drawn
/// (SwiftUI's TimelineView), as SoundPosition does.
struct SongMixer: View {
    let song: Song
    let sound: Sound
    let player: SoundPlayer

    var body: some View {
        GroupBox {
            WhilePlaying(song: song, sound: sound, player: player) { time in
                let muted = player.muted(in: sound)
                Grid(alignment: .leading, horizontalSpacing: Metrics.Spacing.large, verticalSpacing: 0) {
                    GridRow {
                        play().font(.headline)
                        VStack(alignment: .leading, spacing: Metrics.Spacing.small) {
                            track(song.loudness, "song", time: time).frame(height: Metrics.SongPage.songTrack)
                            PlayedAndLeft(time: time, lengthS: song.lengthS)
                        }
                    }
                    .padding(.vertical, Metrics.Spacing.regular)
                    ForEach(song.stems, id: \.track) { stem in
                        let silent = muted.contains(stem.track)
                        Divider()
                        GridRow {
                            mute(stem, silent)
                            track(stem.loudness, stem.title, time: time)
                                .frame(height: Metrics.SongPage.stemTrack)
                                .opacity(silent ? Metrics.SongPage.muted : 1)
                        }
                        .padding(.vertical, Metrics.Spacing.small)
                    }
                }
                .padding(.horizontal, Metrics.Spacing.small)
            }
        }
    }

    private func track(_ loudness: [Double?], _ name: String, time: Double) -> some View {
        SeekableTrack(loudness: loudness, name: name, song: song, sound: sound, player: player, time: time)
    }

    /// The name of a row, after its symbol: every symbol as wide, so that the names line up.
    private func header(_ title: String, symbol: String) -> some View {
        Label {
            Text(title)
        } icon: {
            Image(systemName: symbol).frame(width: Metrics.SongPage.symbol, alignment: .leading)
        }
    }

    /// The name of the song, on the button that plays it or pauses it.
    private func play() -> some View {
        let playing = player.plays(sound)
        return Button {
            player.toggle(sound)
        } label: {
            header("Song", symbol: playing ? "pause.fill" : "play.fill")
        }
        .buttonStyle(.borderless)
        .playsTheSong(playing)
    }

    /// The stem's name, on a button that mutes it, or lets it be heard again, as a mixer does.
    private func mute(_ stem: Stem, _ muted: Bool) -> some View {
        Button {
            player.mute(stem.track, in: sound, !muted)
        } label: {
            header(stem.title, symbol: muted ? "speaker.slash.fill" : "speaker.wave.2.fill")
                .foregroundStyle(muted ? .secondary : .primary)
        }
        .buttonStyle(.borderless)
        .accessibilityLabel(muted ? "Unmute \(stem.title)" : "Mute \(stem.title)")
        .help(muted ? "Hear the \(stem.title.lowercased()) again" : "Mute the \(stem.title.lowercased())")
    }
}
