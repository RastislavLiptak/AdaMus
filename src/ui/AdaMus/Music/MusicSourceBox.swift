// The source of the music of a session on its overview: its song as the session kept it when its
// music began, whatever the library holds since (its sound, its title, artist and picture): the
// cover, played from the button on it, the title and the artist beside it, and the sound track.
// What the session played is on its timeline.
import SwiftUI

struct MusicSourceBox: View {
    let song: Song
    let sound: Sound
    let cover: URL?
    /// The session's: it pauses the song as the overview is left (SessionModel).
    let player: SoundPlayer

    var body: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: Metrics.Spacing.regular) {
                Label {
                    Text("Music Source")
                } icon: {
                    Image(systemName: "circle.fill").imageScale(.small).foregroundStyle(Colour.pink.color)
                }
                .font(.headline)
                HStack(alignment: .top, spacing: Metrics.Spacing.page) {
                    PlayableCover(picture: cover, sound: sound, player: player)
                    VStack(alignment: .leading, spacing: Metrics.Spacing.small) {
                        SongHeading(title: song.title, artist: song.artist)
                        SoundPosition(song: song, sound: sound, player: player)
                    }
                }
            }
            .padding(Metrics.Spacing.small)
        }
    }
}

/// The title of a song, and its artist under it.
struct SongHeading: View {
    let title: String
    let artist: String?

    var body: some View {
        VStack(alignment: .leading, spacing: Metrics.Spacing.line) {
            Text(title).font(.title).fontWeight(.bold)
            Text(artist ?? unknownArtist).font(.title3).foregroundStyle(.secondary)
        }
    }
}

/// The cover with a round button on its middle that plays the sound or pauses it.
struct PlayableCover: View {
    let picture: URL?
    let sound: Sound
    let player: SoundPlayer

    var body: some View {
        Cover(picture: picture, side: Metrics.Sound.cover)
            .shadow(radius: Metrics.Sound.coverShadow, y: Metrics.Spacing.line)
            .overlay {
                let playing = player.plays(sound)
                Button {
                    player.toggle(sound)
                } label: {
                    Image(systemName: playing ? "pause.fill" : "play.fill")
                        .font(.title)
                        .frame(width: Metrics.Sound.playButton, height: Metrics.Sound.playButton)
                }
                .buttonStyle(.glass)  // the system's own: the whole round takes a press
                .buttonBorderShape(.circle)
                .playsTheSong(playing)
            }
    }
}

/// Where the sound is: its sound track, and the time played and left under it. As it plays, the
/// player is asked where it is as each frame is drawn (SwiftUI's TimelineView, not the timeline
/// of a session), and only this is worked out again; paused, nothing is, and it shows where the
/// player stopped.
struct SoundPosition: View {
    let song: Song
    let sound: Sound
    let player: SoundPlayer

    var body: some View {
        WhilePlaying(song: song, sound: sound, player: player) { time in
            VStack(alignment: .leading, spacing: Metrics.Spacing.small) {
                SeekableTrack(
                    loudness: song.loudness, name: "song", song: song, sound: sound, player: player, time: time
                )
                .frame(height: Metrics.Sound.track)
                PlayedAndLeft(time: time, lengthS: song.lengthS)
            }
        }
    }
}

/// What shows where the sound at ``sound`` is: worked out again as each frame is drawn while it
/// plays (SwiftUI's TimelineView), once while it does not; given the time in it.
struct WhilePlaying<Content: View>: View {
    let song: Song
    let sound: Sound
    let player: SoundPlayer
    @ViewBuilder let content: (Double) -> Content

    var body: some View {
        SwiftUI.TimelineView(.animation(paused: !player.plays(sound))) { _ in
            content(min(player.time(of: sound), song.lengthS))
        }
    }
}

/// A sound track of the song, which a click or a drag puts the sound at ``sound`` at.
struct SeekableTrack: View {
    let loudness: [Double?]
    let name: String
    let song: Song
    let sound: Sound
    let player: SoundPlayer
    let time: Double

    var body: some View {
        SoundTrack(loudness: loudness, lengthS: song.lengthS, shown: time, name: name) {
            player.seek(to: $0, in: sound)
        }
        .padding(.horizontal, -Metrics.Sound.grab)  // its margins, where a drag may begin
    }
}

extension View {
    /// What a button that plays the song or pauses it says it does.
    func playsTheSong(_ playing: Bool) -> some View {
        accessibilityLabel(playing ? "Pause Song" : "Play Song")
            .help(playing ? "Pause the song" : "Play the song")
    }
}
