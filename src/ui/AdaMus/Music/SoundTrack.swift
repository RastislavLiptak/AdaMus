// What shows a sound alike wherever it is: the cover of a song, its picture or a note where it
// has none, as Apple Music shows a song; the sound track (how loud along it, what has played
// bright as a slider fills), and the time played and left. A click or a drag along a track puts
// the sound there (HIG "Sliders"); a drag may begin a little beside the track, so that its very
// start and end are easy to reach.
import SwiftUI

/// How loud a sound is at the share ``share`` of its length, from ``loudness`` (equal slices of
/// it): between two slices, as far from each as it lies; nil where it is not heard (the slice it
/// lies nearest has no loudness), and next to such a slice as loud as the other.
func level(at share: Double, in loudness: [Double?]) -> Double? {
    guard let last = loudness.indices.last else { return 0 }
    let place = min(max(share * Double(loudness.count) - 0.5, 0), Double(last))
    let below = Int(place)
    let above = min(below + 1, last)
    guard let low = loudness[below], let high = loudness[above] else {
        return loudness[Int(place.rounded())]
    }
    return low + (high - low) * (place - Double(below))
}

/// What a song whose artist is not known is said to be by, as Apple Music says it.
let unknownArtist = "Unknown Artist"

/// The picture of the song, ``side`` wide and high; where it has none, or it cannot be read, a
/// note, as Apple Music shows a song without one.
struct Cover: View {
    let picture: URL?
    let side: CGFloat

    var body: some View {
        Group {
            if let picture {
                AsyncImage(url: picture) { phase in
                    switch phase {
                    case .success(let image): image.resizable().aspectRatio(contentMode: .fill)
                    case .empty: Rectangle().fill(.quaternary)
                    case .failure: note
                    @unknown default: note
                    }
                }
            } else {
                note
            }
        }
        .frame(width: side, height: side)
        .clipShape(.rect(cornerRadius: side * Metrics.Sound.coverRounding))
    }

    private var note: some View {
        Rectangle()
            .fill(.quaternary)
            .overlay {
                Image(systemName: "music.note")
                    .font(.system(size: side * Metrics.Sound.noteShare))
                    .foregroundStyle(.secondary)
            }
            .accessibilityHidden(true)
    }
}

/// The time played of a sound, and under the end of its track the time left.
struct PlayedAndLeft: View {
    let time: Double
    let lengthS: Double

    var body: some View {
        HStack {
            Text(ValueFormatting.clock(time))
            Spacer()
            Text("−" + ValueFormatting.clock(lengthS - time))
        }
        .font(.caption)
        .foregroundStyle(.secondary)
        .monospacedDigit()
    }
}

/// How loud the sound is along it: the bars faint, and what has played over them bright, up to a
/// line where the sound is. Drawn once; as the sound plays, only how much of the bright bars
/// shows and where the line is change. A click or a drag along it puts the sound there.
struct SoundTrack: View {
    let loudness: [Double?]  // nil where the sound is not heard: no bar there
    let lengthS: Double
    let shown: Double
    let name: String
    let seek: (Double) -> Void
    @State private var width: CGFloat = 0

    var body: some View {
        // scaled and moved as they are drawn, which lays nothing out again
        let share = min(max(shown / lengthS, 0), 1)
        ZStack(alignment: .leading) {
            SoundBars(loudness: loudness).equatable().opacity(Metrics.Sound.unplayed)
            SoundBars(loudness: loudness).equatable()
                .mask { Rectangle().scaleEffect(x: share, y: 1, anchor: .leading) }
            Rectangle()
                .fill(.primary)
                .frame(width: Metrics.Sound.playhead)
                .offset(x: width * share - Metrics.Sound.playhead / 2)
        }
        .onGeometryChange(for: CGFloat.self) {
            $0.size.width
        } action: {
            width = $0
        }
        .padding(.horizontal, Metrics.Sound.grab)
        .contentShape(.rect)
        .gesture(DragGesture(minimumDistance: 0).onChanged { seek(seconds(at: $0.location.x)) })
        .accessibilityElement()
        .accessibilityLabel("\(name.capitalized) Track")
        .accessibilityValue("\(ValueFormatting.clock(shown)) of \(ValueFormatting.clock(lengthS))")
        .accessibilityAdjustableAction { direction in
            let step = direction == .increment ? Metrics.Sound.step : -Metrics.Sound.step
            seek(min(max(shown + step, 0), lengthS))
        }
    }

    /// The time at ``x`` of the track with its margins: either margin, its end.
    private func seconds(at x: CGFloat) -> Double {
        width > 0 ? min(max((x - Metrics.Sound.grab) / width, 0), 1) * lengthS : 0
    }
}

/// How loud the sound is along it, in bars all as wide and as far apart, as many as fit: a wider
/// track has more of them, not wider ones. Each is as loud as the sound where it lies, and none
/// is where it is not heard.
struct SoundBars: View, Equatable {
    let loudness: [Double?]

    var body: some View {
        Canvas { context, size in
            let pitch = Metrics.Sound.bar + Metrics.Sound.barGap
            let count = Int((size.width + Metrics.Sound.barGap) / pitch)
            for index in 0..<count {
                let share = (Double(index) + 0.5) / Double(count)
                guard let heard = level(at: share, in: loudness) else { continue }
                // a stem may be louder than the loudest slice of its song: no bar past its lane
                let height = max(Metrics.Sound.leastBar, min(heard, 1)) * size.height
                let bar = CGRect(
                    x: CGFloat(index) * pitch, y: (size.height - height) / 2, width: Metrics.Sound.bar,
                    height: height)
                context.fill(Capsule().path(in: bar), with: .color(.secondary))
            }
        }
    }
}
