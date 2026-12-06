// The tracks of a part marked, as the timeline shows them, in their groups, which fold away, but
// only from the start of the part to its end, across the width there is, and no higher than a
// sheet has room for (past that, they scroll): to look at them in detail, with no ruler, as the
// part's controls above say its times. The playhead of the part's own player runs across them,
// and a click or a drag on the lanes puts it there, within the sound of the part.
import SwiftUI

struct MarkedPartTracks: View {
    let part: MarkedPart
    /// The groups of the part's tracks, with only those.
    let groups: [TrackGroup]
    let pyramids: TrackPyramids
    /// The sound of the part; none: there is none to play.
    let player: PartPlayer?
    @State private var folded: Set<String> = []
    @State private var width: CGFloat = 0  // of the lanes

    var body: some View {
        let rows = TimelineRow.rows(of: groups, folded: folded)
        let scale = TimeScale(leading: part.startS, pointsPerSecond: width / (part.endS - part.startS))
        ScrollView(.vertical) {
            HStack(alignment: .top, spacing: 0) {
                TrackNames(rows: rows, folded: $folded, electrodes: nil)
                    .frame(width: Metrics.trackNames)
                LaneTile(
                    rows: rows, pyramids: pyramids, start: part.startS, pointsPerSecond: scale.pointsPerSecond
                )
                .equatable()
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0).onChanged { player?.seek(to: scale.time(at: $0.location.x)) }
                )
                .onGeometryChange(for: CGFloat.self) {
                    $0.size.width
                } action: {
                    width = $0
                }
            }
            .frame(height: rows.reduce(0) { $0 + $1.height })
        }
        .frame(maxHeight: Metrics.markedPartTracks)
        .fixedSize(horizontal: false, vertical: true)
        .overlay(alignment: .topLeading) {
            if let player {
                PlayheadLine(time: player.time, scale: scale, width: width)
                    .padding(.leading, Metrics.trackNames)
                    .allowsHitTesting(false)
            }
        }
    }

    /// The groups with a track of ``tracks`` (nil: every track), each with only those.
    nonisolated static func groups(of groups: [TrackGroup], under tracks: [String]?) -> [TrackGroup] {
        guard let tracks else { return groups }
        return groups.compactMap { group in
            let marked = group.tracks.filter { tracks.contains($0.id) }
            return marked.isEmpty ? nil : TrackGroup(title: group.title, colour: group.colour, tracks: marked)
        }
    }
}
