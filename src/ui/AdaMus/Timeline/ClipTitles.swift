// The titles of the clips of a sound in clips, which say where in its song each came from: each in
// a strip along the top of its clip, over its envelope, in a deeper shade of the clip's colour (as
// Calendar writes an event in the colour of its calendar), as legible as small text is to be
// (HIG "Dark Mode": 7:1 for small text in a colour of its own). A title stays at the left edge of
// the view while its clip goes on past it, as Logic Pro keeps the name of a region in view, so
// that every clip in view is named: drawn over the lanes for the view only, as it moves with the
// view. A title that does not fit in what is seen of its clip is not drawn; the system's tooltip
// (help(_:), HIG "Offering help") shows it at the pointer over the clip instead. VoiceOver reads
// each clip in view by its track and its title, drawn or not.
import AppKit
import SwiftUI

/// The titles of the clips in view, at the left of what is seen of each.
struct ClipTitles: View {
    let model: TimelineModel
    let rows: [TimelineRow]

    var body: some View {
        let lanes = TimeScale(leading: model.timeline.startS, pointsPerSecond: model.pointsPerSecond)
        let left = lanes.x(of: model.scrollX)
        let titles = ClipTitle.placed(in: rows, scale: lanes, from: left, width: model.plotWidth)
        ZStack(alignment: .topLeading) {
            Canvas { context, _ in
                for title in titles where title.fits {
                    let text = Text(title.text).font(ClipTitle.font).foregroundStyle(title.colour.titleColor)
                    let at = CGPoint(x: title.clip.minX + Metrics.bandTitleInset - left, y: title.strip.midY)
                    context.draw(text, at: at, anchor: .leading)
                }
            }
            .frame(width: model.plotWidth, height: rows.reduce(0) { $0 + $1.height })
            .offset(x: left)
            .allowsHitTesting(false)
            .accessibilityHidden(true)  // the tracks say what they are; the excerpt where a part lies
            ForEach(titles) { title in
                let region = Color.clear
                    .contentShape(Rectangle())
                    .frame(width: title.clip.width, height: title.clip.height)
                    .accessibilityElement()
                    .accessibilityLabel("\(title.track) \(title.text)")
                Group {
                    if title.fits { region } else { region.help(title.text) }
                }
                .position(x: title.clip.midX, y: title.clip.midY)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }
}

/// The title of a clip in view, where it is drawn down the lanes and across the whole session.
struct ClipTitle: Identifiable, Equatable {
    /// Its track, and its place among the clips of the track.
    let id: String
    let text: String
    /// The title of its clip's track.
    let track: String
    /// Of its clip's track.
    let colour: Colour
    /// What is seen of its clip.
    let clip: CGRect
    /// Whether it fits in what is seen of its clip, from its left.
    let fits: Bool

    /// The strip along the top of what is seen of its clip, which it is written in.
    var strip: CGRect { CGRect(x: clip.minX, y: clip.minY, width: clip.width, height: Metrics.strip) }

    /// Small, of even digits, and heavier, as colour takes from how legible text is.
    @MainActor static let shape = NSFont.monospacedDigitSystemFont(
        ofSize: NSFont.preferredFont(forTextStyle: .caption2).pointSize, weight: .semibold)
    @MainActor static let font = Font(shape)

    /// How wide each text was found to be written, as the titles are placed again and again.
    @MainActor private static var widths: [String: CGFloat] = [:]

    /// How wide ``text`` is written.
    @MainActor static func width(of text: String) -> CGFloat {
        if let known = widths[text] { return known }
        let width = (text as NSString).size(withAttributes: [.font: shape]).width
        widths[text] = width
        return width
    }

    /// The titles of the clips of ``rows`` that are seen from ``left`` across ``width`` of the
    /// lanes drawn at ``scale``: only the clips in view are looked at, found as they follow each
    /// other in time.
    @MainActor static func placed(in rows: [TimelineRow], scale: TimeScale, from left: CGFloat, width: CGFloat)
        -> [ClipTitle]
    {
        rows.flatMap { row -> [ClipTitle] in
            guard case .track(.clips(let track), let colour) = row.kind else { return [] }
            let first = track.clips.partitioningIndex { scale.x(of: $0.endS) > left }
            let after = track.clips.partitioningIndex { scale.x(of: $0.startS) >= left + width }
            return (first..<max(first, after)).compactMap { index in
                let clip = track.clips[index]
                let start = max(scale.x(of: clip.startS), left)
                let end = min(scale.x(of: clip.endS), left + width)
                guard let text = clip.title, end > start else { return nil }
                let seen = CGRect(
                    x: start, y: row.top + Metrics.clipInset, width: end - start,
                    height: row.height - Metrics.hairline - 2 * Metrics.clipInset)
                return ClipTitle(
                    id: "\(track.id) \(index)", text: text, track: track.title, colour: colour, clip: seen,
                    fits: Self.width(of: text) + 2 * Metrics.bandTitleInset <= seen.width)
            }
        }
    }
}
