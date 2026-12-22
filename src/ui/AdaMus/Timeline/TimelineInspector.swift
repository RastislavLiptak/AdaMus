// The inspector beside the timeline: the logs of the session, one at a time by a segmented control
// over them, or the comments on its parts (CommentsList) alone, each shown by its own button in the
// toolbar (HIG "Toolbars": buttons that open nearby inspectors at its trailing edge), which hides
// it again once it shows its page, as the Format and Document buttons of Pages do. A log is in
// columns: when a line came, who wrote it and what it says, a warning or an error marked. A log
// shows the lines that came by the playhead, so that it fills as the session is played back, as a
// terminal does: it opens at its newest line and stays with the newest while it is scrolled to the
// end; scrolled up, even a little, it stays where it is. A line is copied from its menu, which does
// not touch the playback (its text is not selectable: the menu of selectable text would stand in
// for it). A Table cannot follow: it tells nothing of where it is scrolled, and takes no scroll
// anchor.
import AppKit
import SwiftUI

struct TimelineInspector: View {
    let timeline: TimelineModel
    let comments: CommentsModel
    let page: Page
    /// The log shown, by its place among them.
    @Binding var log: Int

    /// What the inspector shows: the logs, or the comments.
    enum Page: Hashable {
        case logs
        case comments
    }

    var body: some View {
        switch page {
        case .logs:
            let consoles = timeline.timeline.consoles
            VStack(spacing: 0) {
                Picker("Log", selection: $log) {
                    ForEach(Array(consoles.enumerated()), id: \.offset) { index, console in
                        Text(console.title).tag(index)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .padding()
                Group {
                    if consoles.indices.contains(log) {
                        let lines = consoles[log].lines
                        LogTable(lines: lines, heard: Self.heard(lines, by: timeline.playhead))
                            .equatable()
                            .id(log)  // another log: opened anew, at its newest line
                    }
                }
                .frame(maxHeight: .infinity)  // the picker at the top, whatever is under it
            }
        case .comments:
            CommentsList(comments: comments, timeline: timeline)
        }
    }

    /// Whether the inspector is shown, and which page: a button of the toolbar shows its page,
    /// or hides it when it is seen showing it already.
    struct Shown: Equatable {
        var isShown = false
        var page = Page.logs

        /// Whether it is seen showing ``page``, ``isSeen`` telling whether it is seen at all.
        func shows(_ page: Page, isSeen: Bool) -> Bool { isSeen && isShown && self.page == page }

        /// The button of ``page`` clicked: hidden if it is seen showing it, shown with it otherwise.
        mutating func click(_ page: Page, isSeen: Bool) {
            isShown = !shows(page, isSeen: isSeen)
            self.page = page
        }
    }

    /// How many lines of a log came by ``time``: a line at it has come. The program sends the
    /// lines in the order of their times.
    nonisolated static func heard(_ lines: [ConsoleLine], by time: Double) -> Int {
        lines.partitioningIndex { $0.timeS > time }
    }

    struct Line: Identifiable {
        let id: Int
        let line: ConsoleLine

        var symbol: (name: String, colour: Color)? {
            switch line.severity {
            case .warning: ("exclamationmark.triangle.fill", .yellow)
            case .error: ("xmark.octagon.fill", .red)
            case .debug, .info: nil
            }
        }

        var copied: String {
            [ValueFormatting.clock(line.timeS, tenths: true), line.source, line.text]
                .compactMap { $0 }.joined(separator: "\t")
        }
    }
}

/// The first ``heard`` lines of a log; drawn again only when that many changes, not as the
/// playhead moves within the same line.
struct LogTable: View, Equatable {
    let lines: [ConsoleLine]
    let heard: Int

    nonisolated static func == (one: LogTable, other: LogTable) -> Bool {
        one.heard == other.heard && one.lines == other.lines
    }

    var body: some View {
        let rows = lines.prefix(heard).enumerated().map { TimelineInspector.Line(id: $0.offset, line: $0.element) }
        VStack(spacing: 0) {
            LogRow.header
            Divider()
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(rows) { LogRow(row: $0) }
                }
            }
            .defaultScrollAnchor(.bottom, for: .initialOffset)
            // at its end, while it is there, as what it holds grows: by new lines, and by lines
            // measured once drawn, whose heights were only guessed (it opened at the end of the
            // guess otherwise, many lines short of the newest); scrolled up, it stays
            .defaultScrollAnchor(.bottom, for: .sizeChanges)
        }
    }
}

/// A line of a log in its columns, and the names of the columns over them.
struct LogRow: View {
    let row: TimelineInspector.Line

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: Metrics.Spacing.small) {
            Text(ValueFormatting.clock(row.line.timeS, tenths: true))
                .monospacedDigit()
                .frame(width: Metrics.logTime, alignment: .leading)
            Text(row.line.source ?? "")
                .foregroundStyle(.secondary)
                .frame(width: Metrics.logSource, alignment: .leading)
            HStack(alignment: .firstTextBaseline, spacing: Metrics.Spacing.tight) {
                if let symbol = row.symbol {
                    Image(systemName: symbol.name).foregroundStyle(symbol.colour)
                        .accessibilityLabel(row.line.severity.rawValue)
                }
                Text(row.line.text).font(.callout)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(.horizontal)
        .padding(.vertical, Metrics.Spacing.tight)
        .contentShape(.rect)  // the menu anywhere along the line, not only on its text
        .contextMenu {
            Button("Copy") {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(row.copied, forType: .string)
            }
        }
    }

    static var header: some View {
        HStack(spacing: Metrics.Spacing.small) {
            Text("Time").frame(width: Metrics.logTime, alignment: .leading)
            Text("Source").frame(width: Metrics.logSource, alignment: .leading)
            Text("Message").frame(maxWidth: .infinity, alignment: .leading)
        }
        .font(.headline)
        .foregroundStyle(.secondary)
        .padding(.horizontal)
        .padding(.vertical, Metrics.Spacing.tight)
    }
}
