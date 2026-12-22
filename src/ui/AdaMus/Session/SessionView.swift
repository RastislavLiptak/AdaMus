// The detail of a session: its name in place of the title of the window, renamed where it
// stands (when, how long and on what it ran are first on its overview), its overview, timeline
// or details switched by a segmented control in the toolbar (HIG "Segmented controls": to
// switch views in a toolbar); beside the timeline, its logs or the comments on its parts in the
// inspector, each shown by a button of their own. The button of the comments says how many are
// still open, by the system's badge, and shows them beside the timeline from any part. The
// toolbar also deletes the session, after the same question as the sidebar asks.
// A part once shown stays built and is only hidden: on a recorded session, that took a third off
// the work of a switch.
import SwiftUI

struct SessionView: View {
    @Bindable var session: SessionModel
    @Binding var inspector: TimelineInspector.Shown
    /// Calls the session by another name; false when it could not be.
    let rename: (String) async -> Bool
    /// Asks whether to delete the session.
    let askToDelete: () -> Void
    @State private var log = 0  // shown in the inspector
    @Environment(\.appearsActive) private var appearsActive

    var body: some View {
        ZStack {
            ForEach(SessionPart.allCases.filter(session.opened.contains)) { part in
                let shown = part == session.part
                content(of: part).opacity(shown ? 1 : 0).allowsHitTesting(shown).accessibilityHidden(!shown)
            }
        }
        .inspector(isPresented: inspectorShown) {
            if let timeline = session.timeline {
                TimelineInspector(timeline: timeline, comments: session.comments, page: inspector.page, log: $log)
                    .inspectorColumnWidth(
                        min: Metrics.inspector.min, ideal: Metrics.inspector.ideal, max: Metrics.inspector.max)
            }
        }
        // Claude may have replied to the comments meanwhile, by writing into the folder of the session
        .onChange(of: appearsActive) { _, active in
            if active { Task { await session.comments.load() } }
        }
        .navigationTitle(session.summary.name)  // of the window still, as the Window menu lists it
        .toolbar(removing: .title)
        .toolbar {
            ToolbarItem(placement: .navigation) {
                SessionNameField(name: session.summary.name, rename: rename)
            }
            .sharedBackgroundVisibility(.hidden)
            ToolbarItem(placement: .principal) {
                Picker("View", selection: $session.part) {
                    ForEach(SessionPart.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
            }
            ToolbarItem {
                Button("Delete…", systemImage: "trash", action: askToDelete)
                    .foregroundStyle(.red)
                    .help("Delete This Session")
            }
            ToolbarSpacer(.fixed)  // apart from the tools that only look at the session
            timelineTools
            ToolbarSpacer(.fixed)  // a button of its own, as Delete is
            commentsButton
        }
    }

    /// The inspector beside the timeline only, once it is read.
    private var inspectorShown: Binding<Bool> {
        Binding(get: { inspector.isShown && isSeen && session.timeline != nil }, set: { inspector.isShown = $0 })
    }

    /// Whether the inspector would be seen, if shown: beside the timeline.
    private var isSeen: Bool { session.part == .timeline }

    @ViewBuilder private func content(of part: SessionPart) -> some View {
        switch part {
        case .overview:
            ofTheDashboard {
                OverviewView(
                    dashboard: $0, electrodes: session.electrodes,
                    songFiles: { [api = session.api, id = session.summary.id] in api.song(ofSession: id, $0) },
                    player: session.music)
            }
        case .details:
            ofTheDashboard { DetailsView(dashboard: $0) }
        case .timeline:
            if let timeline = session.timeline, session.timelineProblem == nil {
                TimelineView(model: timeline, comments: session.comments, electrodes: session.electrodes)
                    .sheet(item: Binding(get: { timeline.asked }, set: { if $0 == nil { timeline.forgetMarked() } })) {
                        part in
                        MarkedPartSheet(part: part, session: session.summary.name, timeline: timeline) {
                            [api = session.api, id = session.summary.id] in
                            try await api.excerpt(of: id, from: part.startS, to: part.endS, tracks: part.tracks).text
                        } sound: { [api = session.api, id = session.summary.id] in
                            try await api.sound(of: id, from: part.startS, to: part.endS, tracks: part.tracks)
                        } comment: { [comments = session.comments] text in
                            try await comments.add(text, on: part)
                        }
                    }
            } else if let problem = session.timelineProblem {
                unreadable(problem)
            } else {
                ProgressView().frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
    }

    /// The tools of the timeline, there also beside the dashboard but off: a toolbar that
    /// changed with each switch took twice as long to switch.
    @ToolbarContentBuilder private var timelineTools: some ToolbarContent {
        let timeline = session.part == .timeline ? session.timeline : nil
        ToolbarItemGroup {
            Button("Zoom Out", systemImage: "minus.magnifyingglass") {
                timeline?.zoom(by: 1 / TimelineModel.zoomStep)
            }
            .disabled(timeline?.canZoomOut != true)
            Button("Zoom In", systemImage: "plus.magnifyingglass") {
                timeline?.zoom(by: TimelineModel.zoomStep)
            }
            .disabled(timeline?.canZoomIn != true)
            let showsLogs = inspector.shows(.logs, isSeen: isSeen)
            Button(showsLogs ? "Hide Logs" : "Show Logs", systemImage: "sidebar.trailing") {
                inspector.click(.logs, isSeen: isSeen)
            }
            .help(showsLogs ? "Hide Logs" : "Show Logs")
            .disabled(timeline == nil)
        }
    }

    /// The comments, shown beside the timeline from any part, how many are still open on its badge.
    private var commentsButton: some ToolbarContent {
        ToolbarItem {
            let showsComments = inspector.shows(.comments, isSeen: isSeen)
            Button(showsComments ? "Hide Comments" : "Show Comments", systemImage: "text.bubble") {
                let wasSeen = isSeen
                session.part = .timeline
                inspector.click(.comments, isSeen: wasSeen)
            }
            .badge(session.comments.openCount ?? 0)
            .help(showsComments ? "Hide Comments" : "Show Comments")
            .disabled(session.timelineProblem != nil)
        }
    }

    /// A part drawn from the dashboard the program describes, once it has been read.
    @ViewBuilder private func ofTheDashboard(_ content: (Dashboard) -> some View) -> some View {
        if let dashboard = session.dashboard {
            content(dashboard)
        } else if let problem = session.dashboardProblem {
            unreadable(problem)
        } else {
            ProgressView().frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private func unreadable(_ problem: String) -> some View {
        ContentUnavailableView(
            "This Session Cannot Be Read", systemImage: "exclamationmark.triangle", description: Text(problem))
    }
}

/// The name of a session where the title of the window stands: clicked, it is edited, and once
/// the editing ends (Return, or the focus gone elsewhere) the session is renamed; a name it
/// cannot have is said in an alert, and the name stays. On the Mac a title of SwiftUI cannot be
/// edited, and FocusState does not follow a field in the toolbar: the field itself says when
/// its editing ends.
struct SessionNameField: View {
    let name: String
    let rename: (String) async -> Bool
    @State private var draft: String
    @State private var isRenaming = false

    init(name: String, rename: @escaping (String) async -> Bool) {
        self.name = name
        self.rename = rename
        _draft = State(initialValue: name)
    }

    var body: some View {
        TextField("Session Name", text: $draft, onEditingChanged: { editing in if !editing { save() } })
            .onSubmit(save)
            .textFieldStyle(.plain)
            .font(.title3.weight(.semibold))
            .foregroundStyle(Color(nsColor: .labelColor))  // .primary is dimmed in the toolbar
            .fixedSize()
            .padding(.leading, Metrics.Spacing.large)  // where the title of the window stands
            .help("Rename This Session")
    }

    private func save() {
        guard !isRenaming, draft != name else { return }
        isRenaming = true
        Task {
            _ = await rename(draft)
            draft = name  // renamed, the session is shown anew under its new name
            isRenaming = false
        }
    }
}
