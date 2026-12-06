// The comments on parts of the session in the inspector beside the timeline, kept as a log of
// issues, as the margin of a document shows them, each with its replies: its part and tracks
// (clicked, the playhead goes to its start), whether it is resolved (resolved, it is dimmed and
// takes no reply until it is open again), then who wrote each entry and when, and what, which
// stays as it was written; a reply is written under them, Return beginning a new line, and sent
// by its button, the primary one there, as a comment is in the sheet it is written in. An entry
// is deleted by its button once asked again (HIG "Alerts": it cannot be undone), the first with
// its replies. Beside whether it is resolved, a comment also says, in a popover (HIG
// "Popovers": a little information, for a moment), which it is and where its part lies, and
// copies that, so that it can be pointed at elsewhere (in a message to Claude, say): once for
// the comment and its replies, which are on the same part. A comment just added is scrolled to,
// once.
import SwiftUI

struct CommentsList: View {
    let comments: CommentsModel
    let timeline: TimelineModel

    var body: some View {
        if comments.all.isEmpty, comments.problem == nil {
            ContentUnavailableView(
                "No Comments", systemImage: "text.bubble",
                description: Text("Drag across the timeline with Shift or Option held to mark a part to comment on."))
        } else {
            ScrollViewReader { proxy in
                Form {
                    if let problem = comments.problem {
                        Label(problem, systemImage: "xmark.octagon").foregroundStyle(.red)
                    }
                    ForEach(comments.all) { comment in
                        Section {
                            ForEach(comment.entries) { entry in
                                let deletion = CommentsModel.Deletion(entry: entry, comment: comment)
                                CommentEntryRow(
                                    entry: entry, isComment: deletion.isComment, isResolved: comment.resolved
                                ) { comments.deleting = deletion }
                            }
                            if !comment.resolved {
                                ReplyField { await comments.reply($0, to: comment) }
                            }
                        } header: {
                            header(of: comment)
                        }
                        .id(comment.id)
                    }
                }
                .formStyle(.grouped)
                .onChange(of: comments.added, initial: true) { _, added in
                    if let added {
                        withAnimation { proxy.scrollTo(added, anchor: .top) }
                        comments.added = nil  // the list, shown again, stays where it is left
                    }
                }
            }
            .alert(
                comments.deleting?.isComment == true ? "Delete Comment?" : "Delete Reply?",
                isPresented: Binding(get: { comments.deleting != nil }, set: { if !$0 { comments.deleting = nil } }),
                presenting: comments.deleting
            ) { asked in
                // no default: a Return pressed by chance deletes nothing (HIG "Alerts")
                Button("Delete", role: .destructive) { Task { await comments.delete(asked) } }
                Button("Cancel", role: .cancel) {}
            } message: { asked in
                Text(
                    asked.isComment
                        ? "The comment and its replies are deleted. You can’t undo this action."
                        : "The reply is deleted. You can’t undo this action.")
            }
        }
    }

    /// Where the comment lies, which puts the playhead at its start; what it is; and whether it is
    /// resolved.
    private func header(of comment: Comment) -> some View {
        HStack {
            Button("\(comment.part.span) · \(timeline.titles(of: comment.tracks))") {
                timeline.seek(to: comment.startS)
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            .help("Go to This Part")
            Spacer()
            CommentInfo(comment: comment, tracks: timeline.titles(of: comment.tracks)) {
                try await comments.excerpt(of: comment)
            }
            Button(
                comment.resolved ? "Reopen" : "Resolve",
                systemImage: comment.resolved ? "checkmark.circle.fill" : "checkmark.circle"
            ) {
                Task { await comments.resolve(comment, !comment.resolved) }
            }
            .buttonStyle(.borderless)
            .labelStyle(.iconOnly)  // as its neighbours: two buttons, each one symbol
            .help(comment.resolved ? "Open This Comment Again" : "Mark This Comment as Resolved")
        }
    }
}

/// An entry of a comment: who wrote it and when, and what, dimmed once the comment is resolved;
/// its button deletes it.
struct CommentEntryRow: View {
    let entry: CommentEntry
    /// Whether it is the comment itself, not a reply: deleted, its replies go with it.
    let isComment: Bool
    let isResolved: Bool
    let delete: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: Metrics.Spacing.line) {
            HStack(alignment: .firstTextBaseline) {
                Text(entry.author).font(.headline)
                if let date = entry.date {
                    Text(date, format: .dateTime.day().month().hour().minute())
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button(isComment ? "Delete Comment" : "Delete Reply", systemImage: "trash", action: delete)
                    .buttonStyle(.borderless)
                    .labelStyle(.iconOnly)
                    .help(isComment ? "Delete Comment" : "Delete Reply")
            }
            Text(entry.text)
                .textSelection(.enabled)
                .foregroundStyle(isResolved ? .secondary : .primary)
        }
    }
}

/// Which a comment is and where its part lies, said by a popover from its button, and copied
/// from there as the program writes it: the comment (its id, the file that keeps it), the
/// session, and the part, as the sheet of a part marked copies it.
struct CommentInfo: View {
    let comment: Comment
    /// The tracks it is about, by their titles.
    let tracks: String
    let read: () async throws -> String
    @State private var isShown = false
    @State private var problem: String?

    var body: some View {
        Button("Comment Info", systemImage: "info.circle") { isShown = true }
            .buttonStyle(.borderless)
            .labelStyle(.iconOnly)
            .help("Show Info About This Comment")
            .popover(isPresented: $isShown, arrowEdge: .bottom) {
                Form {
                    LabeledContent("Comment") {
                        Text(comment.id).monospaced().textSelection(.enabled)
                    }
                    LabeledContent("Part", value: comment.part.span)
                    LabeledContent("Tracks", value: tracks)
                    LabeledContent("Reference") {
                        CopyButton(read: read, problem: $problem)
                    }
                    if let problem {
                        Label(problem, systemImage: "xmark.octagon").foregroundStyle(.red)
                    }
                }
                .formStyle(.grouped)
                .scrollDisabled(true)
                .frame(width: Metrics.commentInfo)
                .fixedSize(horizontal: false, vertical: true)
            }
    }
}

/// Where a reply to a comment is written, Return beginning a new line: sent by its button, then
/// emptied; kept when it could not be sent.
struct ReplyField: View {
    let reply: (String) async -> Bool
    @State private var draft = ""
    @State private var isSending = false

    var body: some View {
        HStack(alignment: .bottom) {
            CommentEditor(title: "Reply", prompt: "Reply", text: $draft)
            Button("Reply", action: send)
                .buttonStyle(.borderedProminent)
                .disabled(text.isEmpty || isSending)
        }
    }

    private var text: String { draft.trimmingCharacters(in: .whitespacesAndNewlines) }

    private func send() {
        guard !text.isEmpty, !isSending else { return }
        let sent = text
        isSending = true
        Task {
            if await reply(sent) { draft = "" }
            isSending = false
        }
    }
}
