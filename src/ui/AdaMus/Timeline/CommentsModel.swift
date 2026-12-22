// The comments on parts of a session, as the program keeps them in its folder: read when the
// timeline opens and again whenever the app comes to the front (Claude may have replied
// meanwhile, by writing into the folder); each change answers with all of them.
import Foundation
import Observation

@MainActor @Observable
final class CommentsModel {
    private let api: APIClient
    private let session: String
    private(set) var all: [Comment] = []
    /// The comments not resolved yet: those the timeline shows.
    var open: [Comment] { all.filter { !$0.resolved } }
    /// How many are not resolved yet, once they have been read.
    var openCount: Int? { isRead ? open.count : nil }
    /// Whether they have been read, at least once.
    private(set) var isRead = false
    /// Why the comments could not be read or changed, until they next are.
    private(set) var problem: String?
    /// The comment added last from this window, until the list has scrolled to it.
    var added: Comment.ID?
    /// An entry about to be deleted, once asked again in an alert over the window.
    var deleting: Deletion?

    /// An entry of ``comment`` to be deleted.
    struct Deletion {
        let entry: CommentEntry
        let comment: Comment
        /// Whether it is the comment itself, which goes with its replies.
        var isComment: Bool { entry.id == comment.entries.first?.id }
    }

    init(api: APIClient, session: String) {
        self.api = api
        self.session = session
    }

    /// The comments as they are now; while they cannot be read, how many are open is not known.
    func load() async {
        if await !changed({ try await $0.comments(of: $1) }) { isRead = false }
    }

    /// A new comment on ``part``, after the others; what the program refused is thrown, for the
    /// sheet it is written in to say.
    func add(_ text: String, on part: MarkedPart) async throws {
        let new = NewComment(startS: part.startS, endS: part.endS, tracks: part.tracks, text: text)
        all = try await api.add(new, to: session)
        isRead = true
        problem = nil
        added = all.last?.id
    }

    /// A reply after the entries of ``comment``; false when it could not be sent, as ``problem`` says.
    func reply(_ text: String, to comment: Comment) async -> Bool {
        await changed { try await $0.reply(text, to: comment.id, of: $1) }
    }

    /// ``comment`` resolved, or (false) open again.
    func resolve(_ comment: Comment, _ resolved: Bool) async {
        await changed { try await $0.resolve(comment.id, of: $1, resolved) }
    }

    /// The entry of ``deletion`` deleted: the first, the whole comment.
    func delete(_ deletion: Deletion) async {
        await changed { try await $0.delete(deletion.entry.id, of: deletion.comment.id, in: $1) }
    }

    /// Which ``comment`` it is, where it is kept, and where its part lies, as the program writes
    /// it then.
    func excerpt(of comment: Comment) async throws -> String {
        try await api.excerpt(of: comment.id, of: session).text
    }

    /// The comments as the program answers ``asked``; false, and why, when it could not.
    @discardableResult
    private func changed(_ asked: (APIClient, String) async throws -> [Comment]) async -> Bool {
        do {
            all = try await asked(api, session)
            isRead = true
            problem = nil
            return true
        } catch {
            problem = error.localizedDescription
            return false
        }
    }
}

extension Comment {
    /// The part of the session it is on.
    var part: MarkedPart { MarkedPart(startS: startS, endS: endS, tracks: tracks) }
}
