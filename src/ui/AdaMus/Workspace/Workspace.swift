// What the window works with once the program is ready: the sessions, the one chosen, a new
// session being made, a session renamed, a deletion being confirmed, and how many comments on
// each are still open: as the program last listed them, and of the one chosen as they are now.
import Foundation
import Observation

@MainActor @Observable
final class Workspace {
    let api: APIClient
    private(set) var sessions: [SessionSummary] = []
    /// Why the list of sessions could not be read, if it could not.
    private(set) var listProblem: String?
    /// The session chosen in the sidebar.
    var selection: SessionSummary.ID? {
        didSet { if selection != oldValue { open() } }
    }
    private(set) var session: SessionModel?
    var isMakingSession = false
    /// Whether the inspector is shown, and what, whichever session is chosen.
    var inspector = TimelineInspector.Shown()
    /// The session whose deletion waits to be confirmed.
    var toDelete: SessionSummary?
    /// What went wrong with something asked for, to be said in an alert.
    var problem: String?

    init(api: APIClient) {
        self.api = api
    }

    /// No sheet or alert lies over the window.
    var isInFront: Bool {
        !isMakingSession && toDelete == nil && problem == nil && session?.timeline?.asked == nil
            && session?.comments.deleting == nil
    }

    /// The sessions again, every page of them; the chosen one stays chosen while it is there.
    func load() async {
        do {
            sessions = try await api.sessions()
            listProblem = nil
            if let selection, !sessions.contains(where: { $0.id == selection }) {
                self.selection = nil
            }
        } catch {
            if !Task.isCancelled { listProblem = error.localizedDescription }  // gone to the back
        }
    }

    func makeSession() {
        session?.pause()  // a session played back would sound over the new one
        isMakingSession = true
    }

    /// A session has ended and been analysed: it heads the list, chosen.
    func sessionEnded(_ id: String) async {
        await load()
        selection = id
    }

    /// The session called ``name`` from now on; chosen, it is opened again under its new id, on
    /// the same part. False when the program refused, which an alert says why.
    func rename(_ session: SessionSummary, to name: String) async -> Bool {
        do {
            let renamed = try await api.rename(session.id, to: name)
            sessions = sessions.map { $0.id == session.id ? renamed : $0 }  // its place stays: by its start
            if selection == session.id {
                let part = self.session?.part
                selection = renamed.id
                if let part { self.session?.part = part }
            }
            return true
        } catch {
            problem = error.localizedDescription
            return false
        }
    }

    /// How many comments on ``summary`` are still open: of the session chosen, as its comments are
    /// now; of another, as the program listed them, or as they were left there.
    func openComments(of summary: SessionSummary) -> Int? {
        guard let session, session.summary.id == summary.id, let open = session.comments.openCount else {
            return summary.openComments
        }
        return open
    }

    func askToDelete(_ id: SessionSummary.ID?) {
        toDelete = sessions.first { $0.id == id }
    }

    func delete(_ session: SessionSummary) async {
        do {
            try await api.delete(session.id)
            if selection == session.id { selection = nil }
            await load()
        } catch {
            problem = error.localizedDescription
        }
    }

    private func open() {
        if let left = session {
            left.stop()
            if let index = sessions.firstIndex(where: { $0.id == left.summary.id }) {
                sessions[index].openComments = openComments(of: left.summary)
            }
        }
        session = sessions.first { $0.id == selection }.map { SessionModel(api: api, summary: $0) }
    }
}
