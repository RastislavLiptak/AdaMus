// The API of the program on this computer. Every call carries the token the program said when
// it was ready, so that no other program can use it.
import Foundation

struct APIError: LocalizedError, Equatable {
    let message: String
    let status: Int?

    var errorDescription: String? { message }
}

struct APIClient: Sendable, Equatable {
    static let tokenHeader = "X-AdaMus-Token"
    static let pageSize = 200
    /// How soon the program is asked again of what it is still doing.
    static let lookAgain = Duration.milliseconds(500)
    /// How soon, where what it does next is heard at once.
    static let lookSoon = Duration.milliseconds(100)

    let address: URL
    let token: String

    /// How every answer is read; the tests read what the program sends with it too.
    static let decoder: JSONDecoder = {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }()

    private static let encoder: JSONEncoder = {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        return encoder
    }()

    // MARK: Sessions

    /// Every session, a page at a time.
    func sessions() async throws -> [SessionSummary] {
        try await everyPage { offset in
            let page: SessionPage = try await decoded("api/sessions", query: page(from: offset))
            return (page.sessions, page.total)
        }
    }

    func dashboard(of session: String) async throws -> Dashboard {
        try await decoded("api/sessions/\(session)/dashboard")
    }

    func timeline(of session: String) async throws -> Timeline {
        try await decoded("api/sessions/\(session)/timeline")
    }

    /// The head the electrodes are drawn on.
    func head() async throws -> HeadModel {
        try await decoded("api/head")
    }

    func electrodes(of session: String) async throws -> [Electrode] {
        try await decoded("api/sessions/\(session)/electrodes")
    }

    /// A part of the timeline of a session, over some tracks (nil: every track): where it lies in
    /// the files of the session.
    func excerpt(of session: String, from start: Double, to end: Double, tracks: [String]? = nil) async throws
        -> Excerpt
    {
        try await decoded("api/sessions/\(session)/excerpt", query: Self.part(from: start, to: end, tracks: tracks))
    }

    /// What a part of the timeline of a session sounds like over some tracks (nil: every track),
    /// as a WAV file: what they sound like, and nothing else.
    func sound(of session: String, from start: Double, to end: Double, tracks: [String]? = nil) async throws
        -> Data
    {
        try await body("api/sessions/\(session)/sound", query: Self.part(from: start, to: end, tracks: tracks))
    }

    /// A part, as an address gives it.
    private static func part(from start: Double, to end: Double, tracks: [String]?) -> [String: String] {
        var query = ["start_s": "\(start)", "end_s": "\(end)"]
        if let tracks { query["tracks"] = tracks.joined(separator: ",") }
        return query
    }

    // MARK: Comments

    /// The comments on parts of a session; each change answers with all of them.
    func comments(of session: String) async throws -> [Comment] {
        try await decoded("api/sessions/\(session)/comments")
    }

    /// A comment of a session: which it is, where it is kept, and where its part lies in the
    /// files of the session.
    func excerpt(of comment: Comment.ID, of session: String) async throws -> Excerpt {
        try await decoded("api/sessions/\(session)/comments/\(comment)/excerpt")
    }

    func add(_ comment: NewComment, to session: String) async throws -> [Comment] {
        try await decoded(
            "api/sessions/\(session)/comments", method: "POST", sending: try Self.encoder.encode(comment))
    }

    func reply(_ text: String, to comment: Comment.ID, of session: String) async throws -> [Comment] {
        try await decoded(
            "api/sessions/\(session)/comments/\(comment)", method: "POST",
            sending: try Self.encoder.encode(CommentText(text: text)))
    }

    /// A comment resolved, or (false) open again.
    func resolve(_ comment: Comment.ID, of session: String, _ resolved: Bool) async throws -> [Comment] {
        try await decoded(
            "api/sessions/\(session)/comments/\(comment)", method: "PATCH",
            sending: try Self.encoder.encode(CommentResolved(resolved: resolved)))
    }

    /// An entry deleted: the first, the comment with its replies.
    func delete(_ entry: CommentEntry.ID, of comment: Comment.ID, in session: String) async throws -> [Comment] {
        try await decoded("api/sessions/\(session)/comments/\(comment)/\(entry)", method: "DELETE")
    }

    /// The samples of a track, as the program sends them: 32-bit floats of this computer.
    func samples(of track: String, in session: String) async throws -> [Float] {
        let data = try await body("api/sessions/\(session)/tracks/\(track)")
        let count = data.count / MemoryLayout<Float>.stride
        return [Float](unsafeUninitializedCapacity: count) { buffer, initialized in
            initialized = data.copyBytes(to: buffer) / MemoryLayout<Float>.stride
        }
    }

    /// Where the sound of an audio track is played from; a player cannot send a header, so the
    /// token goes in the address.
    func soundURL(of track: String, in session: String) -> URL {
        url("api/sessions/\(session)/tracks/\(track)/sound", query: ["token": token])
    }

    /// The session called ``name`` from now on; its id changes with its name.
    func rename(_ session: String, to name: String) async throws -> SessionSummary {
        try await decoded(
            "api/sessions/\(session)", method: "PATCH", sending: try Self.encoder.encode(SessionRename(name: name)))
    }

    func delete(_ session: String) async throws {
        _ = try await body("api/sessions/\(session)", method: "DELETE")
    }

    // MARK: A new session

    func newSessionForm() async throws -> NewSessionForm {
        try await decoded("api/new-session")
    }

    /// The form again, once the headset has been looked for.
    func lookForHeadset() async throws -> NewSessionForm {
        try await decoded("api/new-session/refresh", method: "POST")
    }

    /// Where the song a session kept is played from, as it is heard, and its picture, if it
    /// carries one.
    func song(ofSession session: String, _ song: Song) -> (sound: Sound, cover: URL?) {
        let path = "api/sessions/\(session)/song"
        return (Sound(url: sound(of: path), stems: []), cover(of: path, song))
    }

    func check(source: String, recording: String?) async throws -> SourceCheck {
        try await decoded("api/sources/\(source)/check", query: recording.map { ["recording": $0] } ?? [:])
    }

    /// The audio outputs of the Mac now, and the one the system plays on.
    func audioOutputs() async throws -> AudioOutputs {
        try await decoded("api/audio-outputs")
    }

    func start(_ request: SessionRequest) async throws -> RunState {
        try await decoded("api/run", method: "POST", sending: try Self.encoder.encode(request))
    }

    func runState() async throws -> RunState {
        try await decoded("api/run")
    }

    func stopRun() async throws {
        _ = try await body("api/run/stop", method: "POST")
    }

    // MARK: The library of songs

    /// Every song, a page at a time.
    func songs() async throws -> [Song] {
        try await everyPage { offset in
            let page: SongPage = try await decoded("api/songs", query: page(from: offset))
            return (page.songs, page.total)
        }
    }

    func deleteSong(_ song: Song.ID) async throws {
        _ = try await body("api/songs/\(song)", method: "DELETE")
    }

    /// Where a song is played from, as its stems, and its picture, if it carries one.
    func song(_ song: Song) -> (sound: Sound, cover: URL?) {
        let path = "api/songs/\(song.id)"
        let stems = song.stems.sorted { $0.track < $1.track }.map { sound(of: "\(path)/stems/\($0.track)") }
        return (Sound(url: sound(of: path), stems: stems), cover(of: path, song))
    }

    // MARK: A song added from a recording

    /// Begin adding the song in the recording at ``path``, which the program separates into its
    /// stems and analyses in the background, minutes at times: how it goes is asked meanwhile.
    func add(file path: String) async throws -> Adding {
        try await decoded("api/adding", method: "POST", sending: try Self.encoder.encode(Recording(path: path)))
    }

    /// How the song being added goes.
    func adding() async throws -> Adding {
        try await decoded("api/adding")
    }

    /// Stop the song being added: it ends where it can, nothing of it kept, as ``adding`` then says.
    func cancelAdding() async throws {
        _ = try await body("api/adding", method: "DELETE")
    }

    // MARK: Drafts, where a song is changed

    func draft(of song: Song.ID) async throws -> Song {
        try await decoded("api/songs/\(song)/draft", method: "POST")
    }

    /// Put the draft into the library: a new song, or in place of the song it is a draft of.
    func keep(_ draft: Song.ID, as kept: DraftKept) async throws -> Song {
        try await decoded("api/drafts/\(draft)/keep", method: "POST", sending: try Self.encoder.encode(kept))
    }

    func discard(_ draft: Song.ID) async throws {
        _ = try await body("api/drafts/\(draft)", method: "DELETE")
    }

    /// The picture of a draft, if it carries one.
    func draftCover(_ draft: Song) -> URL? {
        cover(of: "api/drafts/\(draft.id)", draft)
    }

    // MARK: -

    /// With the token in their address, as a player and an image ask without a header; the
    /// picture with its version too, so that one changed is read anew, not kept as it was.
    private func sound(of path: String) -> URL {
        url("\(path)/sound", query: ["token": token])
    }

    private func cover(of path: String, _ song: Song) -> URL? {
        song.cover.map { url("\(path)/cover", query: ["token": token, "version": $0]) }
    }

    private func page(from offset: Int) -> [String: String] {
        ["offset": "\(offset)", "limit": "\(Self.pageSize)"]
    }

    /// Every item of a list read a page at a time: items may come or go meanwhile, and pages
    /// move, so an item read already is not listed again, and a page with nothing new ends it.
    private func everyPage<Item: Identifiable>(
        _ read: (Int) async throws -> (items: [Item], total: Int)
    ) async throws -> [Item] {
        var page = try await read(0)
        var listed = page.items
        while listed.count < page.total {
            page = try await read(listed.count)
            let known = Set(listed.map(\.id))
            let new = page.items.filter { !known.contains($0.id) }
            if new.isEmpty { break }
            listed += new
        }
        return listed
    }

    private func decoded<T: Decodable>(
        _ path: String, query: [String: String] = [:], method: String = "GET", sending: Data? = nil
    ) async throws -> T {
        try Self.decoder.decode(T.self, from: try await body(path, query: query, method: method, sending: sending))
    }

    private func body(
        _ path: String, query: [String: String] = [:], method: String = "GET", sending: Data? = nil
    ) async throws -> Data {
        var request = URLRequest(url: url(path, query: query))
        request.httpMethod = method
        request.setValue(token, forHTTPHeaderField: Self.tokenHeader)
        if let sending {
            request.httpBody = sending
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode
        guard let status, (200..<300).contains(status) else {
            throw APIError(message: Self.detail(of: data) ?? "AdaMus did not answer as expected.", status: status)
        }
        return data
    }

    /// What the program says went wrong: FastAPI puts it in ``detail``, as text, or as a list of
    /// what was wrong with a request, each with its message.
    private static func detail(of data: Data) -> String? {
        struct Said: Decodable { let detail: String }
        struct Wrong: Decodable { let msg: String }
        struct Listed: Decodable { let detail: [Wrong] }
        if let said = try? JSONDecoder().decode(Said.self, from: data) { return said.detail }
        return (try? JSONDecoder().decode(Listed.self, from: data))?.detail.map(\.msg).joined(separator: " ")
    }

    private func url(_ path: String, query: [String: String]) -> URL {
        var url = address.appending(path: path)
        if !query.isEmpty {
            url.append(queryItems: query.sorted { $0.key < $1.key }.map { URLQueryItem(name: $0.key, value: $0.value) })
        }
        return url
    }
}
