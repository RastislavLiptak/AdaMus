// The window as the operator uses it: clicked and typed into, as a person would, against the
// real program on the stand-in computer of the tests, which tests/app/test_app.py starts for
// these tests alone and the app is told of (Program.ofApp). Run alone, from Xcode, they are
// skipped. Each class is one scenario of the operator, whose steps follow one another as the
// operator's do, each from where the one before left the window, so that nothing is clicked
// twice to get somewhere; a step that fails ends it. The app is started for it; it changes the
// computer under the program as an operator's would change (tests/support/stand_in_program.py),
// and the program through the window: both are put back before and after it, also after one the
// time allowance stopped, whose own end never came. What the scenarios share: how the app is
// started, and the steps of the operator they take.
import XCTest

@MainActor
class WindowTests: XCTestCase {
    let app = XCUIApplication()
    /// The longest a step of the program takes here: a session over a recording runs to its end
    /// and is analysed in seconds; one with the headset runs until it is stopped
    /// (tests/support/stand_in_program.py).
    nonisolated static let patience: TimeInterval = 30
    /// What tests/app/test_app.py tells the tests: where the program answers, where its stand-in
    /// computer does, and the folder of the files the operator picks.
    static let given = ProcessInfo.processInfo.environment
    /// Whether tests/app/test_app.py runs them, which starts what they talk to: skipped if not.
    static var runByTheTests: Bool { given["ADAMUS_COMPUTER"] != nil }
    /// The session the program has stored, which every scenario finds, and what BrowsingTests
    /// calls it for a while.
    static let storedSession = "morning_focus"
    static let storedSessionRenamed = "evening_focus"
    /// The song of the library every scenario finds, by its id.
    static let standInSong = "Stand-in Song"

    override func setUp() async throws {
        guard Self.runByTheTests else { throw XCTSkip("run by tests/app/test_app.py, which starts the program") }
        try restoreTheComputer()
        try restoreTheProgram()
        try beforeTheApp()
        startTheApp()
    }

    /// Start the app anew on the program of the tests, and wait until its window is ready.
    func startTheApp() {
        launch([
            "ADAMUS_PROGRAM_ADDRESS": Self.given["ADAMUS_ADDRESS"]!,
            "ADAMUS_PROGRAM_TOKEN": Self.given["ADAMUS_TOKEN"]!,
        ])
        // listed and laid out: the list is there a moment before its rows can be clicked
        XCTAssertTrue(ready.comes { $0.isHittable }, "the window, ready")
    }

    /// Start the app anew, told ``environment``: as a new app, restoring nothing.
    func launch(_ environment: [String: String]) {
        continueAfterFailure = false
        app.launchEnvironment = environment
        app.launchArguments = ["-ApplePersistenceIgnoreState", "YES"]
        app.launch()
    }

    /// What the computer is to be like before the app starts: as it is.
    func beforeTheApp() throws {}

    /// What the window shows once it is ready: the sessions in the sidebar.
    var ready: XCUIElement { app.outlines.firstMatch.cells.firstMatch }

    override func tearDown() async throws {
        guard Self.runByTheTests else { return }  // skipped
        app.terminate()
        try restoreTheComputer()
        try restoreTheProgram()
    }

    // MARK: The computer under the program

    /// The files the operator picks.
    var files: URL { URL(filePath: Self.given["ADAMUS_FILES"]!, directoryHint: .isDirectory) }

    /// The stand-in computer has, from now on, what ``settings`` say (its audio outputs, the
    /// headsets on, what its music says when it fails).
    func tell(_ settings: [String: Any]) throws {
        try change("PUT", "machine", body: JSONSerialization.data(withJSONObject: settings))
    }

    /// The folder ``name`` of the program cannot be read.
    func makeUnreadable(_ name: String) throws { try change("PUT", "unreadable/\(name)") }

    /// Nothing in the folder ``name`` of the program can be changed, nor deleted.
    func makeReadOnly(_ name: String) throws { try change("PUT", "readonly/\(name)") }

    /// The folder ``name`` of the program is put aside, as if it were not there.
    func putAside(_ name: String) throws { try change("PUT", "aside/\(name)") }

    /// The computer as it was before the scenario, all it changed undone.
    func restoreTheComputer() throws { try change("DELETE", "") }

    /// A project folder whose program is ``script``, made by the stand-in computer: where it is.
    func project(_ name: String, program script: String) throws -> String {
        try change("PUT", "programs/\(name)", body: Data(script.utf8))
    }

    /// An empty file at ``path`` in the folder of the program: one a made-up program waits for.
    func touch(_ path: String) throws { try change("PUT", "files/\(path)") }

    /// What the stand-in computer says once it has done ``method`` ``path``: these tests, in a
    /// sandbox of macOS, may change nothing of it themselves.
    @discardableResult
    private func change(_ method: String, _ path: String, body: Data? = nil) throws -> String {
        let said = try ask(method, "\(Self.given["ADAMUS_COMPUTER"]!)/\(path)", body: body)
        return String(decoding: said, as: UTF8.self)
    }

    /// What the program answers to ``method`` ``path``, sent ``json``: what a test changed through
    /// the window, it puts back through the program's API too, in case it failed before it did.
    @discardableResult
    func askTheProgram(_ method: String, _ path: String, json: [String: Any?]? = nil) throws -> Any? {
        let body = try json.map { try JSONSerialization.data(withJSONObject: $0) }
        let said = try ask(method, "\(Self.given["ADAMUS_ADDRESS"]!)/\(path)", body: body)
        return said.isEmpty ? nil : try JSONSerialization.jsonObject(with: said)
    }

    /// What answers ``method`` at ``address`` once it has done it; a failure if it could not.
    private func ask(_ method: String, _ address: String, body: Data?) throws -> Data {
        let url = try XCTUnwrap(URL(string: address.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed)!))
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.httpBody = body
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue(Self.given["ADAMUS_TOKEN"], forHTTPHeaderField: "X-AdaMus-Token")
        let done = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var answer: (status: Int?, said: Data?)
        URLSession.shared.dataTask(with: request) { said, response, _ in
            answer = ((response as? HTTPURLResponse)?.statusCode, said)
            done.signal()
        }.resume()
        done.wait()
        XCTAssertTrue((200..<300).contains(answer.status ?? 0), "\(method) \(address): \(answer.status ?? 0)")
        return answer.said ?? Data()
    }

    /// The program as every scenario finds it, through its API, whatever the scenario before
    /// changed through the window and did not change back, as it failed or was stopped first: no
    /// session runs; the stored session is the only one, called as it was; the stand-in song is
    /// the only song.
    func restoreTheProgram() throws {
        try askTheProgram("POST", "api/run/stop")
        let idle = eventually { () -> Bool? in
            let state = try? askTheProgram("GET", "api/run") as? [String: Any]
            return state?["phase"] as? String == "idle" ? true : nil
        }
        XCTAssertNotNil(idle, "no session runs")
        var sessions = try sessionIDs()
        if sessions[Self.storedSession] == nil, let renamed = sessions[Self.storedSessionRenamed] {
            try askTheProgram("PATCH", "api/sessions/\(renamed)", json: ["name": Self.storedSession])
            sessions = try sessionIDs()
        }
        for (name, id) in sessions where name != Self.storedSession {
            try askTheProgram("DELETE", "api/sessions/\(id)")
        }
        if let stored = sessions[Self.storedSession] {
            for comment in try storedComments() {
                let first = (comment["entries"] as? [[String: Any]])?.first?["id"] as? String
                if let id = comment["id"] as? String, let first {
                    try askTheProgram("DELETE", "api/sessions/\(stored)/comments/\(id)/\(first)")
                }
            }
        }
        for song in try songs() {
            if let id = song["id"] as? String, id != Self.standInSong { try askTheProgram("DELETE", "api/songs/\(id)") }
        }
    }

    /// The comments on parts of the stored session, as the program keeps them.
    func storedComments() throws -> [[String: Any]] {
        let stored = try XCTUnwrap(try sessionIDs()[Self.storedSession], "the stored session")
        return try askTheProgram("GET", "api/sessions/\(stored)/comments") as? [[String: Any]] ?? []
    }

    /// The sessions as the program lists them, by name: their ids.
    func sessionIDs() throws -> [String: String] {
        let page = try askTheProgram("GET", "api/sessions?offset=0&limit=100") as? [String: Any]
        let sessions = page?["sessions"] as? [[String: Any]] ?? []
        var ids: [String: String] = [:]
        for session in sessions {
            if let name = session["name"] as? String, let id = session["id"] as? String { ids[name] = id }
        }
        return ids
    }

    /// The songs as the program lists them.
    func songs() throws -> [[String: Any]] {
        let page = try askTheProgram("GET", "api/songs?offset=0&limit=100") as? [String: Any]
        return page?["songs"] as? [[String: Any]] ?? []
    }

    // MARK: The steps of the operator

    /// Click the item ``item`` of the menu ``menu`` of the menu bar.
    func menu(_ menu: String, _ item: String) {
        app.menuBars.menuBarItems[menu].click()
        app.menuBars.menuItems[item].click()
    }

    /// Pick the file ``name`` in the open panel shown, which opens where the files the operator
    /// picks are (tests/app/test_app.py): typed to by its first letter, which no other of them
    /// starts with, and opened, in one go. While the panel is open, each key XCTest
    /// sends takes seconds; a whole name, its keys so far apart, would be looked for anew from
    /// each.
    func pick(_ name: String) {
        XCTAssertTrue(openPanel.appears(), "the open panel")
        app.typeText("\(name.prefix(1))\r")
        XCTAssertTrue(openPanel.vanishes(), "picked")
    }

    /// The open panel, by its button that opens what is chosen: found by what it is, not by what
    /// it says, in whatever language the Mac speaks.
    var openPanel: XCUIElement { app.buttons["OKButton"] }

    /// The alert ``title``, which says ``why``, closed with OK.
    func alert(_ title: String, says why: String) {
        XCTAssertTrue(app.staticTexts[title].appears(), "an alert")
        XCTAssertTrue(containing(why, in: app).exists, "which says why: \(why)")
        app.buttons["OK"].click()
    }

    /// The question ``question``, asked the same by each of ``ways`` and cancelled; asked again
    /// the first way, it stays over a Return pressed by chance, as it has no default.
    func eachAsks(_ question: XCUIElement, _ ways: [(String, () -> Void)]) {
        for (way, ask) in ways {
            ask()
            XCTAssertTrue(question.appears(), way)
            app.buttons["Cancel"].click()
            XCTAssertTrue(question.vanishes())
        }
        ways[0].1()
        XCTAssertTrue(question.appears())
        app.typeKey(.return, modifierFlags: [])
        XCTAssertTrue(question.exists, "a Return pressed by chance does not answer it")
    }

    /// Type ``text`` over what ``field`` holds.
    func typeOver(_ field: XCUIElement, _ text: String) {
        field.click()
        field.typeKey("a", modifierFlags: .command)
        field.typeText(text)
    }

    /// The window of the song library, opened from the Window menu.
    func openLibrary() -> XCUIElement {
        menu("Window", "Song Library")
        let window = app.windows["Song Library"]
        XCTAssertTrue(window.appears(), "its own window")
        return window
    }

    func songRow(_ title: String, in window: XCUIElement) -> XCUIElement {
        window.cells.containing(.staticText, identifier: title).firstMatch
    }

    func sidebarRow(_ name: String) -> XCUIElement {
        app.outlines.firstMatch.cells.containing(.staticText, identifier: name).firstMatch
    }

    /// The start of a session on its overview.
    var started: XCUIElement { fact("Started") }

    /// A fact or a result of a session on its overview, by its name: one element, which the app
    /// says has its name as its label and its value as its value, as a person using VoiceOver
    /// hears them; found by that, not by how SwiftUI would share out the texts of an element
    /// left to combine them, which changed with macOS 27.3.
    func fact(_ name: String) -> XCUIElement {
        app.staticTexts.matching(NSPredicate(format: "label == %@", name)).firstMatch
    }

    /// A text of the form: some say it as their label, some as their value.
    func text(_ said: String, in sheet: XCUIElement) -> XCUIElement {
        sheet.staticTexts.matching(NSPredicate(format: "label == %@ OR value == %@", said, said))
            .firstMatch
    }

    /// A text that says ``part``, as its label or its value.
    func containing(_ part: String, in element: XCUIElement) -> XCUIElement {
        element.staticTexts.matching(NSPredicate(format: "label CONTAINS %@ OR value CONTAINS %@", part, part))
            .firstMatch
    }

    /// A text whose value begins with ``start``.
    func saying(_ start: String, in element: XCUIElement) -> XCUIElement {
        element.staticTexts.matching(NSPredicate(format: "value BEGINSWITH %@", start)).firstMatch
    }

    /// The seconds left of the sound shown in ``element``, as the time under its track says
    /// them (“−1:05”).
    func secondsLeft(in element: XCUIElement) throws -> Double {
        let clock = "−[0-9]+:[0-9]{2}"
        let left = element.staticTexts.matching(
            NSPredicate(format: "label MATCHES %@ OR value MATCHES %@", clock, clock)
        ).firstMatch
        let shown = (left.label.isEmpty ? left.value as? String : left.label) ?? ""  // as text() reads
        return abs(try XCTUnwrap(ShownTime(said: shown, frame: .zero).seconds, "the time left: \(shown)"))
    }
}

/// A time the window shows, as the computer's language writes it (its tenths after a point or a
/// comma, if any), and where it is on the screen.
struct ShownTime {
    let said: String
    let frame: CGRect

    /// The seconds it stands for: −1:02,5 or 1:02.5 or 1:05.
    var seconds: Double? {
        let negative = said.hasPrefix("−") || said.hasPrefix("-")
        let parts = said.trimmingCharacters(in: CharacterSet(charactersIn: "−-"))
            .replacingOccurrences(of: ",", with: ".").split(separator: ":")
        guard parts.count == 2, let minutes = Double(parts[0]), let rest = Double(parts[1]) else {
            return nil
        }
        return (negative ? -1 : 1) * (minutes * 60 + rest)
    }
}

/// What ``find`` finds, once it does, within the patience of the tests: asked again at once, not
/// once a second as XCTest's own waiting asks, which made every step a second longer than it was.
@MainActor
func eventually<Found>(_ find: () -> Found?) -> Found? {
    let end = Date().addingTimeInterval(WindowTests.patience)
    while Date() < end {
        if let found = find() { return found }
    }
    return nil
}

extension XCUIElement {
    /// Whether it is there, or comes.
    func appears() -> Bool { comes { $0.exists } }

    /// Whether it is gone, or goes.
    func vanishes() -> Bool { comes { !$0.exists } }

    /// Whether ``holds`` holds of it, or comes to.
    func comes(_ holds: (XCUIElement) -> Bool) -> Bool {
        eventually { holds(self) ? true : nil } ?? false
    }
}
