// The song library, in its window, which the Window menu opens, in one scenario: a file that is
// no song refused; a song being added from a recording, which says how it goes, cancelled; added
// again, played in its stems, changed in the editor and given a cover; then deleted, after the
// question, which can be cancelled. The stand-in song stays as it was.
import XCTest

final class LibraryTests: WindowTests {
    func testASongIsAddedFromARecordingPlayedChangedAndDeleted() throws {
        let window = openLibrary()
        XCTAssertTrue(window.staticTexts["No Song Selected"].appears())
        XCTAssertTrue(
            songRow("Stand-in Song", in: window).staticTexts["Unknown Artist"].appears(), "as Apple Music lists it")
        aFileThatIsNoSongIsRefused(in: window)
        try aSongBeingAddedSaysHowItGoesAndIsCancelled(in: window)
        let row = aSongAddedFromARecording(to: window)
        try itPlaysInItsStems(row, in: window)
        try itIsChangedInTheEditorAndGivenACover(in: window)
        itIsDeletedAfterTheQuestion(in: window)
    }

    private func aFileThatIsNoSongIsRefused(in window: XCUIElement) {
        window.buttons["Add Song"].click()
        pick("broken.mp3")
        alert("The Request Could Not Be Done", says: "broken.mp3 is not a song")
        XCTAssertFalse(window.sheets.firstMatch.exists, "no song to name")
    }

    /// While it is separated, held after its first window, a sheet says what is done and how far
    /// it is, and nothing is listed; cancelled, nothing is added.
    private func aSongBeingAddedSaysHowItGoesAndIsCancelled(in window: XCUIElement) throws {
        let songs = window.outlines.firstMatch.cells.count
        try tell(["separation_held": true])
        window.buttons["Add Song"].click()
        pick("tagged.m4a")
        let sheet = window.sheets.firstMatch
        // the bar says what is done, and how far it is; its section, to which recording
        let said = { (part: String) in
            sheet.descendants(matching: .any).matching(
                NSPredicate(format: "label CONTAINS %@ OR value CONTAINS %@", part, part)
            ).firstMatch
        }
        XCTAssertTrue(said("Separating the stems").appears(), "what is done")
        XCTAssertTrue(said("tagged.m4a").exists, "to which recording")
        XCTAssertTrue(sheet.progressIndicators.firstMatch.exists, "a bar")
        XCTAssertTrue(said("remaining").appears(), "how far it is, and how long the rest takes")
        XCTAssertEqual(window.outlines.firstMatch.cells.count, songs, "nothing listed while it is added")
        sheet.buttons["Cancel"].click()
        XCTAssertTrue(sheet.vanishes(), "cancelled")
        XCTAssertEqual(window.outlines.firstMatch.cells.count, songs, "nothing added")
        XCTAssertTrue(window.buttons["Add Song"].comes { $0.isEnabled }, "another, once it has stopped")
        try tell(["separation_held": false])
    }

    /// Named as its tags say, its artist changed before it goes into the library: its row.
    private func aSongAddedFromARecording(to window: XCUIElement) -> XCUIElement {
        window.buttons["Add Song"].click()
        pick("tagged.m4a")
        let editor = window.sheets.firstMatch
        XCTAssertTrue(editor.textFields["Title"].appears(), "separated, the sheet becomes its editor")
        XCTAssertEqual(editor.textFields["Title"].value as? String, "Synthetic Song", "as its tags say")
        XCTAssertEqual(editor.textFields["Artist"].value as? String, "AdaMus Tests")
        typeOver(editor.textFields["Artist"], "Band")
        editor.buttons["Add to Library"].click()
        XCTAssertTrue(editor.vanishes(), "kept")
        let row = songRow("Synthetic Song", in: window)
        XCTAssertTrue(row.staticTexts["Band"].appears(), "in the library")
        return row
    }

    /// Each of its stems under it, with a button that mutes it, and a track a click puts the song
    /// on; played, it stops once another song is chosen.
    private func itPlaysInItsStems(_ row: XCUIElement, in window: XCUIElement) throws {
        row.click()
        for stem in ["Drums", "Bass", "Vocals", "Other"] {
            XCTAssertTrue(window.buttons["Mute \(stem)"].appears(), "its stem \(stem)")
        }
        window.buttons["Mute Drums"].click()
        XCTAssertTrue(window.buttons["Unmute Drums"].appears(), "muted")
        window.buttons["Unmute Drums"].click()
        XCTAssertTrue(window.buttons["Mute Drums"].appears(), "heard again")
        let length = try secondsLeft(in: window)
        window.descendants(matching: .any)["Drums Track"].coordinate(withNormalizedOffset: CGVector(dx: 0.75, dy: 0.5))
            .click()
        XCTAssertEqual(
            try secondsLeft(in: window), length / 4, accuracy: 1, "a click on a stem's track puts the song there")
        window.buttons["Play Song"].click()
        XCTAssertTrue(window.buttons["Pause Song"].appears(), "it plays")
        songRow("Stand-in Song", in: window).click()
        row.click()
        XCTAssertTrue(window.buttons["Play Song"].appears(), "another song chosen, what played stopped")
    }

    /// Kept only with a title; cancelled, as it was; a picture chosen is its cover.
    private func itIsChangedInTheEditorAndGivenACover(in window: XCUIElement) throws {
        let editor = edit(window)
        let done = editor.buttons["Done"]
        XCTAssertTrue(done.isEnabled, "named as it is")
        typeOver(editor.textFields["Title"], " ")
        XCTAssertTrue(done.comes { !$0.isEnabled }, "no title: it cannot be kept")
        typeOver(editor.textFields["Title"], "Tokyo")
        XCTAssertTrue(done.comes { $0.isEnabled })
        done.click()
        XCTAssertTrue(editor.vanishes(), "done, the editor closes")
        XCTAssertTrue(window.cells.staticTexts["Tokyo"].appears(), "the song as it was changed")

        let cancelled = edit(window)
        typeOver(cancelled.textFields["Title"], "Never Kept")
        cancelled.buttons["Cancel"].click()
        XCTAssertTrue(cancelled.vanishes())
        XCTAssertTrue(window.cells.staticTexts["Tokyo"].exists, "cancelled, it is as it was")

        let before = try cover(of: "Tokyo")
        let pictured = edit(window)
        pictured.buttons["Choose…"].click()
        pick("cover.png")
        pictured.buttons["Done"].click()
        XCTAssertTrue(pictured.vanishes())
        let after = try cover(of: "Tokyo")
        XCTAssertTrue(after != nil && after != before, "its cover, which the list shows anew")
    }

    /// The same question, wherever a deletion is asked for: the Delete key, the menu of the song,
    /// the Edit menu, the toolbar; cancelled, nothing is deleted; then deleted.
    private func itIsDeletedAfterTheQuestion(in window: XCUIElement) {
        let row = songRow("Tokyo", in: window)
        row.click()
        eachAsks(
            app.staticTexts["Delete “Tokyo”?"],
            [
                ("the Delete key", { self.app.typeKey(.delete, modifierFlags: []) }),
                (
                    "its menu",
                    {
                        row.rightClick()
                        self.app.menuItems["Delete…"].click()
                    }
                ),
                ("the Edit menu", { self.menu("Edit", "Delete") }),
            ])
        app.buttons["Cancel"].click()
        XCTAssertTrue(row.exists, "nothing is deleted unasked")
        window.toolbars.buttons["Delete…"].click()
        XCTAssertTrue(app.staticTexts["Delete “Tokyo”?"].appears(), "and the toolbar")
        app.buttons["Delete"].click()
        XCTAssertTrue(row.vanishes(), "deleted")
        XCTAssertTrue(window.cells.staticTexts["Stand-in Song"].exists)
    }

    /// The editor of the song selected, opened from the toolbar of ``window``.
    private func edit(_ window: XCUIElement) -> XCUIElement {
        window.buttons["Edit…"].click()
        let editor = window.sheets.firstMatch
        XCTAssertTrue(editor.textFields["Title"].appears(), "a sheet over the window")
        return editor
    }

    /// The version of the cover of the song ``title``, as the program lists it, if it has one:
    /// the app reads a cover anew when its version changes.
    private func cover(of title: String) throws -> String? {
        try songs().first { $0["title"] as? String == title }?["cover"] as? String
    }
}
