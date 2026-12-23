// New sessions made in the window, in one scenario, as the operator makes them: the form opened
// from the sidebar and the menu; a session with the headset, its song chosen in the library and its
// audio output among those looked for again, run until it is stopped, whose overview plays the song
// it kept; one from a recording, which cannot start while its output is unplugged, and runs once it
// is back; one cancelled while it starts, which leaves nothing; one whose music fails, which does not
// start; then a deletion, asked first wherever it is asked for.
import XCTest

final class NewSessionTests: WindowTests {
    func testSessionsAreMadeRunStoppedAndDeleted() throws {
        let sheet = theFormOpensFromTheSidebarAndTheMenu()
        theSongIsChosenInTheLibrary(in: sheet)
        try theOutputChosenStaysAsTheOutputsAreLookedForAgain(in: sheet)
        try aSessionWithTheHeadsetRunsUntilItIsStopped(in: sheet)
        try itsOverviewPlaysTheSongItKept()
        try aSessionFromARecordingStartsOnceItsOutputIsBack()
        try aSessionCancelledWhileItStartsLeavesNothing()
        try aSessionWhoseMusicFailsDoesNotStartAndKeepsWhatItRecorded()
        aDeletionIsAskedFirstWhereverItIsAskedFor("No Music")
    }

    /// With no session chosen, the window says so; the form opens from the foot of the sidebar,
    /// and from the File menu.
    private func theFormOpensFromTheSidebarAndTheMenu() -> XCUIElement {
        XCTAssertTrue(app.staticTexts["No Session Selected"].appears())
        app.buttons["New Session"].firstMatch.click()  // at the foot of the sidebar
        let sheet = app.sheets.firstMatch
        XCTAssertTrue(sheet.textFields["Name"].appears(), "the form")
        sheet.buttons["Cancel"].click()
        XCTAssertTrue(sheet.vanishes())
        menu("File", "New Session…")
        XCTAssertTrue(sheet.textFields["Name"].appears(), "the form, from the menu")
        return sheet
    }

    /// The headset is found, and is the source; no song until one is chosen in the library, which
    /// opens in its own window beside the sheet and can be closed without choosing.
    private func theSongIsChosenInTheLibrary(in sheet: XCUIElement) {
        let source = sheet.popUpButtons["Source"]
        XCTAssertTrue(source.comes { $0.value as? String == "Muse 2 (headset)" }, "the headset is found, and first")
        // the headset is shown as soon as it is found, the spinner until the choice is checked
        XCTAssertTrue(
            sheet.buttons["Look for the Headset Again"].appears(), "the spinner gives its place back to the button")
        XCTAssertFalse(sheet.popUpButtons["Recording"].exists, "the headset has no recordings")
        let chosen = text("Stand-in Song – Unknown Artist", in: sheet)
        XCTAssertFalse(chosen.exists, "none, until one is chosen")
        XCTAssertFalse(sheet.buttons["Start"].isEnabled)
        sheet.buttons["Choose…"].click()
        let library = app.windows["Song Library"]
        XCTAssertTrue(library.appears(), "the library")
        XCTAssertFalse(library.buttons["Choose"].exists, "nothing selected, nothing to choose")
        library.buttons[XCUIIdentifierCloseWindow].click()  // closed without choosing
        XCTAssertTrue(library.vanishes())
        XCTAssertFalse(chosen.exists || sheet.buttons["Start"].isEnabled, "none chosen")
        sheet.buttons["Choose…"].click()
        XCTAssertTrue(library.appears(), "the library again")
        songRow("Stand-in Song", in: library).click()
        library.buttons["Play Song"].click()
        XCTAssertTrue(library.buttons["Pause Song"].appears(), "it plays")
        library.buttons["Choose"].click()  // at its foot, once a song is selected
        XCTAssertTrue(library.vanishes(), "chosen, the library closes")
        XCTAssertTrue(chosen.appears(), "the song chosen")
    }

    /// The audio output chosen stays chosen as the outputs are looked for again, one more of them
    /// connected meanwhile.
    private func theOutputChosenStaysAsTheOutputsAreLookedForAgain(in sheet: XCUIElement) throws {
        choose("TV", in: "Audio Output", of: sheet)
        try tell(["outputs": ["TV", "MacBook Pro Speakers", "Headphones"]])
        sheet.buttons["Look for Audio Outputs Again"].click()
        let output = sheet.popUpButtons["Audio Output"]
        let found = eventually { () -> Bool? in  // the menu shows the outputs once they are read
            output.click()
            if sheet.menuItems["Headphones"].exists { return true }
            app.typeKey(.escape, modifierFlags: [])
            return nil
        }
        XCTAssertNotNil(found, "looked for again")
        app.typeKey(.escape, modifierFlags: [])  // the menu
        XCTAssertEqual(output.value as? String, "TV", "the one chosen stays")
    }

    /// A name no folder can have is said, and cannot start; while the session starts, the form
    /// stays and says so, and the session is shown to run only once its music plays; it runs until
    /// it is stopped, which Escape does not do, and the sheet closes on it, chosen.
    private func aSessionWithTheHeadsetRunsUntilItIsStopped(in sheet: XCUIElement) throws {
        let name = sheet.textFields["Name"]
        name.click()
        name.typeText("Headset/")
        XCTAssertTrue(text("Use at most 50 characters, without “/” or “:”.", in: sheet).exists)
        XCTAssertFalse(sheet.buttons["Start"].isEnabled)
        name.typeKey(.delete, modifierFlags: [])
        XCTAssertTrue(sheet.buttons["Start"].isEnabled, "“Headset” keeps the rule")
        try tell(["music_held": true])
        sheet.buttons["Start"].click()
        XCTAssertTrue(sheet.buttons["Starting…"].appears(), "its button says so")
        XCTAssertFalse(name.isEnabled, "the form stays, as it was chosen")
        XCTAssertFalse(text("Session Is Running", in: sheet).exists, "nothing is heard yet")
        try tell(["music_held": false])
        XCTAssertTrue(text("Session Is Running", in: sheet).appears())
        app.typeKey(.escape, modifierFlags: [])
        let stop = sheet.buttons["Stop"]
        XCTAssertTrue(stop.exists, "Escape does not end a recording")
        stop.click()
        XCTAssertTrue(sheet.vanishes(), "the sheet closes once the session is stored")
        XCTAssertTrue(sidebarRow("Headset").appears(), "listed in the sidebar")
        XCTAssertTrue(sidebarRow("Headset").isSelected, "and chosen")
        XCTAssertTrue(started.appears(), "its overview")
    }

    /// Played and paused on its cover, put where a click on its track puts it; paused once the
    /// overview is left.
    private func itsOverviewPlaysTheSongItKept() throws {
        XCTAssertTrue(app.staticTexts["Stand-in Song"].appears(), "the song it played")
        XCTAssertTrue(app.staticTexts["Unknown Artist"].exists, "by whom")
        XCTAssertFalse(app.staticTexts["Song Length"].exists, "what it kept of its song is in its details")
        let length = try secondsLeft(in: app)
        app.buttons["Play Song"].click()  // on its cover
        XCTAssertTrue(app.buttons["Pause Song"].appears(), "the song it kept plays")
        sleep(1)  // while it plays
        app.buttons["Pause Song"].click()
        XCTAssertTrue(app.buttons["Play Song"].exists, "and is paused at once, not once it has played to its end")
        let paused = try secondsLeft(in: app)
        XCTAssertLessThan(paused, length, "it played a while")
        sleep(1)
        XCTAssertEqual(try secondsLeft(in: app), paused, "and stays where it was paused")
        app.descendants(matching: .any)["Song Track"].coordinate(withNormalizedOffset: CGVector(dx: 0.75, dy: 0.5))
            .click()
        XCTAssertEqual(try secondsLeft(in: app), length / 4, accuracy: 1, "a click on its track puts it there, paused")
        app.buttons["Play Song"].click()
        XCTAssertTrue(app.buttons["Pause Song"].appears())
        app.radioButtons["Timeline"].click()
        app.radioButtons["Overview"].click()
        XCTAssertTrue(app.buttons["Play Song"].exists, "the overview left, its song was paused")
    }

    /// Its audio output unplugged after it was chosen: it cannot start, the form says why and
    /// nothing is recorded; plugged in again, the output is chosen again, and the session runs to
    /// its end, the sheet closing on its overview.
    private func aSessionFromARecordingStartsOnceItsOutputIsBack() throws {
        let sheet = newSession()
        chooseSong(in: sheet)
        choose("synthetic", in: "Source", of: sheet)
        XCTAssertEqual(sheet.popUpButtons["Recording"].value as? String, "short", "its first, chosen")
        choose("TV", in: "Audio Output", of: sheet)
        sheet.textFields["Name"].typeText("Recording")
        try tell(["outputs": []])
        sheet.buttons["Start"].click()
        alert("The Session Could Not Start", says: "TV is not connected.")
        XCTAssertTrue(sheet.textFields["Name"].appears(), "the form, to try again")
        XCTAssertFalse(sidebarRow("Recording").exists, "nothing was recorded")
        let outputsAgain = sheet.buttons["Look for Audio Outputs Again"]
        outputsAgain.click()
        XCTAssertTrue(text("Connect headphones or speakers and look again.", in: sheet).appears(), "none")
        try tell(["outputs": ["TV", "MacBook Pro Speakers"]])
        outputsAgain.click()
        XCTAssertTrue(
            sheet.popUpButtons["Audio Output"].comes { $0.value as? String == "TV" }, "the one chosen, chosen again")
        sheet.buttons["Start"].click()
        XCTAssertTrue(sheet.vanishes(), "the sheet closes once the session is stored")
        XCTAssertTrue(sidebarRow("Recording").appears(), "listed in the sidebar")
        XCTAssertTrue(sidebarRow("Recording").isSelected, "and chosen")
        XCTAssertTrue(started.appears(), "its overview")
    }

    /// Cancelled while its song is readied: the sheet closes, and nothing of it is listed.
    private func aSessionCancelledWhileItStartsLeavesNothing() throws {
        let sheet = newSession()
        chooseSong(in: sheet)
        sheet.textFields["Name"].typeText("Cancelled")
        try tell(["music_held": true])
        sheet.buttons["Start"].click()
        XCTAssertTrue(sheet.buttons["Starting…"].appears())
        sheet.buttons["Cancel"].click()
        XCTAssertTrue(sheet.buttons["Cancel"].comes { !$0.isEnabled }, "until the program has let the song go")
        try tell(["music_held": false])
        XCTAssertTrue(sheet.vanishes())
        XCTAssertFalse(sidebarRow("Cancelled").exists, "nothing was recorded")
    }

    /// With the headset switched off and looked for again, the form takes the first dataset in its
    /// place, that of the recordings of the sessions with the headset. The music fails as the
    /// session starts: it does not start, and the form says why; cancelled then, it makes nothing
    /// more, and what the session recorded is listed, its overview saying what went wrong.
    private func aSessionWhoseMusicFailsDoesNotStartAndKeepsWhatItRecorded() throws {
        let sheet = newSession()
        let source = sheet.popUpButtons["Source"]
        XCTAssertTrue(source.comes { $0.value as? String == "Muse 2 (headset)" }, "the headset is found")
        try tell(["headsets_on": []])
        sheet.buttons["Look for the Headset Again"].click()
        XCTAssertTrue(
            source.comes { $0.value as? String == "own_recordings" },
            "the headset is off: the recordings of the sessions with it, among them the one just stopped")
        let recording = sheet.popUpButtons["Recording"].value as? String ?? ""
        XCTAssertTrue(recording.hasSuffix("_Headset"), "named after the session, from when it ran: \(recording)")
        chooseSong(in: sheet)
        sheet.textFields["Name"].typeText("No Music")
        try tell(["music_failure": "the speakers are gone"])
        let sessions = app.outlines.firstMatch.cells.count
        sheet.buttons["Start"].click()
        alert("The Session Could Not Start", says: "the speakers are gone")
        XCTAssertTrue(sheet.textFields["Name"].appears(), "the form again")
        sheet.buttons["Cancel"].click()
        XCTAssertTrue(sheet.vanishes())
        XCTAssertTrue(sidebarRow("No Music").appears(), "listed, with what it recorded")
        XCTAssertEqual(app.outlines.firstMatch.cells.count, sessions + 1, "and nothing more")
        sidebarRow("No Music").click()
        XCTAssertTrue(containing("the speakers are gone", in: app).appears(), "its overview says what went wrong")
    }

    /// The same question, wherever a deletion is asked for: the menu of the session, the Edit
    /// menu, the Delete key, the toolbar; cancelled, nothing is deleted, nor does a new session come
    /// over it; then deleted.
    private func aDeletionIsAskedFirstWhereverItIsAskedFor(_ name: String) {
        let row = sidebarRow(name)
        let question = app.staticTexts["Delete “\(name)”?"]
        eachAsks(
            question,
            [
                (
                    "its menu",
                    {
                        row.rightClick()
                        self.app.menuItems["Delete…"].click()
                    }
                ),
                (
                    "the Edit menu",
                    {
                        row.click()
                        self.menu("Edit", "Delete")
                    }
                ),
                (
                    "the Delete key",
                    {
                        row.click()
                        self.app.typeKey(.delete, modifierFlags: [])
                    }
                ),
                (
                    "the toolbar",
                    {
                        row.click()
                        self.app.toolbars.buttons["Delete…"].click()
                    }
                ),
            ])
        app.typeKey("n", modifierFlags: .command)  // nor does a new session come over the question
        XCTAssertTrue(question.exists && !app.textFields["Name"].exists, "the question stays, alone")
        app.buttons["Delete"].click()
        XCTAssertTrue(row.vanishes(), "deleted")
        XCTAssertTrue(app.staticTexts["No Session Selected"].appears(), "and gone from beside the sidebar")
        XCTAssertFalse(app.sheets.firstMatch.exists, "nor did a new session come after the question")
    }

    // MARK: The steps of the form

    /// The form, opened with ⌘N, its name to be typed.
    private func newSession() -> XCUIElement {
        app.typeKey("n", modifierFlags: .command)
        let sheet = app.sheets.firstMatch
        XCTAssertTrue(sheet.textFields["Name"].appears(), "⌘N opens the form")
        sheet.textFields["Name"].click()
        return sheet
    }

    /// Choose ``item`` in the pop-up button ``popUp`` of the form, its name then to be typed.
    private func choose(_ item: String, in popUp: String, of sheet: XCUIElement) {
        sheet.popUpButtons[popUp].click()
        sheet.menuItems[item].click()
        XCTAssertEqual(sheet.popUpButtons[popUp].value as? String, item)
        sheet.textFields["Name"].click()
    }

    /// Choose the stand-in song as the source of the music, in the song library the form opens:
    /// with Return, as Choose is what it does by default.
    private func chooseSong(in sheet: XCUIElement) {
        sheet.buttons["Choose…"].click()
        let library = app.windows["Song Library"]
        XCTAssertTrue(library.appears(), "the library opens")
        songRow("Stand-in Song", in: library).click()
        app.typeKey(.return, modifierFlags: [])
        XCTAssertTrue(library.vanishes(), "chosen, the library closes")
        XCTAssertTrue(text("Stand-in Song – Unknown Artist", in: sheet).appears())
    }
}
