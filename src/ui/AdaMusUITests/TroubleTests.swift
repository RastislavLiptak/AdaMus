// What the window says when the program cannot do what is asked, in one scenario: sessions it
// cannot read as the app starts, and songs it cannot read, each read again once they can be; a
// song it cannot delete, which stays; a session it cannot read; a session it cannot delete, which
// stays. The folders of the program are locked as an operator's disk may lock them, then unlocked.
import XCTest

final class TroubleTests: WindowTests {
    /// The sessions cannot be read as the app starts, when it reads them.
    override func beforeTheApp() throws { try makeUnreadable("sessions") }

    override var ready: XCUIElement { app.staticTexts["The Sessions Could Not Be Read"] }

    func testWhatTheProgramCannotReadOrDeleteIsSaidAndStays() throws {
        try theSessionsAreReadAgain()
        let library = try theSongsAreReadAgain()
        try aSongThatCannotBeDeletedStays(in: library)
        try aSessionThatCannotBeReadSaysSo()
        try aSessionThatCannotBeDeletedStays()
    }

    private func theSessionsAreReadAgain() throws {
        try restoreTheComputer()
        app.buttons["Try Again"].click()
        XCTAssertTrue(sidebarRow("morning_focus").appears(), "read again")
    }

    /// The window of the library, which read them again.
    private func theSongsAreReadAgain() throws -> XCUIElement {
        try makeUnreadable("library")
        let window = openLibrary()  // reads the songs as it opens
        XCTAssertTrue(window.staticTexts["The Songs Could Not Be Read"].appears())
        try restoreTheComputer()
        window.buttons["Try Again"].click()
        XCTAssertTrue(window.cells.staticTexts["Stand-in Song"].appears(), "read again")
        return window
    }

    private func aSongThatCannotBeDeletedStays(in window: XCUIElement) throws {
        try makeReadOnly("library")
        let row = songRow("Stand-in Song", in: window)
        row.click()
        window.toolbars.buttons["Delete…"].click()
        app.buttons["Delete"].click()
        alert("The Request Could Not Be Done", says: "Permission denied")  // as the system said it to the program
        XCTAssertTrue(row.exists, "the song stays")
        try restoreTheComputer()
        window.buttons[XCUIIdentifierCloseWindow].click()
    }

    private func aSessionThatCannotBeReadSaysSo() throws {
        let id = try XCTUnwrap(try sessionIDs()["morning_focus"])
        try makeUnreadable("sessions/\(id)")
        sidebarRow("morning_focus").click()
        XCTAssertTrue(containing("This session cannot be read", in: app).appears(), "its overview says why")
        app.radioButtons["Timeline"].click()
        XCTAssertTrue(app.staticTexts["This Session Cannot Be Read"].appears(), "its timeline")
        try restoreTheComputer()
    }

    private func aSessionThatCannotBeDeletedStays() throws {
        try makeReadOnly("sessions")
        sidebarRow("morning_focus").click()
        app.typeKey(.delete, modifierFlags: [])
        app.buttons["Delete"].click()
        alert("The Request Could Not Be Done", says: "Permission denied")
        XCTAssertTrue(sidebarRow("morning_focus").exists, "the session stays")
    }
}
