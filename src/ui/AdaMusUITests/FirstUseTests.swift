// The window as on its first use: no session yet, no song, no dataset, no headset on. Each says
// so, and offers to make the first, or what to do. The folders of the sessions, the songs and the
// data are put aside before the app starts, as if they had never been, and put back after.
import XCTest

final class FirstUseTests: WindowTests {
    override var ready: XCUIElement { app.staticTexts["No Sessions"] }

    override func beforeTheApp() throws {
        try putAside("sessions")
        try putAside("library")
        try putAside("data")
        try tell(["headsets_on": []])
    }

    func testWithNothingYetTheWindowOffersANewSessionAndTheLibraryASong() throws {
        try offered("New Session").click()
        let sheet = app.sheets.firstMatch
        XCTAssertTrue(sheet.textFields["Name"].appears(), "the form")
        let hint = "Switch the headset on and look again, or put a dataset into data/."
        XCTAssertTrue(text(hint, in: sheet).appears(), "no headset on, no dataset: what to do")
        XCTAssertFalse(sheet.buttons["Start"].isEnabled)
        sheet.buttons["Cancel"].click()
        XCTAssertTrue(sheet.vanishes())
        XCTAssertTrue(app.staticTexts["No Sessions"].exists, "still none, the list read by now")
        XCTAssertEqual(app.outlines.firstMatch.cells.count, 0)

        let window = openLibrary()
        XCTAssertTrue(window.staticTexts["No Songs"].appears())
        try offered("Add Song").click()
        XCTAssertTrue(openPanel.appears(), "the open panel")
        app.typeKey(.escape, modifierFlags: [])
        XCTAssertTrue(openPanel.vanishes(), "cancelled")
        XCTAssertTrue(window.staticTexts["No Songs"].exists, "nothing added")
    }

    /// The button ``title`` the empty page offers, not the one at the foot of the sidebar, left of
    /// it.
    private func offered(_ title: String) throws -> XCUIElement {
        let buttons = app.buttons.matching(NSPredicate(format: "label == %@", title)).allElementsBoundByIndex
        return try XCTUnwrap(buttons.max { $0.frame.minX < $1.frame.minX }, title)
    }
}
