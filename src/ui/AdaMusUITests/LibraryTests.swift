// The song library, in its window, which the Window menu opens: a song selected, a stem of it
// muted and heard again, the song put somewhere by a click on that stem's track, then the song
// changed in the editor, a sheet over the window, which cannot keep a song without a title. The
// stand-in song is renamed, then given its title back, so the test starts an app of its own.
import XCTest

final class LibraryTests: WindowTests {
    func testTheLibraryOpensFromTheWindowMenuAndASongIsChangedInTheEditor() {
        app.menuBars.menuBarItems["Window"].click()
        app.menuItems["Song Library"].click()
        let window = app.windows["Song Library"]
        XCTAssertTrue(window.waitForExistence(timeout: patience), "its own window")
        let row = window.cells.containing(.staticText, identifier: "Stand-in Song").firstMatch
        XCTAssertTrue(row.staticTexts["Unknown Artist"].waitForExistence(timeout: patience), "as Apple Music lists it")
        row.click()
        XCTAssertTrue(window.buttons["Play Song"].waitForExistence(timeout: patience), "the song")
        let mute = window.buttons["Mute Drums"]
        XCTAssertTrue(mute.exists, "each of its stems under it, with a button that mutes it")
        mute.click()
        XCTAssertTrue(window.buttons["Unmute Drums"].waitForExistence(timeout: patience), "muted")
        window.buttons["Unmute Drums"].click()
        XCTAssertTrue(window.buttons["Mute Drums"].waitForExistence(timeout: patience), "heard again")
        let length = secondsLeft(in: window)
        window.descendants(matching: .any)["Drums Track"].coordinate(withNormalizedOffset: CGVector(dx: 0.75, dy: 0.5))
            .click()
        XCTAssertEqual(
            secondsLeft(in: window), length / 4, accuracy: 1, "a click on a stem's track puts the song there")

        let editor = edit(window)
        let done = editor.buttons["Done"]
        XCTAssertTrue(done.isEnabled, "named as it is")
        retitle(editor, " ")
        let disabled = expectation(for: NSPredicate(format: "isEnabled == false"), evaluatedWith: done)
        XCTAssertEqual(XCTWaiter.wait(for: [disabled], timeout: patience), .completed, "no title: it cannot be kept")
        retitle(editor, "Tokyo")
        XCTAssertTrue(becomesEnabled(done))
        done.click()
        XCTAssertTrue(editor.waitForNonExistence(timeout: patience), "done, the editor closes")
        XCTAssertTrue(window.staticTexts["Tokyo"].waitForExistence(timeout: patience), "the song as it was changed")

        let again = edit(window)
        retitle(again, "Stand-in Song")
        again.buttons["Done"].click()
        XCTAssertTrue(window.cells.staticTexts["Stand-in Song"].waitForExistence(timeout: patience), "as it was")
        window.buttons[XCUIIdentifierCloseWindow].click()
    }

    /// The editor of the song selected, opened from the toolbar of ``window``.
    private func edit(_ window: XCUIElement) -> XCUIElement {
        window.buttons["Edit…"].click()
        let editor = window.sheets.firstMatch
        XCTAssertTrue(editor.textFields["Title"].waitForExistence(timeout: patience), "a sheet over the window")
        return editor
    }

    /// Type ``title`` over the title in ``editor``.
    private func retitle(_ editor: XCUIElement, _ title: String) {
        let field = editor.textFields["Title"]
        field.click()
        field.typeKey("a", modifierFlags: .command)
        field.typeText(title)
    }
}
