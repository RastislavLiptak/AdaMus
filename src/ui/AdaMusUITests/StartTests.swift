// How the app starts its program, in one scenario: the checks of the start as they run, one that
// failed with how to fix it; tried again, a program that ended, with the last lines it printed;
// started again, one that ends while the window is used; then an app with no program beside it.
// The program is a script the stand-in computer puts into a project folder of its own, which the
// app is told of (Program.ofApp): each start runs it anew, and it does what that start is for.
import XCTest

final class StartTests: WindowTests {
    /// Seconds between two looks of the program for the file it waits for.
    private static let lookS = 0.05

    /// The app is started by the scenario, with the program it makes.
    override func startTheApp() {}

    func testTheProgramIsCheckedStartedAgainAndLost() throws {
        let address = try XCTUnwrap(Self.given["ADAMUS_ADDRESS"])
        let token = try XCTUnwrap(Self.given["ADAMUS_TOKEN"])
        let looks = Int(Self.patience / Self.lookS)  // it waits as long as the tests do
        // the first start: a check runs until the test has seen it, then fails; the second: it
        // passes, and the program ends; the third: it answers where the program of the tests
        // does, until it ends
        let folder = try project(
            "starts",
            program: """
                #!/bin/sh
                started=$(ls | grep -c started)
                touch "started-$$"
                if [ "$started" = 0 ]; then
                  echo '{"checks": [{"name": "Configuration", "status": "running", "detail": "Reading it", "fix": null}]}'
                  i=0; while [ ! -e seen ] && [ $i -lt \(looks) ]; do sleep \(Self.lookS); i=$((i + 1)); done
                  echo '{"checks": [{"name": "Configuration", "status": "failed", "detail": "It is missing", "fix": "Copy it from the repository."}, {"name": "Headset", "status": "skipped", "detail": "", "fix": null}]}'
                  exit 1
                fi
                if [ "$started" = 1 ]; then
                  echo '{"checks": [{"name": "Configuration", "status": "passed", "detail": "Read", "fix": null}]}'
                  echo 'a second start' >&2
                  exit 3
                fi
                echo '{"ready": {"address": "\(address)", "token": "\(token)"}}'
                i=0; while [ ! -e ended ] && [ $i -lt \(looks) ]; do sleep \(Self.lookS); i=$((i + 1)); done
                exit 3
                """)
        launch(["ADAMUS_PROGRAM_FOLDER": folder])
        try theChecksAreShownAsTheyRunAndOneThatFailedSaysHowToFixIt()
        triedAgainItEndsAndSaysWhy()
        try startedAgainItEndsWhileTheWindowIsUsed()
        outsideItsProjectFolderTheAppSaysSoAndEndsWithItsWindow()
    }

    private func theChecksAreShownAsTheyRunAndOneThatFailedSaysHowToFixIt() throws {
        XCTAssertTrue(app.staticTexts["Starting AdaMus"].appears(), "the checks, as they run")
        // its name, its status, how to fix it and what it found, read as one
        let check = app.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH 'Configuration'"))
            .firstMatch
        XCTAssertTrue(check.comes { $0.label == "Configuration, Checking, Reading it" }, check.label)
        try touch("programs/starts/seen")  // the program may go on
        XCTAssertTrue(app.staticTexts["AdaMus Could Not Start"].appears(), "one failed")
        XCTAssertEqual(check.label, "Configuration, Failed, Copy it from the repository., It is missing")
        let skipped = app.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH 'Headset'"))
        XCTAssertEqual(skipped.firstMatch.label, "Headset, Skipped, as a check it needs did not pass")
    }

    private func triedAgainItEndsAndSaysWhy() {
        app.buttons["Try Again"].click()
        XCTAssertTrue(app.staticTexts["AdaMus Stopped"].appears(), "started again, it passed, then ended")
        XCTAssertTrue(containing("a second start", in: app).exists, "with the last lines it printed")
        XCTAssertTrue(containing("AdaMus ended with status 3.", in: app).exists, "and how it ended")
    }

    /// The window says it ended, and the library, open beside it, waits for it.
    private func startedAgainItEndsWhileTheWindowIsUsed() throws {
        app.buttons["Start Again"].click()
        XCTAssertTrue(sidebarRow("morning_focus").appears(), "started again, and ready")
        let library = openLibrary()
        try touch("programs/starts/ended")
        XCTAssertTrue(app.staticTexts["AdaMus Stopped"].appears(), "the window says it ended")
        XCTAssertTrue(library.staticTexts["AdaMus Is Not Ready"].appears(), "the library waits for it")
    }

    /// And the app ends once its window is closed, as nothing is left to show.
    private func outsideItsProjectFolderTheAppSaysSoAndEndsWithItsWindow() {
        launch(["ADAMUS_PROGRAM_FOLDER": NSTemporaryDirectory()])  // no program there
        XCTAssertTrue(app.staticTexts["AdaMus Is Not in Its Project Folder"].appears())
        app.windows.firstMatch.buttons[XCUIIdentifierCloseWindow].click()
        XCTAssertTrue(app.wait(for: .notRunning, timeout: Self.patience), "ended")
    }
}
