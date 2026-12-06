// A stored session looked at in the window, in one scenario, from its overview to its timeline:
// its results and what its electrodes record; its details, and its name changed in the toolbar and
// changed back; its timeline zoomed and its tracks folded; its playhead put and played; its logs
// read and a line of them copied; a part of it marked, cancelled, then copied; a part of some of
// its tracks commented on, the comment replied to, resolved and deleted. Nothing it does stays.
import XCTest

final class BrowsingTests: WindowTests {
    func testAStoredSessionIsLookedAtFromItsOverviewToItsTimeline() throws {
        theOverviewShowsTheResultsAndWhatEachElectrodeRecords()
        theDetailsShowEachSectionAndTheNameInTheToolbarRenamesTheSession()
        let lane = theTimelineZoomsAndItsTracksFold()
        try thePlayheadPutByAClickAndMovedByADragPlaysFromThere(lane)
        try theLogShowsItsNewestLineAndStaysWhereItIsScrolledTo(lane)
        try aLineOfTheEventsIsCopiedFromItsMenu()
        try aPartMarkedIsCancelledOrCopiedAsWhereItsDataLies(lane)
        try aPartOfSomeTracksIsCommentedOnRepliedToResolvedAndDeleted(lane)
    }

    /// Each result in a box, read as one with its value; the head, whose electrodes say what they
    /// record once chosen; the tools of the timeline there, but off.
    private func theOverviewShowsTheResultsAndWhatEachElectrodeRecords() {
        sidebarRow("morning_focus").click()
        XCTAssertTrue(started.appears(), "the overview first")
        for result in [
            "Focus Detected", "Rest Detected", "Usable Signal", "Music Response", "Music Follows Control",
            "Music Tells States Apart", "Song Heard",
        ] {
            XCTAssertTrue(saying("\(result), ", in: app).appears(), "\(result): its box, read as one, with its value")
        }
        XCTAssertFalse(app.toolbars.buttons["Zoom In"].isEnabled, "the tools of the timeline are there, but off")
        let placeholder = text("Click an electrode to see what it records.", in: app.windows.firstMatch)
        XCTAssertTrue(placeholder.appears(), "the head, nothing chosen yet")
        app.buttons["AF7"].click()  // on its dot, where VoiceOver finds it too
        XCTAssertTrue(
            saying("AF7 records the left prefrontal", in: app).appears(), "what it records, once the head has turned")
        XCTAssertFalse(placeholder.exists)
        app.buttons["Fpz"].click()  // the reference of the Muse
        XCTAssertTrue(saying("Fpz is the reference", in: app).appears())
    }

    /// The name, changed where it stands in the toolbar: one no folder can have is said and not
    /// taken; another is taken once the focus leaves it, or Return is pressed, the session still
    /// chosen, on the same part.
    private func theDetailsShowEachSectionAndTheNameInTheToolbarRenamesTheSession() {
        app.radioButtons["Details"].click()
        for section in ["Run", "Detection", "Signal", "Music Source", "Music", "Processing", "Blocks", "Configuration"]
        {
            XCTAssertTrue(app.staticTexts[section].appears(), section)
        }
        XCTAssertFalse(app.toolbars.buttons["Zoom In"].isEnabled)
        let name = app.toolbars.textFields["Session Name"]
        typeOver(name, "a/b")
        name.typeKey(.tab, modifierFlags: [])
        let refused = app.staticTexts["Use at most 50 characters, without “/” or “:”."]
        XCTAssertTrue(refused.appears(), "a name no folder can have is said")
        app.buttons["OK"].click()
        XCTAssertEqual(name.value as? String, "morning_focus", "and the name stays")

        typeOver(name, Self.storedSessionRenamed)
        name.typeKey(.tab, modifierFlags: [])
        XCTAssertTrue(sidebarRow(Self.storedSessionRenamed).appears(), "renamed once the focus left")
        XCTAssertFalse(sidebarRow("morning_focus").exists)
        XCTAssertTrue(sidebarRow(Self.storedSessionRenamed).isSelected, "still chosen")
        // a segment says it is chosen by its value
        XCTAssertEqual(app.radioButtons["Details"].value as? Int, 1, "on the same part")
        app.radioButtons["Overview"].click()
        XCTAssertTrue(started.appears(), "read under its new name")

        let again = app.toolbars.textFields["Session Name"]
        XCTAssertTrue(again.appears())
        typeOver(again, "morning_focus")
        again.typeKey(.return, modifierFlags: [])
        XCTAssertTrue(sidebarRow("morning_focus").appears(), "renamed with Return")
    }

    /// Zoomed out to the whole session, in, and out again; its groups folded and unfolded; the name
    /// of an electrode's track opens where it is on the head. A point in the lane of its
    /// detection, left of the middle, right of the name of its track.
    private func theTimelineZoomsAndItsTracksFold() -> XCUICoordinate {
        app.radioButtons["Timeline"].click()
        let detection = app.staticTexts["Detection"]  // the name of its track, left of its lane
        XCTAssertTrue(detection.appears(), "the timeline")
        let zoomIn = app.toolbars.buttons["Zoom In"]
        let zoomOut = app.toolbars.buttons["Zoom Out"]
        XCTAssertTrue(zoomIn.comes { $0.isEnabled }, "with its zoom")
        XCTAssertFalse(started.exists, "the overview is left")
        while zoomOut.isEnabled { zoomOut.click() }  // out to the whole session
        XCTAssertTrue(zoomIn.isEnabled, "the whole session, which can be zoomed into")
        zoomIn.click()
        XCTAssertTrue(zoomOut.comes { $0.isEnabled }, "zoomed in, it can be zoomed out of")
        zoomOut.click()
        XCTAssertTrue(zoomOut.comes { !$0.isEnabled }, "and out again, to the whole")

        let focus = app.buttons.matching(NSPredicate(format: "label CONTAINS 'Focus' AND value != nil")).firstMatch
        XCTAssertEqual(focus.value as? String, "Expanded")
        focus.click()
        XCTAssertTrue(detection.vanishes(), "its track folded away")
        XCTAssertEqual(focus.value as? String, "Collapsed")
        focus.click()
        XCTAssertTrue(detection.appears(), "and unfolded")

        let electrode = app.buttons["TP9"]  // the name of the track, a button, under the lanes in view
        XCTAssertTrue(scrolled(to: electrode, from: detection, by: -100), "scrolled down to it")
        electrode.click()
        let popover = app.popovers.firstMatch
        XCTAssertTrue(popover.appears(), "the popover of TP9")
        XCTAssertTrue(saying("TP9 records where the left temporal", in: popover).exists)
        app.typeKey(.escape, modifierFlags: [])
        XCTAssertTrue(popover.vanishes(), "closed")
        XCTAssertTrue(scrolled(to: detection, from: electrode, by: 100), "and up again")
        return detection.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
            .withOffset(CGVector(dx: 200, dy: 0))
    }

    /// The playhead put where a click in the lanes puts it, then moved on by a drag along them:
    /// played, the session goes on from there, not from its start.
    private func thePlayheadPutByAClickAndMovedByADragPlaysFromThere(_ lane: XCUICoordinate) throws {
        let first = try playhead()
        lane.withOffset(CGVector(dx: 50, dy: 0)).click()
        let clicked = try playhead()
        XCTAssertGreaterThan(clicked, first + 1, "put further on by the click")
        lane.withOffset(CGVector(dx: 50, dy: 0)).click(
            forDuration: 0.1, thenDragTo: lane.withOffset(CGVector(dx: 200, dy: 0)))
        let dragged = try playhead()
        XCTAssertGreaterThan(dragged, clicked + 1, "and on by the drag")
        let ruler = try XCTUnwrap(try timesShown().playhead).frame.midY  // the row its time stands in
        onTheScreen(CGPoint(x: lane.screenPoint.x, y: ruler)).click()
        XCTAssertLessThan(try playhead(), dragged - 1, "a click on the ruler puts it there too")
        lane.withOffset(CGVector(dx: 50, dy: 0)).click(
            forDuration: 0.1, thenDragTo: lane.withOffset(CGVector(dx: 200, dy: 0)))
        XCTAssertEqual(try playhead(), dragged, accuracy: 1)
        playASecond()
        let played = try playhead()
        XCTAssertGreaterThan(played, dragged + 0.5, "played on")
        XCTAssertLessThan(played, dragged + 5, "from where it was put, not from the start: \(dragged) → \(played)")
    }

    /// The lines of the log come as the playhead passes them: put late, the session has more of
    /// them than the inspector beside the timeline shows at once, which shows the newest; scrolled
    /// up, it stays there as more come.
    private func theLogShowsItsNewestLineAndStaysWhereItIsScrolledTo(_ lane: XCUICoordinate) throws {
        lane.withOffset(CGVector(dx: 300, dy: 0)).click()
        playASecond()  // the newest lines at the playhead
        app.toolbars.buttons["Show Inspector"].click()
        XCTAssertTrue(app.radioButtons["Events"].appears(), "the logs beside the timeline")
        try showsTheNewestLines("opened")
        app.radioButtons["Events"].click()
        app.radioButtons["Log"].click()  // the log opened anew, all its lines at once
        try showsTheNewestLines("chosen again")
        playASecond()  // more lines come
        try showsTheNewestLines("as more came")

        let line = try XCTUnwrap(firstLineOfTheInspector())
        let scrolledTo = try XCTUnwrap(
            eventually { () -> String? in  // a scroll the window has not taken yet is scrolled again
                onTheScreen(CGPoint(x: line.frame.midX, y: line.frame.midY)).scroll(byDeltaX: 0, deltaY: 300)
                let first = firstLineOfTheInspector()?.said
                return first == line.said ? nil : first
            }, "scrolled up")
        let before = try playhead()
        playASecond()  // more lines come, two a second
        XCTAssertGreaterThan(try playhead(), before + 0.5, "more lines came")
        XCTAssertEqual(firstLineOfTheInspector()?.said, scrolledTo, "it stays where it was scrolled to")
    }

    /// It copies into the clipboard of the computer, as the operator's copy would.
    private func aLineOfTheEventsIsCopiedFromItsMenu() throws {
        app.radioButtons["Events"].click()  // those behind the playhead
        let time = try XCTUnwrap(firstLineOfTheInspector(), "a line of the events, by its time")
        NSPasteboard.general.clearContents()
        let line = CGPoint(x: time.frame.midX, y: time.frame.midY)
        onTheScreen(line).rightClick()
        let copy = try XCTUnwrap(openMenuItem("Copy", by: line), "Copy in the menu of the line")
        onTheScreen(copy).click()
        let copied = NSPasteboard.general.string(forType: .string) ?? ""
        XCTAssertTrue(copied.hasPrefix(time.said + "\t"), "the whole line: \(copied)")
        app.toolbars.buttons["Hide Inspector"].click()
        XCTAssertTrue(app.radioButtons["Events"].vanishes(), "the inspector hidden again")
    }

    /// A part marked with Shift and a drag is over every track, and the program says where its
    /// data lies: cancelled, nothing is copied; copied, it goes into the clipboard of the computer,
    /// as the operator's copy would, and the sheet stays, for a comment.
    private func aPartMarkedIsCancelledOrCopiedAsWhereItsDataLies(_ lane: XCUICoordinate) throws {
        let cancelled = markPart(from: lane, holding: .shift)
        XCTAssertTrue(text("All Tracks", in: cancelled).exists, "over every track")
        NSPasteboard.general.clearContents()
        cancelled.buttons["Cancel"].click()
        XCTAssertTrue(cancelled.vanishes())
        XCTAssertNil(NSPasteboard.general.string(forType: .string), "nothing copied")

        let sheet = markPart(from: lane, holding: .shift)
        sheet.buttons["Copy"].click()
        XCTAssertTrue(sheet.buttons["Copied"].appears(), "said so")
        let copied = NSPasteboard.general.string(forType: .string) ?? ""
        let data = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: Data(copied.utf8)) as? [String: Any],
            "the part, as data: \(copied.prefix(300))")
        XCTAssertEqual((data["session"] as? [String: Any])?["name"] as? String, "morning_focus")
        XCTAssertTrue((data["part"] as? [String: Any])?["tracks"] is NSNull, "over every track")
        XCTAssertFalse(containing("raw_csv_lines", in: sheet).exists, "copied, not shown")
        sheet.buttons["Cancel"].click()
        XCTAssertTrue(sheet.vanishes())
    }

    /// With no comment, the inspector says how to make one, its picker where it stands over a log.
    /// A part marked with Option and a drag down from the lane of the detection is over the tracks
    /// the drag crossed; a comment on it is written at once and added by Return, and shown in the
    /// inspector by who wrote it, where it cannot be changed, and tinted over its lanes; its part,
    /// clicked, puts the playhead at its start; it is replied to by the button of the reply and by
    /// Return; a reply written meanwhile outside the app (as Claude's, into the folder) is shown
    /// once the app comes to the front; the comment is resolved, which takes no reply and is no
    /// longer tinted, and opened again; a reply is deleted alone once asked again, not when the
    /// question is cancelled, then the comment with the rest: each as the program keeps it.
    private func aPartOfSomeTracksIsCommentedOnRepliedToResolvedAndDeleted(_ lane: XCUICoordinate) throws {
        app.toolbars.buttons["Show Inspector"].click()
        let picker = app.radioButtons["Comments"]
        XCTAssertTrue(picker.appears())
        let overALog = picker.frame.minY
        picker.click()
        XCTAssertTrue(app.staticTexts["No Comments"].appears(), "how to make one")
        XCTAssertEqual(picker.frame.minY, overALog, "the picker where it stood, not fallen to the middle")
        app.toolbars.buttons["Hide Inspector"].click()

        let sheet = markPart(from: lane, holding: .option, down: 120)
        XCTAssertFalse(text("All Tracks", in: sheet).exists, "not over every track")
        XCTAssertTrue(containing("Detection", in: sheet).exists, "over the track the drag began on")
        XCTAssertFalse(sheet.buttons["Add Comment"].isEnabled, "nothing written yet")
        app.typeText("Noisy here.")  // where the focus is: the field of the comment
        XCTAssertEqual(sheet.textFields["Comment"].value as? String, "Noisy here.")
        XCTAssertTrue(sheet.buttons["Add Comment"].isEnabled)
        app.typeKey(.return, modifierFlags: [])
        XCTAssertTrue(sheet.vanishes(), "added")
        XCTAssertTrue(app.staticTexts["Noisy here."].appears(), "in the inspector, among the comments")
        XCTAssertEqual(picker.value as? Int, 1)
        let changeable = app.textFields.matching(NSPredicate(format: "value == 'Noisy here.'"))
        XCTAssertFalse(changeable.firstMatch.exists, "not to be changed")
        XCTAssertTrue(app.staticTexts[NSFullUserName()].exists, "written by the one at this computer")
        var stored = try storedComment()
        XCTAssertTrue(stored.tracks.contains("detection") && stored.tracks.count > 1, "the tracks crossed")
        XCTAssertEqual(stored.texts, ["Noisy here."])
        let inThePart = lane.withOffset(CGVector(dx: 75, dy: 0)).screenPoint
        let tinted = try XCTUnwrap(yellowOfTheLanes(at: inThePart))

        app.buttons.matching(NSPredicate(format: "label CONTAINS ' · '")).firstMatch.click()
        let start = try XCTUnwrap(try storedComments().first?["start_s"] as? Double)
        XCTAssertEqual(try playhead(), start, accuracy: 0.1, "the playhead at the start of the part")

        let reply = app.textFields["Reply"]
        XCTAssertFalse(app.buttons["Reply"].isEnabled, "nothing written yet")
        reply.click()
        reply.typeText("Fixed.")
        app.buttons["Reply"].click()
        XCTAssertTrue(app.staticTexts["Fixed."].appears(), "the reply under the comment")
        XCTAssertEqual(reply.value as? String ?? "", "", "the field emptied")
        reply.click()
        reply.typeText("Checked.")
        app.typeKey(.return, modifierFlags: [])
        XCTAssertTrue(app.staticTexts["Checked."].appears(), "sent by Return too")
        XCTAssertEqual(try storedComment().texts, ["Noisy here.", "Fixed.", "Checked."])

        let session = try XCTUnwrap(try sessionIDs()[Self.storedSession])
        let id = try XCTUnwrap(try storedComments().first?["id"] as? String)
        try askTheProgram("POST", "api/sessions/\(session)/comments/\(id)", json: ["text": "Written outside."])
        XCUIApplication(bundleIdentifier: "com.apple.finder").activate()  // written meanwhile, as by Claude
        app.activate()
        XCTAssertTrue(app.staticTexts["Written outside."].appears(), "read again as the app comes to the front")

        app.buttons["Resolve"].click()
        XCTAssertTrue(app.buttons["Reopen"].appears(), "resolved")
        XCTAssertFalse(reply.exists, "no reply to a resolved comment")
        stored = try storedComment()
        XCTAssertTrue(stored.resolved)
        XCTAssertLessThan(try XCTUnwrap(yellowOfTheLanes(at: inThePart)), tinted - 0.1, "no longer tinted")
        app.buttons["Reopen"].click()
        XCTAssertTrue(reply.appears(), "open again")
        XCTAssertFalse(try storedComment().resolved)
        XCTAssertEqual(try XCTUnwrap(yellowOfTheLanes(at: inThePart)), tinted, accuracy: 0.02, "tinted again")

        app.buttons["Delete Reply"].firstMatch.click()
        XCTAssertTrue(app.staticTexts["Delete Reply?"].appears(), "asked again")
        app.buttons["Cancel"].click()
        XCTAssertTrue(app.staticTexts["Delete Reply?"].vanishes())
        XCTAssertEqual(try storedComment().texts.count, 4, "nothing deleted")
        app.buttons["Delete Reply"].firstMatch.click()
        app.buttons["Delete"].click()
        XCTAssertNotNil(
            eventually { try? storedComment().texts == ["Noisy here.", "Checked.", "Written outside."] ? true : nil },
            "a reply deleted alone")
        app.buttons["Delete Comment"].click()
        XCTAssertTrue(app.staticTexts["Delete Comment?"].appears(), "asked again")
        app.buttons["Delete"].click()
        XCTAssertTrue(app.staticTexts["No Comments"].appears(), "deleted with its replies")
        XCTAssertTrue(try storedComments().isEmpty)
        XCTAssertEqual(picker.frame.minY, overALog, "the picker where it stood, not fallen to the middle")
    }

    // MARK: Helpers

    /// The session played for a second from its playhead, then paused.
    private func playASecond() {
        app.buttons["Play"].click()
        sleep(1)
        app.buttons["Pause"].click()
    }

    /// A part of the timeline marked with a drag from ``from``, ``down`` points down too, with
    /// ``keys`` held: the sheet of it.
    private func markPart(from: XCUICoordinate, holding keys: XCUIElement.KeyModifierFlags, down: CGFloat = 0)
        -> XCUIElement
    {
        XCUIElement.perform(withKeyModifiers: keys) {
            from.click(forDuration: 0.1, thenDragTo: from.withOffset(CGVector(dx: 150, dy: down)))
        }
        let sheet = app.sheets.firstMatch
        XCTAssertTrue(sheet.buttons["Cancel"].appears(), "the sheet of the part marked")
        return sheet
    }

    /// How yellow the lanes are at ``point`` of the screen with the inspector hidden, as wide as
    /// when the part was marked there; the inspector shown again after.
    private func yellowOfTheLanes(at point: CGPoint) -> CGFloat? {
        app.toolbars.buttons["Hide Inspector"].click()
        XCTAssertTrue(app.radioButtons["Comments"].vanishes())
        sleep(1)  // the lanes widened back
        let yellow = yellow(at: point)
        app.toolbars.buttons["Show Inspector"].click()
        XCTAssertTrue(app.radioButtons["Comments"].appears())
        return yellow
    }

    /// How yellow the window is at ``point`` of the screen, as it is seen there now: how far its
    /// red and green are above its blue (a yellow tint lightens a dark blue too).
    private func yellow(at point: CGPoint) -> CGFloat? {
        let window = app.windows.firstMatch
        let frame = window.frame
        guard let tiff = window.screenshot().image.tiffRepresentation, let bitmap = NSBitmapImageRep(data: tiff)
        else { return nil }
        let scale = CGFloat(bitmap.pixelsWide) / frame.width  // pixels to a point
        let x = Int((point.x - frame.minX) * scale)
        let y = Int((point.y - frame.minY) * scale)
        guard let colour = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) else { return nil }
        return (colour.redComponent + colour.greenComponent) / 2 - colour.blueComponent
    }

    /// The one comment the program keeps on the stored session: the texts of its entries, the ids
    /// of its tracks, and whether it is resolved.
    private func storedComment() throws -> (texts: [String], tracks: [String], resolved: Bool) {
        let comment = try XCTUnwrap(try storedComments().first, "a comment kept")
        let entries = comment["entries"] as? [[String: Any]] ?? []
        return (
            entries.compactMap { $0["text"] as? String }, comment["tracks"] as? [String] ?? [],
            comment["resolved"] as? Bool ?? false
        )
    }

    /// That the inspector shows the newest lines of its log, the oldest out of view above.
    private func showsTheNewestLines(_ when: String) throws {
        let paused = try playhead()
        let shown = eventually { () -> [Double]? in
            let lines = (try? timesShown().lines.compactMap(\.seconds)) ?? []
            return (lines.max() ?? 0) > paused - 1 ? lines : nil
        }
        XCTAssertNotNil(shown, "the newest lines in view, \(when): \((try? timesShown().lines.map(\.said)) ?? [])")
        XCTAssertGreaterThan(shown?.min() ?? 0, 0, "the oldest lines are above, out of view, \(when)")
    }

    /// The times the window shows, read in one look at the whole of it, not one by one, which
    /// takes seconds each and lets the window change between them: those of the lines of the
    /// inspector at its right, top to bottom, where its scroll area shows them, and the time of
    /// the playhead, the first at its left.
    private func timesShown() throws -> (lines: [ShownTime], playhead: ShownTime?) {
        let window = try app.windows.firstMatch.snapshot()
        var times = [ShownTime]()
        var areas = [CGRect]()
        var left = [window]
        while let next = left.popLast() {
            if next.elementType == .scrollView { areas.append(next.frame) }
            if next.elementType == .staticText, let said = next.value as? String,
                said.wholeMatch(of: #/.*\d:\d\d[.,]\d/#) != nil
            {
                times.append(ShownTime(said: said, frame: next.frame))
            }
            left += next.children
        }
        let middle = window.frame.midX
        let inView = { (time: ShownTime) in
            areas.contains {
                $0.minX > middle && $0.contains(CGPoint(x: time.frame.midX, y: time.frame.midY))
            }
        }
        let lines = times.filter { $0.frame.minX > middle && inView($0) }.sorted {
            $0.frame.minY < $1.frame.minY
        }
        return (lines, times.filter { $0.frame.maxX < middle }.min { $0.frame.minX < $1.frame.minX })
    }

    /// The time of the first line of the log the inspector shows, once there is one.
    private func firstLineOfTheInspector() -> ShownTime? {
        eventually { try? timesShown().lines.first }
    }

    /// The seconds the playhead is at.
    private func playhead() throws -> Double {
        try XCTUnwrap(timesShown().playhead?.seconds, "the time of the playhead")
    }

    /// A point of the screen, to be clicked there.
    /// Whether the tracks were scrolled ``by`` (up when more than 0) in the column of the names
    /// of the tracks, at the middle of the window, until ``element`` could be clicked.
    private func scrolled(to element: XCUIElement, from: XCUIElement, by delta: CGFloat) -> Bool {
        let names = CGPoint(x: from.frame.midX, y: app.windows.firstMatch.frame.midY)
        return eventually { () -> Bool? in
            if element.isHittable { return true }
            onTheScreen(names).scroll(byDeltaX: 0, deltaY: delta)
            return nil
        } ?? false
    }

    private func onTheScreen(_ point: CGPoint) -> XCUICoordinate {
        let window = app.windows.firstMatch
        return window.coordinate(withNormalizedOffset: .zero)
            .withOffset(CGVector(dx: point.x - window.frame.minX, dy: point.y - window.frame.minY))
    }

    /// The middle of the item ``title`` of the menu opened by ``point``, read in one look at the
    /// whole app: asked one by one, every item of every menu of the app, the menu bar's too,
    /// took seconds each. The closed menus' items lie away from the point, if anywhere.
    private func openMenuItem(_ title: String, by point: CGPoint) throws -> CGPoint? {
        var items = [CGRect]()
        var left = [try app.snapshot()]
        while let next = left.popLast() {
            if next.elementType == .menuItem, next.title == title, !next.frame.isEmpty { items.append(next.frame) }
            left += next.children
        }
        let away = { (item: CGRect) in hypot(item.midX - point.x, item.midY - point.y) }
        return items.min { away($0) < away($1) }.map { CGPoint(x: $0.midX, y: $0.midY) }
    }
}
