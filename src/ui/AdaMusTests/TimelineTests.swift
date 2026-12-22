// The timeline: its pyramids draw what the samples hold at any zoom, its scale and ruler, and
// the rows it shares the height of the window between.
import AVFoundation
import Foundation
import SwiftUI
import Testing

struct PyramidTests {
    /// Values with no order a pyramid could lean on, the same in every run: the fractions of
    /// the multiples of the golden ratio, spread over -100 to 100.
    private static let samples: [Float] = (0..<5000).map { index in
        let fraction = (Double(index) * 0.618_033_988_749_895).truncatingRemainder(dividingBy: 1)
        return Float(fraction * 200 - 100)
    }

    /// The lowest and highest of the samples from ``from`` up to ``to`` seconds, at 100 a second.
    private func extremes(from: Double, to: Double) -> (Float, Float) {
        let first = max(0, Int((from * 100).rounded()))
        let last = min(Self.samples.count, Int((to * 100).rounded()))
        let part = Self.samples[first..<max(first, last)]
        return (part.min() ?? .infinity, part.max() ?? -.infinity)
    }

    /// A column as wide as a bucket of a level, or the samples themselves: exactly its samples.
    @Test(arguments: [0.01, 0.04, 0.16, 0.64, 2.56])
    func aColumnAsWideAsABucketIsExactlyItsSamples(width: Double) {
        let pyramid = Pyramid(samples: Self.samples, rate: 100, start: 0)
        for column in pyramid.columns(from: 5, to: 45, width: width) where column.time >= 5 && column.time + width <= 45
        {
            let (low, high) = extremes(from: column.time, to: column.time + width)
            #expect((column.low, column.high) == (low, high), "at \(column.time)")
        }
    }

    /// At any other width, a column holds what lies in it, and nothing farther than a bucket
    /// (no wider than the column) beyond it; and the whole span keeps its extremes.
    @Test(arguments: [0.03, 0.25, 1.0, 3.7, 9.9])
    func aColumnOfAnyWidthHoldsItsSamplesAndNoFarther(width: Double) {
        let pyramid = Pyramid(samples: Self.samples, rate: 100, start: 0)
        let columns = pyramid.columns(from: 0, to: 50, width: width)
        for column in columns {
            let (low, high) = extremes(from: column.time - width, to: column.time + 2 * width)
            #expect(column.low >= low && column.high <= high, "at \(column.time)")
        }
        #expect(columns.map(\.low).min() == Self.samples.min())
        #expect(columns.map(\.high).max() == Self.samples.max())
    }

    @Test func aGapIsLeftOutAndAColumnOfSomeNumbersKeepsThem() {
        let samples: [Float] = [1, 2, .nan, .nan, .nan, .nan, 5, .nan]
        let pyramid = Pyramid(samples: samples, rate: 1, start: 0)
        #expect(
            pyramid.columns(from: 0, to: 8, width: 2) == [
                EnvelopePoint(time: 0, low: 1, high: 2), EnvelopePoint(time: 6, low: 5, high: 5),
            ])
    }

    @Test func aSoundTakesItsLowsAndHighsFromItsOwnHalves() {
        let pyramid = Pyramid(low: [-1, -3, -2, -4], high: [1, 2, 3, 2], rate: 1, start: -1)
        // its buckets at -1, 0, 1 and 2 s, in columns of 2 s from -2, 0 and 2 s
        #expect(
            pyramid.columns(from: -1, to: 3, width: 2) == [
                EnvelopePoint(time: -2, low: -1, high: 1), EnvelopePoint(time: 0, low: -3, high: 3),
                EnvelopePoint(time: 2, low: -4, high: 2),
            ])
    }

    @Test func aSpanThatBeginsWithinABucketHasThatBucket() {
        let pyramid = Pyramid(samples: [5, 1, 2, 3], rate: 1, start: 0)
        #expect(pyramid.columns(from: 0.5, to: 2, width: 1).first == EnvelopePoint(time: 0, low: 5, high: 5))
    }

    @Test func eachLevelHasBucketsFourTimesAsLargeAsTheOneBelow() {
        let pyramid = Pyramid(samples: [Float](repeating: 0, count: 1000), rate: 1, start: 0)
        #expect(pyramid.levels.map(\.size) == [4, 16, 64, 256])
        #expect(pyramid.levels.map(\.low.count) == [250, 63, 16, 4])
    }

    @Test func nothingIsDrawnOfNoSpanOrOutsideTheSamples() {
        let pyramid = Pyramid(samples: [1, 2, 3], rate: 1, start: 10)
        #expect(pyramid.columns(from: 5, to: 5, width: 1).isEmpty)
        #expect(pyramid.columns(from: 0, to: 5, width: 1).isEmpty)
        #expect(pyramid.columns(from: 20, to: 30, width: 1).isEmpty)
    }
}

struct TimeScaleTests {
    @Test func timesAndPointsAreTheInverseOfEachOther() {
        let scale = TimeScale(leading: 30, pointsPerSecond: 20)
        #expect(scale.x(of: 31.5) == 30)
        #expect(scale.time(at: 30) == 31.5)
    }

    @Test func theRulerLeavesRoomForItsLabels() {
        #expect(TickSpacing.seconds(forPointsPerSecond: 100) == 1)
        #expect(TickSpacing.seconds(forPointsPerSecond: 10) == 10)
        #expect(TickSpacing.seconds(forPointsPerSecond: 0.001) == 3600)  // the widest there is
    }
}

struct TimelineRowTests {
    private let groups = [
        TrackGroup(
            title: "EEG", colour: .teal,
            tracks: [
                .signal(
                    SignalTrack(id: "a", title: "AF7", caption: nil, scale: 50, rateHz: 256, samples: 1, layers: 1)),
                .signal(
                    SignalTrack(id: "b", title: "AF8", caption: nil, scale: 50, rateHz: 256, samples: 1, layers: 1)),
            ]),
        TrackGroup(
            title: "Focus", colour: .purple,
            tracks: [
                .curve(curve("d", bands: [Band(startS: 0, endS: 1, title: "Rest", colour: .indigo)])),
                .curve(curve("c", bands: [])),
            ]),
    ]

    private static func curve(_ id: String, bands: [Band]) -> CurveTrack {
        CurveTrack(
            id: id, title: id, caption: nil, steps: [], reference: nil, above: nil, below: nil, bands: bands,
            stepped: false)
    }

    @Test func eachRowIsAsHighAsItsKindAndACurveWithAStripHigherWhateverIsFolded() {
        let rows = TimelineRow.rows(of: groups, folded: [])
        let (group, signal, curve) = (Metrics.Row.group, Metrics.Row.signal, Metrics.Row.curve)
        let striped = curve + Metrics.Row.strip
        #expect(rows.map(\.height) == [group, signal, signal, group, striped, curve])
        let folded = TimelineRow.rows(of: groups, folded: ["EEG"])
        #expect(folded.map(\.height) == [group, group, striped, curve])  // the rest no higher than before
    }

    @Test func aFoldedGroupShowsOnlyItsTitle() {
        let rows = TimelineRow.rows(of: groups, folded: ["EEG"])
        #expect(rows.map(\.id) == ["group:EEG", "group:Focus", "track:d", "track:c"])
    }

    /// Rows from the top: EEG 0 to 24, AF7 to 104, AF8 to 184, Focus to 208, d to 280, c to 336.
    @Test func aDragCrossesTheTracksOfTheRowsItTouchesEitherWay() {
        let rows = TimelineRow.rows(of: groups, folded: [])
        #expect(TimelineRow.tracks(from: 30, to: 120, in: rows) == ["a", "b"])
        #expect(TimelineRow.tracks(from: 120, to: 30, in: rows) == ["a", "b"])
        #expect(TimelineRow.tracks(from: 50, to: 50, in: rows) == ["a"])  // within one row
        #expect(TimelineRow.tracks(from: 103, to: 104, in: rows) == ["a", "b"])  // the edge of the next
        #expect(TimelineRow.tracks(from: 120, to: 230, in: rows) == ["b", "d"])  // a title between
        #expect(TimelineRow.tracks(from: 5, to: 10, in: rows).isEmpty)  // the title of a group unfolded
    }

    @Test func theTitleOfAFoldedGroupStandsForAllItsTracks() {
        let rows = TimelineRow.rows(of: groups, folded: ["EEG"])  // EEG 0 to 24, Focus to 48, d to 120
        #expect(TimelineRow.tracks(from: 10, to: 60, in: rows) == ["a", "b", "d"])
        #expect(rows.filter { $0.isUnder(["b"]) }.map(\.id) == ["group:EEG"])
    }

    @Test func eachRowLiesUnderTheOnesAboveIt() {
        #expect(TimelineRow.rows(of: groups, folded: []).map(\.top) == [0, 24, 104, 184, 208, 280])
        #expect(TimelineRow.rows(of: groups, folded: ["EEG"]).map(\.top) == [0, 24, 48, 120])
    }

    @Test func aPartMarkedShowsItsTracksInTheirGroupsAndAPartOverEveryTrackEveryTrack() {
        let marked = MarkedPartTracks.groups(of: groups, under: ["c", "a"])
        #expect(marked.map(\.title) == ["EEG", "Focus"])
        #expect(marked.map { $0.tracks.map(\.id) } == [["a"], ["c"]], "in the order of the timeline")
        #expect(marked.map(\.colour) == [.teal, .purple])
        #expect(MarkedPartTracks.groups(of: groups, under: ["d"]).map(\.title) == ["Focus"], "no group empty")
        #expect(MarkedPartTracks.groups(of: groups, under: nil) == groups)
    }

    @Test func aPartLiesOverTheRowsOfItsTracksAndOverEveryRowWhenOverEveryTrack() {
        let rows = TimelineRow.rows(of: groups, folded: [])
        #expect(rows.filter { $0.isUnder(["d", "a"]) }.map(\.id) == ["track:a", "track:d"])
        #expect(rows.filter { $0.isUnder(nil) }.count == rows.count)
        #expect(!rows.contains { $0.isUnder([]) || $0.isUnder(["gone"]) })
    }
}

@MainActor
struct TimelineModelTests {
    /// A timeline of ``span`` seconds, its plots 600 points wide.
    private func model(span: Double = 100, tracks: [Track] = []) -> TimelineModel {
        let timeline = Timeline(
            startS: 0, endS: span, groups: [TrackGroup(title: "All", colour: .teal, tracks: tracks)], legend: [],
            consoles: [])
        let model = TimelineModel(timeline: timeline) { URL(string: "http://sound.stub/\($0)")! }
        model.plotWidthChanged(to: 600)
        return model
    }

    @Test func aZoomKeepsTheTimeInTheMiddleOfTheViewWhereItIs() {
        let model = model()
        #expect(model.visibleSeconds == TimelineModel.openingSeconds)
        model.zoom(by: 2)  // 0 to 60 s, then 15 to 45 s
        #expect(model.visibleSeconds == 30 && model.scrollX == 15)
        model.scrollX = 40  // as the operator scrolled: 40 to 70 s
        model.zoom(by: 2)
        #expect(model.visibleSeconds == 15 && model.scrollX == 47.5)
    }

    @Test func aPinchKeepsTheTimeUnderTheFingersWhereItIs() {
        let model = model()
        model.zoom(by: 2, around: 10)  // a sixth of the way across 0 to 60 s, before and after
        #expect(model.visibleSeconds == 30 && model.scrollX == 5)
    }

    @Test func aZoomStopsAtTheNarrowestViewAndAtTheWholeSession() {
        let model = model()
        model.zoom(by: 100)
        #expect(model.visibleSeconds == TimelineModel.narrowestSeconds && !model.canZoomIn && model.canZoomOut)
        model.zoom(by: 0.001)
        #expect(model.visibleSeconds == 100 && model.scrollX == 0 && !model.canZoomOut && model.canZoomIn)
    }

    @Test func aNarrowerOrWiderViewKeepsTheZoomAndWhereItBegins() {
        let model = model()
        model.scrollX = 20
        model.plotWidthChanged(to: 300)  // an inspector slid in: half as much in view
        #expect(model.pointsPerSecond == 10 && model.visibleSeconds == 30 && model.scrollX == 20)
        model.plotWidthChanged(to: 1200)  // wider than the session at this zoom: the whole of it
        #expect(model.visibleSeconds == 100 && model.pointsPerSecond == 12 && model.scrollX == 0)
        model.plotWidthChanged(to: 600)  // the whole session in view stays whole
        #expect(model.visibleSeconds == 100 && model.pointsPerSecond == 6 && !model.canZoomOut)
    }

    @Test func aSlidingSidebarDoesNotTellTheToolbarOfZoomLimitsThatStayed() {
        let model = model()
        nonisolated(unsafe) var told = false
        withObservationTracking {
            _ = model.canZoomIn
            _ = model.canZoomOut
        } onChange: {
            told = true
        }
        for width in stride(from: 590.0, through: 400, by: -10) { model.plotWidthChanged(to: width) }
        #expect(!told)
        model.zoom(by: 0.001)  // the whole session: it can zoom out no more
        #expect(told && !model.canZoomOut)
    }

    @Test func aDragWithShiftMarksThePartItCrossedEitherWayAndItIsAskedAbout() {
        let model = model()  // 10 points a second
        model.mark(fromLanesX: 300, toLanesX: 100)
        #expect(model.marked == MarkedPart(startS: 10, endS: 30) && model.asked == nil)  // while it is dragged
        model.endMarking()
        #expect(model.asked == MarkedPart(startS: 10, endS: 30) && model.marked == model.asked)
        model.forgetMarked()  // its sheet closed
        #expect(model.marked == nil && model.asked == nil)
    }

    @Test func aDragWithOptionMarksTheTracksItCrossedAndOneOverNoTrackNothing() {
        let model = model()
        model.mark(fromLanesX: 300, toLanesX: 100, tracks: ["b", "a"])
        model.endMarking()
        #expect(model.asked == MarkedPart(startS: 10, endS: 30, tracks: ["b", "a"]))
        model.forgetMarked()
        model.mark(fromLanesX: 100, toLanesX: 300, tracks: [])
        model.endMarking()
        #expect(model.marked == nil && model.asked == nil)
    }

    @Test func theTracksOfAPartAreSaidByTheirTitlesInTheOrderOfTheTimelineThenIdsOfNoTrack() {
        let curve = { (id: String) in
            Track.curve(
                CurveTrack(
                    id: id, title: id.uppercased(), caption: nil, steps: [], reference: nil, above: nil, below: nil,
                    bands: [], stepped: false))
        }
        let model = model(tracks: [curve("x"), curve("y"), curve("z")])
        #expect(model.titles(of: nil) == "All Tracks")
        #expect(model.titles(of: ["z", "x"]) == ["X", "Z"].formatted(.list(type: .and, width: .narrow)))
        #expect(model.titles(of: ["y"]) == "Y")
        #expect(model.titles(of: ["AF7", "x"]) == ["X", "AF7"].formatted(.list(type: .and, width: .narrow)))
    }

    @Test func aPartIsMarkedAsFarAsTheSessionReaches() {
        let model = model()
        model.mark(fromLanesX: -50, toLanesX: 5000)
        #expect(model.marked == MarkedPart(startS: 0, endS: 100))
    }

    @Test func aClickWithShiftMarksNothing() {
        let model = model()
        model.mark(fromLanesX: 100, toLanesX: 100 + Double(Metrics.leastMarked) - 1)
        model.endMarking()
        #expect(model.marked == nil && model.asked == nil)
        model.mark(fromLanesX: 100, toLanesX: 100 + Double(Metrics.leastMarked))
        model.endMarking()
        #expect(model.asked == MarkedPart(startS: 10, endS: 10 + Double(Metrics.leastMarked) / 10))
    }

    @Test func aPartIsSaidFromWhenToWhenAsTheTimelineWritesTimesAndHowLong() {
        let said = MarkedPart(startS: 62.5, endS: 80).span
        let length = 17.5.formatted(.number.precision(.fractionLength(1)))
        #expect(
            said
                == "\(ValueFormatting.clock(62.5, tenths: true)) – \(ValueFormatting.clock(80, tenths: true)) (\(length) s)"
        )
        #expect(said.hasPrefix("1:02") && said.hasSuffix(" s)"))
    }

    @Test func theViewNeverScrollsPastEitherEndOfTheSession() {
        let model = model()
        model.scroll(to: -10)
        #expect(model.scrollX == 0)
        model.scroll(to: 90)
        #expect(model.scrollX == 100 - TimelineModel.openingSeconds)
    }

    @Test func thePlayheadBeginsWhereTheMusicDoesAndAClickOnTheLanesMovesItThere() {
        let audio = AudioTrack(
            id: "sound", title: "Sound", caption: nil, startS: 3, durationS: 50, rateHz: 1, buckets: 50, level: [])
        let model = model(tracks: [.audio(audio)])
        #expect(model.playhead == 3)  // shown before Play, where Play starts
        model.seek(toLanesX: 200)  // 600 points for 60 s: 20 s from the start
        #expect(model.playhead == 20)
    }

    @Test func aStemInClipsIsDrawnFromItsEnvelopeLowerThanTheMusicWhichIsWhatPlays() async throws {
        let stem = ClipTrack(
            id: "stem", title: "Stem", caption: nil, startS: 1, rateHz: 1, buckets: 2,
            clips: [Clip(startS: 1, endS: 2, title: nil)])
        let music = AudioTrack(
            id: "sound", title: "Sound", caption: nil, startS: 3, durationS: 2, rateHz: 1, buckets: 2, level: [])
        let model = model(tracks: [.clips(stem), .audio(music)])
        #expect(model.soundURL == URL(string: "http://sound.stub/sound") && model.playhead == 3)
        let samples: [String: [Float]] = ["stem": [-1, -2, 1, 2], "sound": [-1, -1, 1, 1]]
        try await model.load { samples[$0] ?? [] }
        let envelope = try #require(model.pyramids["stem"]?.first)
        #expect(envelope.samples.low == [-1, -2] && envelope.samples.high == [1, 2] && envelope.start == 1)
        let rows = TimelineRow.rows(
            of: [TrackGroup(title: "Stems", colour: .pink, tracks: [.clips(stem), .audio(music)])], folded: [])
        #expect(rows.map(\.height) == [Metrics.Row.group, Metrics.Row.clips, Metrics.Row.signal])
    }

    @Test func thePlayheadStaysWithinTheSessionAndIsBroughtIntoView() {
        let model = model()
        model.scrollX = 20
        model.seek(to: -5)
        #expect(model.playhead == 0 && model.scrollX == 0)
        model.seek(to: 150)
        #expect(model.playhead == 100 && model.scrollX == 100 - TimelineModel.openingSeconds)
        model.scrollX = 30
        model.seek(to: 70)  // in view: the view stays
        #expect(model.playhead == 70 && model.scrollX == 30)
    }

    @Test func eachLayerOfASignalAndTheSoundGetPyramidsOfTheirOwnSamples() async throws {
        let signal = SignalTrack(id: "eeg", title: "EEG", caption: nil, scale: 1, rateHz: 1, samples: 3, layers: 2)
        let audio = AudioTrack(
            id: "sound", title: "Sound", caption: nil, startS: 2, durationS: 2, rateHz: 1, buckets: 2, level: [])
        let model = model(tracks: [.signal(signal), .audio(audio)])
        let samples: [String: [Float]] = ["eeg": [1, 2, 3, 10, 20, 30], "sound": [-1, -2, 1, 2]]
        try await model.load { samples[$0] ?? [] }
        #expect(model.pyramids["eeg"]?.map(\.samples.low) == [[1, 2, 3], [10, 20, 30]])
        let sound = try #require(model.pyramids["sound"]?.first)
        #expect(sound.samples.low == [-1, -2] && sound.samples.high == [1, 2] && sound.start == 2)
        #expect(model.soundURL == URL(string: "http://sound.stub/sound"))
    }
}

@MainActor
struct PlaybackTests {
    @Test func aSoundThatCannotBePlayedSaysWhyAndDoesNotPlay() async throws {
        let audio = AudioTrack(
            id: "sound", title: "Sound", caption: nil, startS: 0, durationS: 2, rateHz: 1, buckets: 2, level: [])
        let timeline = Timeline(
            startS: 0, endS: 2, groups: [TrackGroup(title: "Music", colour: .pink, tracks: [.audio(audio)])],
            legend: [], consoles: [])
        let notSound = try SmallProgram.write("not a sound", to: try SmallProgram.newFolder().appending(path: "x.wav"))
        let model = TimelineModel(timeline: timeline) { _ in notSound }
        defer { model.stop() }
        model.togglePlayback()
        try await StubProgram.until("the player has found it cannot play") { model.playbackProblem != nil }
        #expect(!model.playing)
        model.togglePlayback()
        #expect(!model.playing)
    }

    @Test func aSoundPlayedToItsEndLeavesThePlayheadThereAndPlaysAgainFromItsStart() async throws {
        let seconds = 0.3
        let audio = AudioTrack(
            id: "sound", title: "Sound", caption: nil, startS: 0, durationS: seconds, rateHz: 1, buckets: 1, level: [])
        let timeline = Timeline(
            startS: 0, endS: seconds, groups: [TrackGroup(title: "Music", colour: .pink, tracks: [.audio(audio)])],
            legend: [], consoles: [])
        let sound = try silence(seconds: seconds)
        let model = TimelineModel(timeline: timeline) { _ in sound }
        defer { model.stop() }
        model.togglePlayback()
        try await StubProgram.until("it has played to its end") { !model.playing && model.playhead == seconds }
        model.togglePlayback()
        #expect(model.playing, "Play plays it again")
    }

    /// The music of a session of 200 s, from its start, its plots 600 points wide: 60 s in view,
    /// 10 points a second. Its sound is never there: the player finds so only once the test waits.
    private func playable() -> TimelineModel {
        let audio = AudioTrack(
            id: "sound", title: "Sound", caption: nil, startS: 0, durationS: 200, rateHz: 1, buckets: 200,
            level: [])
        let timeline = Timeline(
            startS: 0, endS: 200, groups: [TrackGroup(title: "Music", colour: .pink, tracks: [.audio(audio)])],
            legend: [], consoles: [])
        let model = TimelineModel(timeline: timeline) { _ in URL(filePath: "/nowhere/sound.wav") }
        model.plotWidthChanged(to: 600)
        return model
    }

    @Test func theViewFollowsThePlayheadItShowedAtPlayUntilItIsScrolledOutOfView() {
        let model = playable()
        defer { model.stop() }
        model.togglePlayback()
        #expect(model.playing && model.following)
        model.played(to: 61)  // past the edge: the next page
        #expect(model.scrollX == 61)
        model.scrolled(toOffset: 610.5)  // as the scroll view rounds where it was told to go
        #expect(model.following)
        model.scrolled(toOffset: 550)  // by the operator, the playhead still in view
        #expect(model.following && model.scrollX == 55)
        model.played(to: 70)
        model.scrolled(toOffset: 0)  // the playhead out of view: the view no longer turns back to it
        #expect(!model.following)
        model.played(to: 80)
        #expect(model.scrollX == 0 && model.playhead == 80)
    }

    @Test func aPartIsPlayedAsFarAsItLiesInTheSessionWhateverTracksItIsOver() {
        let part = PartPlayer(part: MarkedPart(startS: 10, endS: 50, tracks: ["signal-TP9"]), within: 0, 100)
        #expect(part.start == 10 && part.end == 50 && part.time == 10)
        let across = PartPlayer(part: MarkedPart(startS: -5, endS: 130), within: 0, 100)
        #expect(across.start == 0 && across.end == 100, "as the program makes its sound")
    }

    @Test func aPartPlayedIsWhereItsPlayerIsAndIsPutOnlyWithinIt() {
        let part = PartPlayer(part: MarkedPart(startS: 40, endS: 50), within: 0, 200)
        defer { part.stop() }
        part.played(to: 2.5)  // seconds into the part
        #expect(part.time == 42.5)
        part.played(to: 10.02)  // the clock of the player, a moment past its end
        #expect(part.time == 50)
        part.seek(to: 45)
        #expect(part.time == 45)
        part.seek(to: 30)
        #expect(part.time == 40)
        part.seek(to: 70)
        #expect(part.time == 50)
        part.seek(to: 45)
        part.ended()
        #expect(!part.playing && part.time == 50, "at its end, so that Play starts it again")
        part.togglePlayback()
        #expect(!part.playing, "nothing loaded to play")
    }

    @Test func theSoundTheProgramMadeOfAPartIsPlayedFromAFileKeptOnlyWhileItIs() async throws {
        let part = PartPlayer(part: MarkedPart(startS: 40, endS: 41), within: 0, 200)
        await part.load { try Self.wav(seconds: 1) }
        #expect(part.problem == nil && part.player.currentItem != nil)
        #expect(FileManager.default.fileExists(atPath: part.file.path))
        part.togglePlayback()
        #expect(part.playing)
        part.stop()
        #expect(!part.playing && part.player.currentItem == nil)
        #expect(!FileManager.default.fileExists(atPath: part.file.path), "no sound is left behind")
    }

    @Test func aPartWhoseSoundTheProgramRefusesSaysWhatItSaid() async {
        let part = PartPlayer(part: MarkedPart(startS: 40, endS: 50, tracks: ["stem-drums"]), within: 0, 200)
        defer { part.stop() }
        await part.load { throw APIError(message: "Drums cannot be heard alone", status: 409) }
        #expect(part.problem == "Drums cannot be heard alone" && part.player.currentItem == nil)
    }

    @Test func aSoundThePlayerCannotPlayIsSaidSo() async {
        let part = PartPlayer(part: MarkedPart(startS: 40, endS: 50), within: 0, 200)
        defer { part.stop() }
        await part.load { Data("not a sound".utf8) }
        #expect(part.problem == PartPlayer.unplayable && part.player.currentItem == nil)
    }

    @Test func aPartPutWhileItsSoundCamePlaysFromThere() async throws {
        let part = PartPlayer(part: MarkedPart(startS: 40, endS: 50), within: 0, 200)
        defer { part.stop() }
        part.seek(to: 45)  // the playhead put before the sound came
        await part.load { try Self.wav(seconds: 10) }
        #expect(part.time == 45)
        let clock = ContinuousClock()
        let until = clock.now + .seconds(5)
        while abs(part.player.currentTime().seconds - 5) > 0.01, clock.now < until {
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(abs(part.player.currentTime().seconds - 5) <= 0.01, "5 s into the part")
    }

    @Test func aPartStoppedBeforeItsSoundCameKeepsNone() async {
        let part = PartPlayer(part: MarkedPart(startS: 40, endS: 50), within: 0, 200)
        let loading = Task {
            await part.load {
                while !Task.isCancelled { await Task.yield() }  // the sound comes all the same
                return try Self.wav(seconds: 1)
            }
        }
        loading.cancel()  // the sheet closed: its task cancelled, and the player stopped
        part.stop()
        await loading.value
        #expect(part.player.currentItem == nil && !FileManager.default.fileExists(atPath: part.file.path))
    }

    /// A WAV file of silence ``seconds`` long, as the program sends one.
    static func wav(seconds: Double) throws -> Data {
        let url = FileManager.default.temporaryDirectory.appending(path: "AdaMus Tests \(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: url) }
        let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 8000, channels: 2))
        let frames = AVAudioFrameCount(seconds * 8000)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
        buffer.frameLength = frames
        do {
            let file = try AVAudioFile(forWriting: url, settings: format.settings)
            try file.write(from: buffer)
        }
        return try Data(contentsOf: url)
    }

    @Test func aPlayheadOutOfViewAtPlayIsNotFollowedEvenOnceItComesIntoView() {
        let model = playable()
        defer { model.stop() }
        model.seek(to: 80)
        model.scrolled(toOffset: 0)  // 0 to 60 s
        model.togglePlayback()
        #expect(model.playing && !model.following)
        model.played(to: 30)
        model.played(to: 61)
        #expect(model.scrollX == 0)
        model.togglePlayback()  // paused, scrolled to see it, and played again: followed
        model.scrolled(toOffset: 300)
        model.togglePlayback()
        #expect(model.playing && model.following)
    }
}

struct PartitioningTests {
    @Test func theFirstThatBelongsInACollectionOfAnySize() {
        for count in 0...9 {
            let times = Array(0..<count)
            for first in 0...count {
                #expect(times.partitioningIndex { $0 >= first } == first, "\(first) of \(count)")
            }
        }
        let later = [1, 3, 5, 7][1...]  // a slice keeps the indices of what it was cut from
        #expect(later.partitioningIndex { $0 >= 5 } == 2)
    }
}

struct InspectorTests {
    @Test func eachButtonShowsItsPageAndHidesItOnceItIsSeenShowingIt() {
        var inspector = TimelineInspector.Shown()
        inspector.click(.comments, isSeen: true)
        #expect(
            inspector == TimelineInspector.Shown(isShown: true, page: .comments)
                && inspector.shows(.comments, isSeen: true))
        inspector.click(.logs, isSeen: true)
        #expect(inspector == TimelineInspector.Shown(isShown: true, page: .logs), "the other page, still shown")
        inspector.click(.logs, isSeen: true)
        #expect(!inspector.isShown && !inspector.shows(.logs, isSeen: true), "hidden")
        inspector.click(.logs, isSeen: true)
        #expect(inspector.isShown, "shown again")
    }

    @Test func aButtonClickedWhereTheInspectorIsNotSeenShowsItsPage() {
        var inspector = TimelineInspector.Shown(isShown: true, page: .comments)
        #expect(!inspector.shows(.comments, isSeen: false), "beside the dashboard it is not seen")
        inspector.click(.comments, isSeen: false)
        #expect(inspector == TimelineInspector.Shown(isShown: true, page: .comments), "shown, not hidden")
    }
}

struct LaneDrawingTests {
    @Test func aDrawingTakesOneStepMoreOnEachSideForTheLineBetweenTheMiddlesToCrossItsEdges() {
        let steps = (0..<10).map { CurveStep(startS: Double($0), endS: Double($0 + 1), value: 0.5, colour: nil) }
        let curve = CurveTrack(
            id: "c", title: "Chance", caption: nil, steps: steps, reference: nil, above: nil, below: nil, bands: [],
            stepped: false)
        #expect(LaneDrawing.steps(of: curve.steps, from: 4.2, to: 6.8).map(\.startS) == [3, 4, 5, 6, 7])
        // none before the first, none after the last
        #expect(LaneDrawing.steps(of: curve.steps, from: 0, to: 1.5).map(\.startS) == [0, 1, 2])
        #expect(LaneDrawing.steps(of: curve.steps, from: 9.5, to: 12).map(\.startS) == [8, 9])
    }

    @Test func theLineBreaksWhereAStepHasNoValueAndItsAreaReachesTheReference() {
        let drawing = LaneDrawing(
            scale: TimeScale(leading: 0, pointsPerSecond: 10), from: 0, to: 4, pyramids: TrackPyramids())
        let steps = [0.75, nil, 0.25, 0.75].enumerated().map {
            CurveStep(startS: Double($0.offset), endS: Double($0.offset + 1), value: $0.element, colour: nil)
        }
        let plot = CGRect(x: 0, y: 0, width: 40, height: 100)
        let parts = drawing.parts(of: steps[...], stepped: false, in: plot)  // through the middles
        #expect(parts == [[CGPoint(x: 5, y: 25)], [CGPoint(x: 25, y: 75), CGPoint(x: 35, y: 25)]])
        let held = drawing.parts(of: steps[...], stepped: true, in: plot)
        #expect(held.first == [CGPoint(x: 0, y: 25), CGPoint(x: 10, y: 25)])
        let area = LaneDrawing.area(of: held, to: 50)
        #expect(area.contains(CGPoint(x: 5, y: 40)))  // between the line and the reference
        #expect(!area.contains(CGPoint(x: 5, y: 20)) && !area.contains(CGPoint(x: 5, y: 60)))  // beyond either
        #expect(!area.contains(CGPoint(x: 15, y: 40)))  // no value: no area
        #expect(area.contains(CGPoint(x: 25, y: 60)))  // under the reference too
    }

    @Test func aSoundInClipsIsDrawnOnlyWhereItPlayedAndInView() {
        let drawing = LaneDrawing(
            scale: TimeScale(leading: 0, pointsPerSecond: 10), from: 0, to: 4, pyramids: TrackPyramids())
        let lane = CGRect(x: 0, y: 100, width: 40, height: 60)
        let clips = [
            Clip(startS: 0.5, endS: 1.5, title: nil), Clip(startS: 2.5, endS: 3.5, title: nil),
            Clip(startS: 6, endS: 7, title: nil),
        ]
        let regions = drawing.regions(of: clips, in: lane)
        #expect(regions.contains(CGPoint(x: 10, y: 130)) && regions.contains(CGPoint(x: 30, y: 130)))  // in each
        #expect(!regions.contains(CGPoint(x: 20, y: 130)))  // between them: nothing
        #expect(!regions.contains(CGPoint(x: 10, y: 100.5)))  // a little within its lane
        #expect(regions.boundingRect.maxX <= 35)  // the clip out of view is not drawn
    }

    @Test func theEnvelopeOfAClipIsUnderTheStripOfItsTitleWithinTheClip() {
        let lane = CGRect(x: 0, y: 100, width: 40, height: 61)  // 60 above the hairline
        let titled = ClipTrack(
            id: "s", title: "Bass", caption: nil, startS: 0, rateHz: 1, buckets: 7,
            clips: [Clip(startS: 0.5, endS: 1.5, title: "0:10.00–0:11.00"), Clip(startS: 1.5, endS: 2, title: nil)])
        let envelope = LaneDrawing.underTitles(of: titled, in: lane)
        #expect(envelope.minY == 100 + Metrics.clipInset + Metrics.strip, "under the strip")
        #expect(envelope.maxY == 158, "within the clips")
        let untitled = ClipTrack(
            id: "s", title: "Bass", caption: nil, startS: 0, rateHz: 1, buckets: 7, clips: [titled.clips[1]])
        #expect(LaneDrawing.underTitles(of: untitled, in: lane) == lane, "none named: the whole lane")
    }

    @Test func howFarTheSoundWasSteeredRisesFromTheBottomOfItsLaneAsHighAsEachValue() {
        let drawing = LaneDrawing(
            scale: TimeScale(leading: 0, pointsPerSecond: 10), from: 0, to: 4, pyramids: TrackPyramids())
        let lane = CGRect(x: 0, y: 100, width: 40, height: 81)  // 80 above the hairline
        let steps: [CurveStep] = [
            CurveStep(startS: 0, endS: 1, value: 0.25, colour: nil),
            CurveStep(startS: 1, endS: 2, value: nil, colour: nil),
            CurveStep(startS: 2, endS: 4, value: 1, colour: nil),
        ]
        let area = drawing.level(steps[...], in: lane)
        #expect(area.contains(CGPoint(x: 5, y: 175)) && !area.contains(CGPoint(x: 5, y: 155)))  // a quarter: 20 of 80
        #expect(!area.contains(CGPoint(x: 15, y: 175)))  // none: nothing
        #expect(area.contains(CGPoint(x: 35, y: 101)))  // the whole: up to the top
    }
}

@MainActor
struct TimelineSamplesTests {
    @Test func samplesThatDoNotFitTheirTrackSayWhichTrack() async {
        let signal = SignalTrack(id: "eeg", title: "AF7", caption: nil, scale: 1, rateHz: 1, samples: 3, layers: 1)
        let timeline = Timeline(
            startS: 0, endS: 3, groups: [TrackGroup(title: "EEG", colour: .teal, tracks: [.signal(signal)])],
            legend: [],
            consoles: [])
        let model = TimelineModel(timeline: timeline) { _ in URL(string: "http://sound.stub")! }
        await #expect(throws: TimelineModel.UnfitSamples(track: "AF7")) { try await model.load { _ in [1, 2] } }
    }
}

@MainActor
struct ClipTitleTests {
    /// A title as wide as these tests need: a long clip's, at 100 points a second.
    private static let title = "0:10.00–0:11.00"
    private static let scale = TimeScale(leading: 0, pointsPerSecond: 100)
    private static let rows = TimelineRow.rows(
        of: [
            TrackGroup(
                title: "Stems", colour: .teal,
                tracks: [
                    .clips(
                        ClipTrack(
                            id: "bass", title: "Bass", caption: nil, startS: 0, rateHz: 1, buckets: 12,
                            clips: [
                                Clip(startS: 0.5, endS: 2.5, title: title),
                                Clip(startS: 2.5, endS: 2.8, title: "0:30.00–0:30.30"),
                                Clip(startS: 2.8, endS: 3, title: nil),
                                Clip(startS: 3, endS: 12, title: "1:00.00–1:09.00"),
                            ]))
                ])
        ], folded: [])

    @Test func theTitleOfAClipInViewIsInAStripAlongTheTopOfWhatIsSeenOfIt() throws {
        let titles = ClipTitle.placed(in: Self.rows, scale: Self.scale, from: 0, width: 400)
        #expect(titles.map(\.text) == [Self.title, "0:30.00–0:30.30", "1:00.00–1:09.00"], "untitled: none")
        let first = try #require(titles.first)
        let row = Self.rows[1]
        #expect(
            first.clip
                == CGRect(
                    x: 50, y: row.top + Metrics.clipInset, width: 200,
                    height: row.height - Metrics.hairline - 2 * Metrics.clipInset))
        #expect(first.strip == CGRect(x: 50, y: first.clip.minY, width: 200, height: Metrics.strip))
        #expect(first.colour == .teal && first.track == "Bass", "in the colour of its track, read by its title")
        #expect(titles.last?.clip.maxX == 400, "only what is seen of it")
        #expect(ClipTitle.placed(in: Self.rows, scale: Self.scale, from: 1300, width: 400).isEmpty, "out of view: none")
    }

    @Test func onlyTheClipsInViewAreNamedHoweverManyTheTrackHas() {
        let clips = (0..<1000).map { Clip(startS: Double($0), endS: Double($0) + 0.5, title: "\($0)") }
        let track = ClipTrack(
            id: "bass", title: "Bass", caption: nil, startS: 0, rateHz: 1, buckets: 1000, clips: clips)
        let rows = TimelineRow.rows(
            of: [TrackGroup(title: "Stems", colour: .teal, tracks: [.clips(track)])], folded: [])
        for left in [-100.0, 0, 120, 49_950, 99_960, 100_100] {
            let named = ClipTitle.placed(in: rows, scale: Self.scale, from: left, width: 400).map(\.text)
            let seen = clips.filter { $0.endS * 100 > left && $0.startS * 100 < left + 400 }.compactMap(\.title)
            #expect(named == seen, "from \(left)")
        }
    }

    @Test func aTitleStaysAtTheLeftOfTheViewWhileItsClipGoesOnPastIt() throws {
        let scrolled = ClipTitle.placed(in: Self.rows, scale: Self.scale, from: 600, width: 400)
        let long = try #require(scrolled.first { $0.text == "1:00.00–1:09.00" })
        #expect(long.clip.minX == 600 && long.fits, "at the left edge of the view, seen")
        #expect(scrolled.count == 1, "the clips gone out of view are not named")
    }

    @Test func aTitleThatDoesNotFitInWhatIsSeenOfItsClipIsLeftToTheTooltip() throws {
        let width = ClipTitle.width(of: Self.title) + 2 * Metrics.bandTitleInset
        #expect(width < 200, "a long clip has room for its title")
        let titles = ClipTitle.placed(in: Self.rows, scale: Self.scale, from: 0, width: 400)
        #expect(titles.map(\.fits) == [true, false, true], "30 points are too few")
        let edge = ClipTitle.placed(in: Self.rows, scale: Self.scale, from: 250 - (width - 1), width: 400)
        #expect(edge.first?.text == Self.title && edge.first?.fits == false, "a clip mostly out of view")
    }

    @Test(arguments: [ColorSchemeContrast.standard, .increased])
    func aTitleInTheColourOfItsClipReadsAsWellAsSmallTextMustInLightAndDark(contrast: ColorSchemeContrast) {
        for colour in Colour.allCases {
            for scheme in [ColorScheme.light, .dark] {
                var environment = EnvironmentValues()
                environment.colorScheme = scheme
                environment._colorSchemeContrast = contrast  // as Increase Contrast sets it
                let text = colour.titleColor.resolve(in: environment)
                let clip = colour.color.resolve(in: environment)
                let window = Color(nsColor: .windowBackgroundColor).resolve(in: environment)
                let under = [  // the clip's colour over the window, as its strip is drawn
                    window.red, window.green, window.blue,
                ].enumerated().map { index, behind in
                    let over = [clip.red, clip.green, clip.blue][index]
                    return Double(behind) * (1 - Palette.clip) + Double(over) * Palette.clip
                }
                #expect(text.opacity == 1)
                let ratio = Self.contrast([Double(text.red), Double(text.green), Double(text.blue)], under)
                #expect(ratio >= 7, "\(colour) on \(scheme), \(contrast) contrast: \(ratio)")
            }
        }
    }

    /// The contrast ratio of two colours of sRGB, as WCAG defines it, which the HIG goes by.
    private static func contrast(_ one: [Double], _ other: [Double]) -> Double {
        func linear(_ value: Double) -> Double {
            value <= 0.04045 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4)
        }
        func luminance(_ rgb: [Double]) -> Double {
            0.2126 * linear(rgb[0]) + 0.7152 * linear(rgb[1]) + 0.0722 * linear(rgb[2])
        }
        let (a, b) = (luminance(one), luminance(other))
        return (max(a, b) + 0.05) / (min(a, b) + 0.05)
    }
}
