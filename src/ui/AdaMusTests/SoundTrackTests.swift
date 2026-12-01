// What the sound track of a song or of a session is drawn from: how loud it is along it.
import Testing

struct SoundTrackTests {
    @Test func howLoudASoundIsBetweenTwoSlicesIsAsFarFromEachAsItLies() {
        let ramp = [0, 1, 0.5, 0.5]
        #expect(level(at: 0.125, in: ramp) == 0)  // the middle of the first slice
        #expect(level(at: 0.25, in: ramp) == 0.5)  // halfway to the second
        #expect(level(at: 0.5, in: ramp) == 0.75)
        #expect(level(at: 0, in: ramp) == 0 && level(at: 1, in: ramp) == 0.5)  // the ends: their slices
    }

    @Test func whereASoundIsNotHeardItHasNoLevelAndNextToItAsLoudAsItIs() {
        let gap: [Double?] = [0.5, nil, nil, 1]
        #expect(level(at: 0.375, in: gap) == nil && level(at: 0.5, in: gap) == nil)  // in it
        #expect(level(at: 0.2, in: gap) == 0.5)  // nearer the slice heard
        #expect(level(at: 0.875, in: gap) == 1)
    }
}
