// The sound of a part marked, as the program makes it: what the tracks marked sound like and
// nothing else, silence where none of them sounds (server.part_sound); played apart from the
// timeline, to its end, and from its start again once there; where it is, in seconds of the
// session, for its controls and for the playhead across the part's tracks, which also put it.
import AVFoundation
import Observation

@MainActor @Observable
final class PartPlayer {
    let player = AVPlayer()
    /// The seconds of the session where the sound played begins and ends.
    let start: Double
    let end: Double
    /// Where it is, in seconds of the session.
    private(set) var time: Double
    private(set) var playing = false
    /// Why it cannot be played, once it is known that it cannot.
    private(set) var problem: String?
    /// Where the sound is kept while it is played: a player plays a file.
    let file = FileManager.default.temporaryDirectory.appending(path: "AdaMus Part \(UUID().uuidString).wav")
    private var timeObserver: Any?
    private var endObserver: (any NSObjectProtocol)?

    static let look = CMTime(value: 1, timescale: 60)
    static let unplayable = "The sound of this part cannot be played."

    /// The part ``part`` as far as it lies in a session from ``first`` to ``last`` (seconds), as
    /// the program makes its sound.
    init(part: MarkedPart, within first: Double, _ last: Double) {
        start = max(part.startS, first)
        end = min(part.endS, last)
        time = start
    }

    /// The sound of the part, as ``sound`` reads it, given to the player, where the part was put
    /// meanwhile; a sound the player cannot play is said so.
    func load(_ sound: () async throws -> Data) async {
        do {
            let read = try await sound()
            try Task.checkCancellation()  // stopped meanwhile: nothing to keep
            try read.write(to: file)
            let asset = AVURLAsset(url: file)
            guard try await asset.load(.isPlayable) else {
                problem = Self.unplayable
                return
            }
            try Task.checkCancellation()
            let item = AVPlayerItem(asset: asset)
            player.replaceCurrentItem(with: item)
            seek(to: time)
            endObserver = NotificationCenter.default.addObserver(
                forName: AVPlayerItem.didPlayToEndTimeNotification, object: item, queue: .main
            ) { [weak self] _ in
                MainActor.assumeIsolated { self?.ended() }
            }
            timeObserver = player.addPeriodicTimeObserver(forInterval: Self.look, queue: .main) { [weak self] at in
                guard at.isNumeric else { return }
                MainActor.assumeIsolated { self?.played(to: at.seconds) }
            }
        } catch {
            problem = error.localizedDescription
        }
    }

    /// Play it, from its start once it has played to its end; playing, pause it.
    func togglePlayback() {
        guard player.currentItem != nil else { return }
        if playing {
            player.pause()
        } else {
            if time >= end { seek(to: start) }
            player.play()
        }
        playing.toggle()
    }

    /// It has played to its end, and stays there.
    func ended() {
        playing = false
        time = end
    }

    /// Put it at ``time`` of the session, within the part.
    func seek(to time: Double) {
        self.time = min(max(start, time), end)
        player.seek(to: Self.seconds(self.time - start), toleranceBefore: .zero, toleranceAfter: .zero)
    }

    /// It no longer plays, nor tells where it is, nor keeps its sound.
    func stop() {
        player.pause()
        player.replaceCurrentItem(with: nil)
        playing = false
        if let timeObserver { player.removeTimeObserver(timeObserver) }
        if let endObserver { NotificationCenter.default.removeObserver(endObserver) }
        timeObserver = nil
        endObserver = nil
        try? FileManager.default.removeItem(at: file)  // none, if it was never read
    }

    /// The player is at ``seconds`` into the part.
    func played(to seconds: Double) {
        time = min(start + seconds, end)
    }

    private static func seconds(_ seconds: Double) -> CMTime {
        CMTime(seconds: seconds, preferredTimescale: 1000)
    }
}
