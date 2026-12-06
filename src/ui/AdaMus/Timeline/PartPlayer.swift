// The sound of a part marked, played apart from the timeline: only where the part and the sound
// overlap, cut out of the sound as a sound of its own, played to its end, and from its start
// again once there; where it is, in seconds of the session, for its controls and for the
// playhead across the part's tracks, which also put it.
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
    private let url: URL
    private let soundStart: Double
    private var timeObserver: Any?
    private var endObserver: (any NSObjectProtocol)?

    static let look = CMTime(value: 1, timescale: 60)

    /// The sound of ``part``, if it is over the sound ``audio`` at ``url`` (over every track, or
    /// over its track) and they overlap.
    init?(part: MarkedPart, audio: AudioTrack?, url: URL?) {
        guard let audio, let url, part.tracks?.contains(audio.id) ?? true else { return nil }
        start = max(part.startS, audio.startS)
        end = min(part.endS, audio.startS + audio.durationS)
        guard end > start else { return nil }
        self.url = url
        soundStart = audio.startS
        time = start
    }

    /// Cut the part out of the sound and give it to the player.
    func load() async {
        do {
            let source = AVURLAsset(url: url)
            guard let track = try await source.loadTracks(withMediaType: .audio).first else {
                throw CannotPlay()
            }
            let part = AVMutableComposition()
            let cut = CMTimeRange(start: Self.seconds(start - soundStart), end: Self.seconds(end - soundStart))
            try part.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)?
                .insertTimeRange(cut, of: track, at: .zero)
            let item = AVPlayerItem(asset: part)
            player.replaceCurrentItem(with: item)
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

    /// It no longer plays, nor tells where it is.
    func stop() {
        player.pause()
        playing = false
        if let timeObserver { player.removeTimeObserver(timeObserver) }
        if let endObserver { NotificationCenter.default.removeObserver(endObserver) }
        timeObserver = nil
        endObserver = nil
    }

    /// The player is at ``seconds`` into the part.
    func played(to seconds: Double) {
        time = min(start + seconds, end)
    }

    private static func seconds(_ seconds: Double) -> CMTime {
        CMTime(seconds: seconds, preferredTimescale: 1000)
    }

    struct CannotPlay: LocalizedError {
        var errorDescription: String? { "The sound of the part could not be read." }
    }
}
