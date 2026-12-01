// A sound played from where it is put on the output the system plays on, and paused or stopped;
// where it is, and back at its start once it has played to its end. The library plays the song it
// shows so, wherever it is shown, as its stems, each heard unless it is muted: one player of the
// sounds of all its stems, mixed by their volumes; the overview plays the song of a session as it
// is heard. One sound at a time: what shows another sound shows it at its start, not playing.
import AVFoundation
import Observation

/// A sound to play: a song as it is heard, or as its stems played together when it has them.
struct Sound: Hashable {
    let url: URL
    /// The sound of each of its stems, in their order; none to play it as it is heard.
    let stems: [URL]
}

@MainActor @Observable
final class SoundPlayer {
    private(set) var playing = false
    /// Seconds into the sound where it was put, paused, or played to its end.
    private var put = 0.0
    private var player: AVPlayer?
    /// The sound loaded: the one that plays, is paused or was put somewhere.
    private var sound: Sound?
    /// The seeks asked for, and the last that has landed: until it has, the player still tells
    /// where it was before.
    private var seeks = 0
    private var landed = 0
    private var ended: (any NSObjectProtocol)?
    private var failed: NSKeyValueObservation?
    private var stemTracks: [AVCompositionTrack] = []
    /// The stems muted, by their place among them, and the sound they are of.
    private var mutedStems: Set<Int> = []
    private var mutedSound: Sound?

    /// Seconds into the sound, now: what the player tells, as it plays, which only what shows
    /// it as it plays asks for (a TimelineView); where it was put, paused or ended otherwise, and
    /// while its stems are still being read.
    var time: Double {
        guard playing, landed == seeks, let player, player.currentItem != nil else { return put }
        return player.currentTime().seconds
    }

    /// Whether the sound at ``sound`` plays now.
    func plays(_ sound: Sound) -> Bool {
        playing && sound == self.sound
    }

    /// Seconds into the sound at ``sound``: where it is, if it is the one loaded; its start if not.
    func time(of sound: Sound) -> Double {
        sound == self.sound ? time : 0
    }

    /// The stems of ``sound`` that are muted, by their place among them.
    func muted(in sound: Sound) -> Set<Int> {
        sound == mutedSound ? mutedStems : []
    }

    /// Mute the stem ``stem`` of the sound at ``sound``, or let it be heard again: at once, as it
    /// plays; the stems of another sound are all heard again.
    func mute(_ stem: Int, in sound: Sound, _ muting: Bool) {
        if sound != mutedSound { (mutedStems, mutedSound) = ([], sound) }
        if muting { mutedStems.insert(stem) } else { mutedStems.remove(stem) }
        if sound == self.sound { player?.currentItem?.audioMix = mix() }
    }

    /// Play the sound at ``sound`` on from where it is put: where it was paused or a seek put it,
    /// at its beginning once it was stopped or played to its end, or another was loaded.
    func play(_ sound: Sound) {
        if sound != self.sound { load(sound) }
        player?.play()
        playing = true
    }

    func pause() {
        player?.pause()
        put = time
        playing = false
    }

    /// Pause the sound at ``sound`` if it plays; play it if not, as its play button does.
    func toggle(_ sound: Sound) {
        if plays(sound) { pause() } else { play(sound) }
    }

    /// Put the sound at ``sound`` at ``seconds``, playing or not; another sound loaded stops.
    func seek(to seconds: Double, in sound: Sound) {
        if sound != self.sound { load(sound) }
        put = max(0, seconds)
        seeks += 1
        let seek = seeks
        guard let player, player.currentItem != nil else {  // its stems are still being read
            landed = seeks
            return
        }
        player.seek(
            to: CMTime(seconds: put, preferredTimescale: 1000), toleranceBefore: .zero, toleranceAfter: .zero
        ) { [weak self] _ in
            Task { @MainActor in self?.landed = max(self?.landed ?? 0, seek) }
        }
    }

    /// Stop and forget the sound: played again, it starts at its beginning.
    func stop() {
        player?.pause()
        if let ended { NotificationCenter.default.removeObserver(ended) }
        ended = nil
        failed = nil
        player = nil
        sound = nil
        playing = false
        put = 0
        landed = seeks
        stemTracks = []
    }

    private func load(_ sound: Sound) {
        stop()
        self.sound = sound
        if sound.stems.isEmpty {
            let item = AVPlayerItem(url: sound.url)
            let player = AVPlayer(playerItem: item)
            self.player = player
            watch(item, of: sound, in: player)
        } else {
            let player = AVPlayer()
            self.player = player
            Task { await loadStems(of: sound, into: player) }
        }
    }

    /// The stems of ``sound`` played together, each at its volume; then it plays on as it was
    /// asked meanwhile.
    private func loadStems(of sound: Sound, into player: AVPlayer) async {
        do {
            // the files are kept until their tracks are in the song: a track of a file gone is
            // not put in
            let files = sound.stems.map { AVURLAsset(url: $0) }
            var stems: [AVAssetTrack] = []
            var length = CMTime.positiveInfinity
            for file in files {  // as long as the shortest, which has all of its own to give
                guard let track = try await file.loadTracks(withMediaType: .audio).first
                else { throw AVError(.unknown) }
                stems.append(track)
                length = min(length, try await track.load(.timeRange).duration)
            }
            let song = AVMutableComposition()
            var kept: [AVCompositionTrack] = []
            for track in stems {
                guard
                    let stem = song.addMutableTrack(
                        withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)
                else { throw AVError(.unknown) }  // each stem in its place, or none
                try stem.insertTimeRange(CMTimeRange(start: .zero, duration: length), of: track, at: .zero)
                kept.append(stem)
            }
            withExtendedLifetime(files) {}
            guard self.player === player else { return }  // a newer sound
            stemTracks = kept
            let item = AVPlayerItem(asset: song)
            item.audioMix = mix()
            player.replaceCurrentItem(with: item)
            watch(item, of: sound, in: player)
            seek(to: put, in: sound)
            if playing { player.play() }
        } catch {
            if self.player === player { stop() }
        }
    }

    /// Back at its start once ``item`` has played to its end; stopped when it cannot be played.
    private func watch(_ item: AVPlayerItem, of sound: Sound, in player: AVPlayer) {
        ended = NotificationCenter.default.addObserver(
            forName: AVPlayerItem.didPlayToEndTimeNotification, object: item, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.pause()
                self?.seek(to: 0, in: sound)
            }
        }
        failed = item.observe(\.status) { [weak self, weak player] item, _ in
            guard item.status == .failed else { return }
            Task { @MainActor in
                if let self, self.player === player { self.stop() }  // not a newer sound
            }
        }
    }

    /// The volume of each stem: none for those muted.
    private func mix() -> AVAudioMix? {
        guard let sound, !sound.stems.isEmpty else { return nil }
        let mix = AVMutableAudioMix()
        mix.inputParameters = stemTracks.enumerated().map { index, track in
            let volume = AVMutableAudioMixInputParameters(track: track)
            volume.setVolume(muted(in: sound).contains(index) ? 0 : 1, at: .zero)
            return volume
        }
        return mix
    }
}
