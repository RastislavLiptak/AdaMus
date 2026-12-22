// A part of a session, marked on its timeline with a drag (Shift: over every track; Option: over
// the tracks it crosses): first its sound, what the tracks marked sound like and nothing else
// (PartPlayer), played apart from the timeline, only the part, by the system's controls on a row of
// the form (a play button and a slider across it), which stops the timeline's playing; then its
// tracks, by their titles, drawn in detail below once the disclosure button beside them shows them
// (HIG "Disclosure controls": details until they are relevant; the button near what it shows); then
// where it lies, and its reference: where its data lies in the files of the session, copied as one
// JSON document to be read elsewhere (by Claude, say), not shown, as it is not for reading here;
// and a comment written on it, at once: its field has the focus, and Return begins a new line in
// it. It is added by its button, as a reply is in the comments. The sheet is as high as what it
// shows, and the system resizes it.
import SwiftUI

struct MarkedPartSheet: View {
    let part: MarkedPart
    let session: String
    let timeline: TimelineModel
    /// Where the data of the part lies, as the program writes it.
    let read: () async throws -> String
    /// What the part sounds like, as the program makes it.
    let sound: () async throws -> Data
    /// Adds a comment on the part; throws why it could not be.
    let comment: (String) async throws -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var draft = ""
    @State private var problem: String?
    @State private var isAdding = false
    @State private var showsTracks = false
    @State private var player: PartPlayer?
    @FocusState private var isWriting: Bool

    var body: some View {
        Form {
            Section {
                if let player {
                    if let problem = player.problem {
                        Label(problem, systemImage: "speaker.slash")
                            .foregroundStyle(.secondary)
                    } else {
                        PartTransport(player: player)
                    }
                }
                LabeledContent("Tracks") {
                    HStack {
                        Text(timeline.titles(of: part.tracks))
                        DisclosureButton(isExpanded: $showsTracks, title: "Show Tracks")
                    }
                }
                if showsTracks {
                    MarkedPartTracks(
                        part: part,
                        groups: MarkedPartTracks.groups(of: timeline.timeline.groups, under: part.tracks),
                        pyramids: timeline.pyramids, player: player)
                }
            }
            Section {
                LabeledContent("Session", value: session)
                LabeledContent("Part", value: part.span)
                LabeledContent("Reference") {
                    CopyButton(read: read, problem: $problem)
                }
            }
            Section("Comment") {
                CommentEditor(title: "Comment", prompt: "Write a comment", text: $draft)
                    .focused($isWriting)
            }
            if let problem {
                Label(problem, systemImage: "xmark.octagon").foregroundStyle(.red)
            }
        }
        .formStyle(.grouped)
        .scrollDisabled(true)
        .fixedSize(horizontal: false, vertical: true)
        .frame(width: Metrics.markedPartSheet)
        .navigationTitle("Part of the Session")
        .onAppear { isWriting = true }
        .task {
            timeline.pause()  // one sound at a time: the part's
            let player = PartPlayer(part: part, within: timeline.timeline.startS, timeline.timeline.endS)
            self.player = player
            await player.load(sound)
        }
        .onDisappear { player?.stop() }
        .toolbar {
            ToolbarItem(placement: .cancellationAction) {
                Button("Cancel") { dismiss() }
            }
            ToolbarItem(placement: .confirmationAction) {
                Button("Add Comment", action: add).disabled(text.isEmpty || isAdding)
            }
        }
    }

    private var text: String { draft.trimmingCharacters(in: .whitespacesAndNewlines) }

    private func add() {
        guard !text.isEmpty, !isAdding else { return }
        problem = nil
        isAdding = true
        Task {
            do {
                try await comment(text)
                dismiss()
            } catch {
                problem = error.localizedDescription
            }
            isAdding = false
        }
    }
}

/// Play and pause of the sound of a part, and a slider across it, which shows where it is and
/// puts it anywhere in the part, between how far it has played and how long it is: the system's
/// own controls, on the row of the form as they are.
struct PartTransport: View {
    let player: PartPlayer

    var body: some View {
        HStack {
            Button(player.playing ? "Pause" : "Play", systemImage: player.playing ? "pause.fill" : "play.fill") {
                player.togglePlayback()
            }
            .labelStyle(.iconOnly)
            .buttonStyle(.borderless)
            .help(player.playing ? "Pause" : "Play")
            let elapsed = ValueFormatting.clock(player.time - player.start)
            Text(elapsed)
                .monospacedDigit()
                .foregroundStyle(.secondary)
                .accessibilityLabel("Elapsed Time")
                .accessibilityValue(elapsed)
            Slider(value: Binding(get: { player.time }, set: { player.seek(to: $0) }), in: player.start...player.end)
                .labelsHidden()
                .accessibilityLabel("Position")
            let duration = ValueFormatting.clock(player.end - player.start)
            Text(duration)
                .monospacedDigit()
                .foregroundStyle(.secondary)
                .accessibilityLabel("Duration")
                .accessibilityValue(duration)
        }
    }
}

/// The system's disclosure button (HIG "Disclosure controls"): down while what it shows is
/// hidden, up while it is shown, a whole button to click.
struct DisclosureButton: NSViewRepresentable {
    @Binding var isExpanded: Bool
    /// What it does, said to accessibility.
    let title: String

    func makeNSView(context: Context) -> NSButton {
        let button = NSButton(title: "", target: context.coordinator, action: #selector(Coordinator.clicked(_:)))
        button.bezelStyle = .pushDisclosure
        button.setButtonType(.pushOnPushOff)
        button.setAccessibilityLabel(title)
        return button
    }

    func updateNSView(_ button: NSButton, context: Context) {
        context.coordinator.isExpanded = $isExpanded
        button.state = isExpanded ? .on : .off
    }

    func makeCoordinator() -> Coordinator { Coordinator(isExpanded: $isExpanded) }

    @MainActor
    final class Coordinator: NSObject {
        var isExpanded: Binding<Bool>

        init(isExpanded: Binding<Bool>) { self.isExpanded = isExpanded }

        @objc func clicked(_ button: NSButton) {
            isExpanded.wrappedValue = button.state == .on
        }
    }
}
