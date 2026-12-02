// A song being added from a recording, in the sheet over the song library where it is then named
// (SongEditor), laid out as the editor is, so that one gives way to the other in place: the
// recording; what the program is doing with it, said as it says it (HIG "Progress indicators":
// accurately, and succinctly); a bar that fills as it goes, moving without measure until the
// program can tell how much is done; how much is, and about how long the rest takes, as macOS
// says it as it copies; and Cancel, which closes the sheet, the adding then stopped
// (LibraryView), as nothing of it is kept.
import SwiftUI

struct SongAdding: View {
    let adding: LibraryModel.AddingSong
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        Form {
            Section {
                ProgressView(value: adding.how.done) {
                    Text(adding.how.step)
                } currentValueLabel: {
                    Text(Self.howFar(done: adding.how.done, secondsLeft: adding.how.secondsLeft)).monospacedDigit()
                }
                .progressViewStyle(.linear)
                .padding(.vertical, Metrics.Spacing.tight)
            } header: {
                Text("Adding “\(adding.file)”").lineLimit(1).truncationMode(.middle)
            }
        }
        .formStyle(.grouped)
        .toolbar {
            ToolbarItem(placement: .cancellationAction) {
                Button("Cancel", role: .cancel) { dismiss() }
            }
        }
        .frame(width: Metrics.songSheet)
    }

    /// How much is done and about how long the rest takes, once the program can tell them; the
    /// numbers as ``locale`` writes them.
    static func howFar(done: Double?, secondsLeft: Double?, locale: Locale = .current) -> String {
        guard let done, let secondsLeft else { return "Estimating time remaining…" }
        let percent = done.formatted(.percent.precision(.fractionLength(0)).locale(locale))
        guard secondsLeft.rounded() > 0 else { return "\(percent) — Almost done" }  // as whole seconds say it
        let time = Duration.seconds(secondsLeft).formatted(
            .units(allowed: [.hours, .minutes, .seconds], width: .wide, maximumUnitCount: 1).locale(locale))
        return "\(percent) — About \(time) remaining"
    }
}
