// A song changed, in a sheet over the song library, as a new session is made in one (HIG
// "Sheets"): what it is (its cover, chosen from a picture, its title and its artist) in a
// grouped form. A song added comes here first, and goes into the library with Add to Library;
// a song of the library takes its changes with Done; either once it has a title. Cancel leaves
// it as it was.
import SwiftUI
import UniformTypeIdentifiers

struct SongEditor: View {
    let draft: LibraryModel.Draft
    let library: LibraryModel
    @State private var title: String
    @State private var artist: String
    /// The picture chosen for its cover, if one was.
    @State private var picture: URL?
    @State private var choosingPicture = false
    @State private var keeping = false
    /// What went wrong with something asked for, to be said in an alert.
    @State private var problem: String?
    @Environment(\.dismiss) private var dismiss

    init(draft: LibraryModel.Draft, library: LibraryModel) {
        self.draft = draft
        self.library = library
        _title = State(initialValue: draft.song.title)
        _artist = State(initialValue: draft.song.artist ?? "")
    }

    var body: some View {
        let cover = library.api.draftCover(draft.song)
        Form {
            Section {
                HStack(spacing: Metrics.Spacing.regular) {  // its label by its middle, as a picture is tall
                    Text("Cover")
                    Spacer()
                    Cover(picture: picture ?? cover, side: Metrics.Sound.thumbnail)
                    Button("Choose…") { choosingPicture = true }
                }
                TextField("Title", text: $title, prompt: Text("Required"))
                    .accessibilityLabel("Title")  // the form shows its title beside it, unread
                TextField("Artist", text: $artist, prompt: Text(unknownArtist))
                    .accessibilityLabel("Artist")
            }
        }
        .formStyle(.grouped)
        .navigationTitle(draft.of == nil ? "New Song" : "Edit Song")
        .toolbar {
            ToolbarItem(placement: .cancellationAction) {
                Button("Cancel", role: .cancel) { dismiss() }
            }
            ToolbarItem(placement: .confirmationAction) {
                Button(draft.of == nil ? "Add to Library" : "Done", action: keep)
                    .disabled(!canKeep)
            }
        }
        .fileImporter(isPresented: $choosingPicture, allowedContentTypes: [.jpeg, .png]) {
            if case .success(let url) = $0 { picture = url }
        }
        .alert(
            "The Request Could Not Be Done",
            isPresented: Binding(get: { problem != nil }, set: { if !$0 { problem = nil } })
        ) {
            Button("OK") {}
        } message: {
            Text(problem ?? "")
        }
        .frame(width: Metrics.songEditor)
    }

    /// It has a title, and is not being kept already.
    private var canKeep: Bool {
        !title.trimmingCharacters(in: .whitespaces).isEmpty && !keeping
    }

    private func keep() {
        keeping = true
        Task {
            do {
                try await library.keep(title: title, artist: artist, picture: picture)
            } catch {
                problem = error.localizedDescription
            }
            keeping = false
        }
    }
}
