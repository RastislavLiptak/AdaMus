// A part of a session, marked on its timeline with a drag (Shift: over every track; Option: over
// the tracks it crosses): where it lies and over what, where its data lies in the files of the
// session, copied as one JSON document to be read elsewhere (by Claude, say), not shown, as it is
// not for reading here; and a comment written on it, at once: its field has the focus. It is
// added by its button or Return, as a reply is in the comments.
import AppKit
import SwiftUI

struct MarkedPartSheet: View {
    let part: MarkedPart
    let session: String
    /// The tracks marked, by their titles.
    let tracks: String
    /// Where the data of the part lies, as the program writes it.
    let read: () async throws -> String
    /// Adds a comment on the part; throws why it could not be.
    let comment: (String) async throws -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var draft = ""
    @State private var problem: String?
    @State private var isAdding = false
    @State private var isCopied = false
    @FocusState private var isWriting: Bool

    var body: some View {
        Form {
            Section {
                LabeledContent("Session", value: session)
                LabeledContent("Part", value: part.span)
                LabeledContent("Tracks", value: tracks)
                LabeledContent("Data Location") {
                    Button(isCopied ? "Copied" : "Copy", systemImage: isCopied ? "checkmark" : "doc.on.doc") { copy() }
                }
            }
            Section("Comment") {
                TextField("Comment", text: $draft, prompt: Text("Write a comment"), axis: .vertical)
                    .lineLimit(Metrics.commentLines)
                    .labelsHidden()
                    .focused($isWriting)
                    .onSubmit(add)
            }
            if let problem {
                Label(problem, systemImage: "xmark.octagon").foregroundStyle(.red)
            }
        }
        .formStyle(.grouped)
        .frame(width: Metrics.markedPartSheet.width, height: Metrics.markedPartSheet.height)
        .navigationTitle("Part of the Session")
        .onAppear { isWriting = true }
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

    /// Where the data lies, into the clipboard of the computer, as the program writes it then.
    private func copy() {
        problem = nil
        isCopied = false
        Task {
            do {
                let written = try await read()
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(written, forType: .string)
                isCopied = true
            } catch {
                problem = error.localizedDescription
            }
        }
    }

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
